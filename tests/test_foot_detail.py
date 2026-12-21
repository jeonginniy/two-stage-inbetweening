"""
발 전용 Detail (foot_detail/, docs/assumptions.md K15) 테스트: 가짜 데이터, LaFAN1 불필요
=====================================================================================

확인하는 것:
- 모델 입출력 차원이 관절 수에서 계산된다 (입력 D + 16 + 1, 출력 발 위치 12 + 접촉 4)
- stage1_condition: transition 밖은 정답 발 조건, 제약 (midway) 프레임도 정답, transition 은 1 단계 예측 (접촉은 0~1)
- foot_detail_forward: transition 밖은 정답, 손실 = 발 전용 모델과 같은 식 (H7), gradient 가 2 단계에만 흐름
- target 뒤 프레임 (발 조건·전신) 은 출력에 영향이 없다 (그림 5b 마스크 → 창 길이와 무관, K12 문제 없음)
- validate 가 2 단계와 1 단계 지표를 모두 낸다
- 결과 폴더 보호 (check_run_dir): 새 폴더만 새로 학습, --resume 은 같은 단계·같은 1 단계일 때만

실행: pytest tests/test_foot_detail.py -v
"""
from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from feet_to_body.data import COND_DIM, foot_condition
from foot_detail.model import build_foot_detail
from foot_detail.train_foot_detail import STAGE, check_run_dir
from foot_detail.train_utils import foot_detail_forward, foot_losses, stage1_condition, validate
from foot_only.data import FOOT_DIM, N_FOOT, compute_foot_stats, prepare_foot_batch
from foot_only.evaluate import FootRun
from foot_only.model import build_foot_model
from src.config import load_data_config
from src.data.dataset import LafanDataset
from src.data.pipeline import motion_to_model_input
from src.data.representation import FeatureLayout, RunningStats, ZScoreNormalizer
from src.data.skeleton import Skeleton
from src.models.detail_transformer import freeze
from src.training.context_inputs import TransitionSpec
from tests.helpers import write_fake_lafan_bvh

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TINY = dict(d_mask=1, n_layer=1, n_head=2, d_model=32, d_head=8, d_ff=32,
            d_encoder_h=32, d_decoder_h=32, dropout=0.0, attn_bias=False, attn_scale="d_head")
LOSS_W = {"w_pos": 1.0, "w_contact": 1.0, "contact_pos_weight": None}


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    """가짜 BVH (subject1, subject5) → (data_cfg, skel, layout, ds, ctx_norm, foot_norm, stage1)."""
    tmp = tmp_path_factory.mktemp("fdet")
    for i, stem in enumerate(["walk1_subject1", "run1_subject5"]):
        write_fake_lafan_bvh(tmp / f"{stem}.bvh", 120, seed=i)
    data_cfg = load_data_config()
    skel = Skeleton.from_yaml(PROJECT_ROOT / data_cfg["skeleton"])
    layout = FeatureLayout(skel.num_joints)
    ds = LafanDataset(tmp, ["subject1", "subject5"], 42, 10, skel,
                      contact_threshold=data_cfg["contact_vel_threshold"], verbose=False)
    st = RunningStats(layout.dim)
    for b in DataLoader(ds, batch_size=32):
        st.update(motion_to_model_input(b["root_pos"], b["local_rot"], data_cfg["context_len"],
                                        skel.root_forward_local_axis).x_raw)
    ctx_norm = ZScoreNormalizer.from_stats(st)
    foot_norm = ZScoreNormalizer.from_stats(
        compute_foot_stats(DataLoader(ds, batch_size=32), skel, ctx_norm, data_cfg["context_len"]))
    torch.manual_seed(0)
    stage1 = FootRun({}, freeze(build_foot_model(TINY, layout)), ctx_norm, foot_norm, dict(LOSS_W), {}, Path("s1.pth"))
    return data_cfg, skel, layout, ds, ctx_norm, foot_norm, stage1


def _fb(fake, n=8):
    data_cfg, skel, _, ds, ctx_norm, foot_norm, _ = fake
    batch = next(iter(DataLoader(ds, batch_size=n, shuffle=False)))
    return prepare_foot_batch(batch, skel, ctx_norm, foot_norm, data_cfg["context_len"])


def test_model_dims_follow_joint_count():
    for J in (22, 7):
        layout = FeatureLayout(J)
        m = build_foot_detail(TINY, layout)
        assert m.d_in == layout.dim + COND_DIM + 1 and m.d_out == FOOT_DIM + N_FOOT
        pos, logit = m(torch.randn(2, 20, m.d_in))
        assert pos.shape == (2, 20, FOOT_DIM) and logit.shape == (2, 20, N_FOOT)


def test_stage1_condition_known_and_midway_frames_are_gt(fake):
    _, _, layout, _, _, _, stage1 = fake
    fb = _fb(fake)
    spec = TransitionSpec(10, 40, midway=(20, 31))
    cond, feet1 = stage1_condition(stage1, fb, spec, layout)
    gt = foot_condition(fb)
    assert cond.shape == gt.shape and feet1.shape == fb.foot_raw.shape
    outside = [*range(10), 40, 41]
    assert torch.allclose(cond[:, outside], gt[:, outside], atol=1e-5)          # 아는 프레임 = 정답
    assert torch.allclose(cond[:, [20, 31]], gt[:, [20, 31]])                    # 제약 프레임 = 정답
    free = [t for t in range(10, 40) if t not in (20, 31)]
    assert not torch.allclose(cond[:, free, :FOOT_DIM], gt[:, free, :FOOT_DIM])   # transition = 1 단계 예측
    p = cond[:, free, FOOT_DIM:]
    assert bool(((p >= 0) & (p <= 1)).all())                                     # 접촉은 확률
    assert not cond.requires_grad


def test_forward_replaces_only_transition_and_trains_stage2_only(fake):
    _, _, layout, _, _, foot_norm, stage1 = fake
    fb = _fb(fake)
    spec = TransitionSpec(10, 25)
    cond, _ = stage1_condition(stage1, fb, spec, layout)
    torch.manual_seed(1)
    model = build_foot_detail(TINY, layout)
    losses, foot_pred, prob = foot_detail_forward(model, fb, cond, spec, layout, foot_norm, LOSS_W)
    outside = [*range(10), *range(25, fb.foot.shape[1])]
    assert torch.allclose(foot_pred[:, outside], fb.foot_raw[:, outside], atol=1e-3)
    assert torch.equal(prob[:, outside], fb.contact[:, outside])
    assert set(losses) == {"loss", "pos", "contact"} and torch.isfinite(losses["loss"])
    assert torch.allclose(losses["loss"], losses["pos"] + losses["contact"])
    losses["loss"].backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert all(p.grad is None for p in stage1.model.parameters())               # 1 단계는 고정


def test_foot_losses_formula(fake):
    fb = _fb(fake)
    spec = TransitionSpec(10, 30)
    s = spec.seq_slice
    pred = fb.foot_raw + torch.randn_like(fb.foot_raw)
    logit = torch.randn(*fb.contact.shape)
    out = foot_losses(pred, logit, fb, spec, {"w_pos": 2.0, "w_contact": 0.5})
    pos = (pred[:, s] - fb.foot_raw[:, s]).abs().mean()
    bce = F.binary_cross_entropy_with_logits(logit[:, s], fb.contact[:, s])
    assert torch.allclose(out["pos"], pos) and torch.allclose(out["contact"], bce)
    assert torch.allclose(out["loss"], 2.0 * pos + 0.5 * bce)


def test_frames_after_target_do_not_change_output(fake):
    """그림 5b 마스크: target 뒤 프레임은 key 에서 가려져 transition 출력에 영향이 없다 (창 길이와 무관)."""
    _, _, layout, _, _, foot_norm, stage1 = fake
    fb = _fb(fake)
    spec = TransitionSpec(10, 20)                                                # target 20, 창 42 → 뒤 21 프레임
    cond, _ = stage1_condition(stage1, fb, spec, layout)
    torch.manual_seed(2)
    model = build_foot_detail(TINY, layout).eval()
    with torch.no_grad():
        _, p1, c1 = foot_detail_forward(model, fb, cond, spec, layout, foot_norm, LOSS_W)
        cond2 = cond.clone()
        cond2[:, 21:] = torch.randn_like(cond2[:, 21:])
        _, p2, c2 = foot_detail_forward(model, fb, cond2, spec, layout, foot_norm, LOSS_W)
    s = spec.seq_slice
    assert torch.allclose(p1[:, s], p2[:, s], atol=1e-5) and torch.allclose(c1[:, s], c2[:, s], atol=1e-6)


def test_validate_keys(fake):
    data_cfg, skel, layout, ds, ctx_norm, foot_norm, stage1 = fake
    torch.manual_seed(3)
    model = build_foot_detail(TINY, layout)
    res = validate(model, stage1, DataLoader(ds, batch_size=8), [5, 15], data_cfg, skel, layout, ctx_norm,
                   foot_norm, LOSS_W, "cpu")
    for t in (5, 15):
        for k in ("loss", "pos", "contact", "foot_l2", "contact_acc", "stage1_foot_l2", "stage1_contact_acc",
                  "foot_l2_LeftToe", "contact_f1_RightFoot"):
            assert f"val{t}_{k}" in res and res[f"val{t}_{k}"] == res[f"val{t}_{k}"]     # 있음, nan 아님
    assert model.training                                                        # validate 뒤 학습 모드로 돌아옴


def test_check_run_dir(tmp_path):
    s1 = tmp_path / "foot_only" / "best.pth"
    run = tmp_path / "fdet"
    check_run_dir(run, None, s1)                                                 # 없는 폴더: 새로 학습 가능
    run.mkdir()
    (run / "config.yaml").write_text(yaml.safe_dump({"stage": "other"}))
    with pytest.raises(ValueError):
        check_run_dir(run, None, s1)                                             # 결과가 있으면 새로 학습 거부
    with pytest.raises(ValueError):
        check_run_dir(run, "last", s1)                                           # 다른 종류의 run 은 이어서 하지 않음
    (run / "config.yaml").write_text(yaml.safe_dump({"stage": STAGE, "stage1": {"ckpt": str(s1)}}))
    check_run_dir(run, "last", s1)                                               # 같은 단계·같은 1 단계: 허용
    with pytest.raises(ValueError):
        check_run_dir(run, "last", tmp_path / "other" / "best.pth")              # 1 단계가 다르면 거부
