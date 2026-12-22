"""
발 → 몸 보강 (reinforce/, docs/assumptions.md K 절) 의 데이터 없는 테스트
=======================================================================

확인하는 것
    1) box_filter_1d 가 scipy.ndimage.uniform_filter1d(mode='constant', origin=0) 정의와 같다 (scipy 없이 반복문 기준 구현)
    2) skating_ratio_per_clip 이 GMD/CondMDI calculate_skating_ratio 를 반복문으로 옮긴 기준 구현과 같다 (K8)
    3) foot_error_parts 의 분해가 정확하다: 프레임마다 mean_j ‖e_xz‖² = ‖ē_xz‖² + mean_j ‖e_xz − ē_xz‖² (K4)
    4) thirds, hold_after_target, DecompAccumulator, skate_cfg_frames
    5) bootstrap 보조 함수: 복원추출 횟수 행 합 = n, NPSS paired 값의 전체 표본 값 = npss_reduce 차이 (K7)
    6) OfficialPreds.x_raw: 경계·정답이 맞으면 transition 만 바꾸고, 다르면 ValueError (K3)
    7) B1 창 규칙 (K14): pad_body_inputs 의 모양·고정 값, 늘린 프레임의 전신 값이 출력에 영향을 주지 않음,
       run_body_window("eval") = 기존 계산, "train_hold" = 늘려서 실행 후 앞 L 프레임
    8) 발 궤적 조건 제어 (K20, reinforce/control.py): 주 방법만 바꾼 설정 사본 (원본 그대로),
       길이별 판정 = L2P · F4 · 미끄러짐 비율 모두 클립·파일 단위 "better" 일 때만 성립

실행: pytest tests/test_reinforce.py -v
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from reinforce.analyze import boot_counts, paired_values, verdict
from reinforce.control import control_rcfg, length_verdicts
from feet_to_body.evaluate import BodyRun
from feet_to_body.model import build_body_model
from feet_to_body.train_utils import run_body_model
from reinforce.common import (
    DecompAccumulator,
    OfficialPreds,
    foot_error_parts,
    hold_after_target,
    pad_body_inputs,
    run_body_window,
    skate_cfg_frames,
    thirds,
)
from src.data.representation import FeatureLayout, encode_pose
from src.training.context_inputs import TransitionSpec
from src.evaluation.metrics import box_filter_1d, npss_reduce, skating_ratio_per_clip
from tests.helpers import random_rotations


# -----------------------------------------------------------------------------
# 기준 구현 (scipy·GMD 를 반복문으로)
# -----------------------------------------------------------------------------
def uniform_filter1d_ref(x: np.ndarray, size: int) -> np.ndarray:
    """scipy.ndimage.uniform_filter1d(x, size, axis=-1, mode='constant', cval=0, origin=0) 의 정의 그대로.

    출력 i = 입력 [i − size//2, i − size//2 + size − 1] 의 평균 (밖은 0).
    """
    n = x.shape[-1]
    out = np.zeros_like(x, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for k in range(i - size // 2, i - size // 2 + size):
            if 0 <= k < n:
                acc = acc + x[..., k]
        out[..., i] = acc / size
    return out


def gmd_skating_ratio_ref(motions: np.ndarray, fps: float = 20.0, thresh_height: float = 0.05,
                          thresh_vel: float = 0.50, avg_window: int = 5) -> np.ndarray:
    """GMD calculate_skating_ratio 의 계산 (motions (bs, 2, 3, T), 발 2 개만 넣음)."""
    verts_feet = motions
    vel = np.linalg.norm(verts_feet[:, :, [0, 2], 1:] - verts_feet[:, :, [0, 2], :-1], axis=2) * fps
    vel_avg = uniform_filter1d_ref(vel, avg_window)
    h = verts_feet[:, :, 1, :]
    contact = np.logical_and(h[:, :, :-1] < thresh_height, h[:, :, 1:] < thresh_height)
    skating = np.logical_and(contact, vel > thresh_vel)
    skating = np.logical_and(skating, vel_avg > thresh_vel)
    skating = np.logical_or(skating[:, 0, :], skating[:, 1, :])
    return np.sum(skating, axis=1) / skating.shape[1]


# -----------------------------------------------------------------------------
# 1–2) 필터, 미끄러짐 비율
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("size", [4, 5, 7])
def test_box_filter_matches_scipy_definition(size):
    x = torch.rand(3, 23, 2, dtype=torch.float64)
    got = box_filter_1d(x, size).numpy()
    ref = uniform_filter1d_ref(x.transpose(1, 2).numpy(), size).transpose(0, 2, 1)
    assert np.allclose(got, ref, atol=1e-12)


def test_skating_ratio_matches_gmd_reference():
    """발 2 개가 낮게 미끄러지는 무작위 동작 (m, 20 fps) → GMD 기준 구현 vs 내 함수 (cm, 프레임당 문턱)."""
    g = torch.Generator().manual_seed(0)
    B, T = 16, 40
    pos = torch.zeros(B, T, 2, 3, dtype=torch.float64)
    steps = torch.rand(B, T, 2, 2, generator=g, dtype=torch.float64) * 0.05          # 프레임당 0–5 cm (m 단위)
    pos[..., [0, 2]] = steps.cumsum(dim=1)
    pos[..., 1] = torch.rand(B, T, 2, generator=g, dtype=torch.float64) * 0.08        # 높이 0–8 cm
    ref = gmd_skating_ratio_ref(pos.permute(0, 2, 3, 1).numpy())
    got = skating_ratio_per_clip(pos * 100.0, [0, 1], slice(1, T), height_cm=5.0,
                                 speed_cm_per_frame=0.5 * 100.0 / 20.0, window=5).numpy()
    assert np.allclose(got, ref)
    assert 0.0 < ref.mean() < 1.0                                                     # 테스트가 의미 있는 범위


def test_skating_ratio_counts_only_transition_pairs():
    """frames [s, e) 밖의 미끄러짐은 세지 않는다 (끝 프레임이 transition 인 쌍만)."""
    T = 20
    pos = torch.zeros(1, T, 1, 3)
    pos[0, 3:, 0, 0] = torch.arange(T - 3, dtype=torch.float32) * 10.0              # 프레임 3 부터 계속 미끄러짐
    r_in = skating_ratio_per_clip(pos, [0], slice(10, 15), window=1, speed_cm_per_frame=1.0)
    r_half = skating_ratio_per_clip(pos, [0], slice(3, 5), window=1, speed_cm_per_frame=1.0)
    r_out = skating_ratio_per_clip(pos, [0], slice(1, 3), window=1, speed_cm_per_frame=1.0)
    # slice(3, 5) → 쌍 (2→3) 정지, (3→4) 미끄러짐 → 0.5.  slice(1, 3) → 쌍 (0→1), (1→2) 모두 정지 → 0
    assert float(r_in) == 1.0 and float(r_half) == 0.5 and float(r_out) == 0.0


def test_skate_cfg_frames_30fps():
    rcfg = {"skate_ratio": {"height_cm": 5.0, "speed_cm_s": 50.0, "window_s": 0.25,
                            "variant": {"speed_cm_per_frame": 2.5, "window": 5}}}
    c = skate_cfg_frames(rcfg, 30.0)
    assert c["main"]["window"] == 7 and abs(c["main"]["speed_cm_per_frame"] - 5 / 3) < 1e-12
    assert c["variant"] == {"height_cm": 5.0, "speed_cm_per_frame": 2.5, "window": 5}
    assert skate_cfg_frames(rcfg, 20.0)["main"]["window"] == 5                       # GMD 원래 fps 면 5 프레임


# -----------------------------------------------------------------------------
# 3–4) 발 오차 분해
# -----------------------------------------------------------------------------
def test_foot_error_parts_exact_decomposition():
    g = torch.Generator().manual_seed(1)
    B, L = 4, 20
    fp, fg = torch.randn(B, L, 4, 3, generator=g), torch.randn(B, L, 4, 3, generator=g)
    rp, rg = torch.randn(B, L, 3, generator=g), torch.randn(B, L, 3, generator=g)
    s = slice(5, 15)
    p = foot_error_parts(fp, fg, s, rp, rg)
    assert p["l2"].shape == (B, 10, 4)
    lhs = p["sq_xz"].mean(-1)
    rhs = p["sq_cen"].mean(-1) + p["sq_rel_cen"].mean(-1)
    assert torch.allclose(lhs, rhs, atol=1e-5)
    assert torch.allclose(p["sq_l2"], p["sq_xz"] + p["sq_y"], atol=1e-5)
    e = fp[:, s] - fg[:, s]
    assert torch.allclose(p["cen"][..., 0], e[..., [0, 2]].mean(2).norm(dim=-1), atol=1e-6)
    er = (rp[:, s] - rg[:, s])[..., [0, 2]]
    assert torch.allclose(p["root"][..., 2], er.norm(dim=-1), atol=1e-6)
    q = foot_error_parts(fp, fg, s)                                                  # 루트 없음 (발 전용 모델)
    assert torch.isnan(q["root"]).all() and torch.isnan(q["sq_rel_root"]).all()


def test_thirds():
    assert thirds(5).tolist() == [0, 0, 1, 1, 2]
    assert torch.bincount(thirds(30)).tolist() == [10, 10, 10]


def test_decomp_accumulator_counts():
    g = torch.Generator().manual_seed(2)
    B, n = 3, 7
    parts = foot_error_parts(torch.randn(B, n + 2, 4, 3, generator=g), torch.randn(B, n + 2, 4, 3, generator=g),
                             slice(1, n + 1))
    contact = torch.rand(B, n, 4, generator=g) > 0.5
    acc = DecompAccumulator()
    acc.add("m", parts, contact)
    rows = acc.rows()
    assert sum(r["n"] for r in rows) == B * n * 4
    assert abs(sum(r["l2"] for r in rows) - float(parts["l2"].double().sum())) < 1e-6
    assert sum(r["n"] for r in rows if r["contact"] == 1) == int(contact.sum())


def test_hold_after_target():
    cond = torch.arange(2 * 8 * 3, dtype=torch.float32).reshape(2, 8, 3)
    out = hold_after_target(cond, 4)
    assert torch.equal(out[:, :5], cond[:, :5])
    assert torch.equal(out[:, 5:], cond[:, 4:5].expand(2, 3, 3))
    assert not torch.equal(out, cond)


# -----------------------------------------------------------------------------
# 5) bootstrap 보조
# -----------------------------------------------------------------------------
def test_bootstrap_helpers():
    rng = np.random.default_rng(0)
    cnt = boot_counts(50, 200, rng)
    assert cnt.shape == (200, 50) and np.all(cnt.sum(1) == 50)
    N, D = 30, 8
    a = {"npss_emd__p": rng.random((N, D)), "npss_emd__b": rng.random((N, D)), "npss_w": rng.random((N, D)),
         "p__L2P": rng.random(N), "b__L2P": rng.random(N)}
    num, den = paired_values(a, "p", "b", "NPSS")
    full = npss_reduce(a["npss_emd__p"], a["npss_w"]) - npss_reduce(a["npss_emd__b"], a["npss_w"])
    assert abs(num.sum() / den.sum() - full) < 1e-12
    num, den = paired_values(a, "p", "b", "L2P")
    assert np.allclose(num, a["p__L2P"] - a["b__L2P"]) and np.all(den == 1)
    assert verdict(-2, -1) == "better" and verdict(1, 2) == "worse" and verdict(-1, 1) == "unclear"


# -----------------------------------------------------------------------------
# 6) 공식 예측 끼워 넣기
# -----------------------------------------------------------------------------
def _fake_official(tmp_path, root, rot, trans, ctx, pred_root, pred_rot):
    np.savez(tmp_path / f"official_t{trans}.npz",
             gt_root=root[:, ctx - 1:ctx + trans + 1].numpy(), gt_rot=rot[:, ctx - 1:ctx + trans + 1].numpy(),
             det_root=pred_root.numpy(), det_rot=pred_rot.numpy(), ctx_root=pred_root.numpy(), ctx_rot=pred_rot.numpy())
    return {"official": {"pred_dir": str(tmp_path), "tol_root_cm": 1e-3, "tol_rot": 1e-4}}


def test_official_preds_x_raw(tmp_path):
    B, ctx, trans, J = 3, 10, 5, 22
    L = ctx + trans + 2
    rot = random_rotations((B, L, J), seed=3)
    root = torch.randn(B, L, 3)
    x_gt = encode_pose(root, rot)
    pr_root = root[:, ctx - 1:ctx + trans + 1].clone()
    pr_rot = rot[:, ctx - 1:ctx + trans + 1].clone()
    pr_root[:, 1:-1] += 5.0                                                          # transition 만 다르게
    pr_rot[:, 1:-1] = random_rotations((B, trans, J), seed=4)
    rcfg = _fake_official(tmp_path, root, rot, trans, ctx, pr_root, pr_rot)
    off = OfficialPreds(rcfg, "official", trans)
    assert len(off) == B
    x = off.x_raw("off_two_stage", slice(0, B), x_gt, ctx, x_gt.shape[-1])
    assert torch.equal(x[:, :ctx], x_gt[:, :ctx]) and torch.equal(x[:, ctx + trans:], x_gt[:, ctx + trans:])
    assert torch.allclose(x[:, ctx:ctx + trans], encode_pose(pr_root[:, 1:-1], pr_rot[:, 1:-1]))
    bad = pr_root.clone()
    bad[:, 0] += 1.0                                                                 # 경계 프레임이 다름 → 에러
    off_bad = OfficialPreds(_fake_official(tmp_path, root, rot, trans, ctx, bad, pr_rot), "official", trans)
    with pytest.raises(ValueError):
        off_bad.x_raw("off_two_stage", slice(0, B), x_gt, ctx, x_gt.shape[-1])


# -----------------------------------------------------------------------------
# 7) B1 창 규칙 (K14)
# -----------------------------------------------------------------------------
TINY_BODY = dict(d_mask=1, n_layer=1, n_head=2, d_model=32, d_head=8, d_ff=32,
                 d_encoder_h=32, d_decoder_h=32, dropout=0.0, attn_bias=False, attn_scale="d_head")


def _tiny_body_run(layout: FeatureLayout, window: int = 42) -> BodyRun:
    """작은 발 → 몸 모델 (attend_all) 을 BodyRun 으로 감싼다 (통계·체크포인트는 쓰지 않으므로 None)."""
    torch.manual_seed(0)
    model = build_body_model(TINY_BODY, layout).eval()
    cfg = {"data": {"splits": {"train": {"window": window}}}}
    return BodyRun(cfg, model, None, None, True, {}, None)


def test_pad_body_inputs_shapes_and_hold():
    B, ctx, trans, D = 2, 10, 5, 135
    L, tgt = ctx + trans + 2, ctx + trans
    x, cond = torch.randn(B, L, D), torch.randn(B, L, 16)
    xp, cp = pad_body_inputs(x, cond, tgt, 42)
    assert xp.shape == (B, 42, D) and cp.shape == (B, 42, 16)
    assert torch.equal(xp[:, :L], x) and torch.equal(xp[:, L:], x[:, -1:].expand(B, 42 - L, D))
    assert torch.equal(cp[:, :tgt + 1], cond[:, :tgt + 1])                       # target 까지는 그대로
    assert torch.equal(cp[:, tgt + 1:], cond[:, tgt:tgt + 1].expand(B, 42 - tgt - 1, 16))   # 뒤는 target 값
    x2, c2 = pad_body_inputs(x, cond, tgt, 10)                                   # 창이 이미 길면 늘리지 않음
    assert x2.shape[1] == L and torch.equal(c2[:, L - 1], cond[:, tgt])


def test_padded_body_frames_do_not_reach_model():
    """늘린 프레임의 전신 값 (마지막 프레임 복사) 은 m_in = 0 이라 출력에 영향이 없다 → 정답을 더 쓰지 않음."""
    layout = FeatureLayout(22)
    run = _tiny_body_run(layout)
    B, ctx, trans = 2, 10, 5
    L, spec = ctx + trans + 2, TransitionSpec(ctx, ctx + trans)
    x, cond = torch.randn(B, L, layout.dim), torch.randn(B, L, 16)
    xp, cp = pad_body_inputs(x, cond, spec.target_idx, 42)
    xq = xp.clone()
    xq[:, spec.target_idx + 1:] = torch.randn_like(xq[:, spec.target_idx + 1:])   # target 뒤 전신을 아무 값으로
    with torch.no_grad():
        y1 = run_body_model(run.model, xp, cp, spec, layout, True)
        y2 = run_body_model(run.model, xq, cp, spec, layout, True)
    assert torch.allclose(y1[:, spec.seq_slice], y2[:, spec.seq_slice], atol=1e-6)


def test_run_body_window_modes():
    layout = FeatureLayout(22)
    run = _tiny_body_run(layout)
    B, ctx, trans = 2, 10, 5
    L, spec = ctx + trans + 2, TransitionSpec(ctx, ctx + trans)
    x, cond = torch.randn(B, L, layout.dim), torch.randn(B, L, 16)
    with torch.no_grad():
        ref = run_body_model(run.model, x, cond, spec, layout, True)
        xp, cp = pad_body_inputs(x, cond, spec.target_idx, 42)
        ref_pad = run_body_model(run.model, xp, cp, spec, layout, True)[:, :L]
    assert torch.equal(run_body_window(run, x, cond, spec, layout, "eval"), ref)
    out = run_body_window(run, x, cond, spec, layout, "train_hold")
    assert out.shape == (B, L, layout.dim) and torch.allclose(out, ref_pad)
    assert not torch.allclose(out[:, spec.seq_slice], ref[:, spec.seq_slice])     # attend_all 이라 창 길이에 따라 다름
    with pytest.raises(ValueError):
        run_body_window(run, x, cond, spec, layout, "other")


# -----------------------------------------------------------------------------
# 8) 발 궤적 조건 제어 주장 (K20, reinforce/control.py)
# -----------------------------------------------------------------------------
def _boot_row(s, t, metric, clip, file, primary="f2b_gt", baseline="off_two_stage"):
    return {"set": s, "trans": t, "primary": primary, "baseline": baseline, "metric": metric,
            "verdict": clip, "verdict_file": file}


def test_control_rcfg_swaps_primary_without_mutating():
    rcfg = {"out_dir": "outputs/reinforce",
            "bootstrap": {"n": 10, "seed": 0, "primary": "f2b_pred_post", "baselines": ["a"], "metrics": ["L2P"]},
            "b2": {"bootstrap": {"x": ["a"]}},
            "control": {"tag": "b1_train_hold", "out": "control", "primary": "f2b_gt", "baselines": ["a", "b"]}}
    src, dst = control_rcfg(rcfg)
    assert src["out_dir"] == "outputs/reinforce/b1_train_hold" and dst["out_dir"] == "outputs/reinforce/control"
    assert src["bootstrap"]["primary"] == "f2b_gt" and src["bootstrap"]["baselines"] == ["a", "b"]
    assert "b2" not in src and src["bootstrap"]["seed"] == 0                  # 같은 표본 (K7) · 주 방법 쌍 하나만
    assert rcfg["bootstrap"]["primary"] == "f2b_pred_post" and rcfg["out_dir"] == "outputs/reinforce" and "b2" in rcfg


def test_length_verdicts_needs_clip_and_file_for_all_metrics():
    boot = []
    for m in ("L2P", "foot_skate", "skate_ratio"):
        boot.append(_boot_row("official", 30, m, "better", "better"))
        boot.append(_boot_row("official", 15, m, "better", "unclear" if m == "foot_skate" else "better"))
        boot.append(_boot_row("official", 30, m, "worse", "worse", baseline="two_stage"))   # 다른 기준선은 무시
    boot.append(_boot_row("long", 60, "L2P", "better", "better"))
    boot.append(_boot_row("long", 60, "foot_skate", "better", "better"))
    boot.append(_boot_row("long", 60, "skate_ratio", "unclear", "better"))
    ver = {(r["set"], r["trans"]): r for r in length_verdicts(boot, "f2b_gt")}
    assert ver[("official", 30)]["claim"] and ver[("official", 30)]["L2P_ok"]
    assert not ver[("official", 15)]["claim"] and not ver[("official", 15)]["foot_skate_ok"]
    assert ver[("official", 15)]["L2P_ok"] and not ver[("long", 60)]["claim"]
    assert [k for k in ver] == [("official", 15), ("official", 30), ("long", 60)]     # official 먼저, 길이 순
    with pytest.raises(ValueError):
        length_verdicts(boot[:1], "f2b_gt")                                       # 지표가 빠지면 에러
