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
    9) 발 조건 IK 기준선 · 바꾼 발 (K22, reinforce/condition.py): IK 가 닿는 목표의 발 4 관절에 도달 (다리 밖·transition 밖
       불변), 루트 이동 변형 (_rik) 이 옮긴 루트를 되돌림, 발자국 가중치 규칙 (경계 0, 디딘 구간 일정, 보간), 발 편집이 발 단위 평행이동
   10) 후처리 · 마지막 IK 판정 (K24, reinforce/analyze_k24.py): 비열등 = 클립·파일 CI 상한 둘 다 < 여유 × 기준선 값
   11) 경계별 점프 (K26, reinforce/condition.boundary_jump_parts): 두 값의 평균 = 기존 경계 점프 (J8),
       context · target 이 정답이면 첫 · 마지막 transition 프레임의 관절 평균 위치 오차. 변형 이름 설정 (eval_k22.variant_names)
   12) 같은 후처리 기준선 (K28, eval_k22.ramp_raw · base_variants): 정규화 → ramp → 되돌림 = 정규화 없이 ramp,
       바탕 출력이 달라도 ramp (+ IK, 루트 이동 + IK) 뒤 첫 · 마지막 transition 프레임이 같다 (K27 해석의 근거),
       접미사 설정 (eval_k22.base_variant_names)
   13) 영상 비교 (K30): 프레임별 다리 펴짐 (condition.leg_extended) 의 transition 평균 = leg_extension,
       프레임별 떨림 (render_k30.frame_jitter) 의 transition 평균 = jitter_per_clip (J8),
       클립 고르기 (render_k30.select_clips): 백분위수에 가장 가까운 클립, max / min, 동점이면 작은 번호, 중복은 합침

실행: pytest tests/test_reinforce.py -v
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from reinforce.analyze import boot_counts, paired_values, verdict
from reinforce.analyze_k24 import noninferior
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


# -----------------------------------------------------------------------------
# 9) 발 조건 IK 기준선 · 바꾼 발 (K22, reinforce/condition.py)
# -----------------------------------------------------------------------------
def _motion_x_raw(seed: int = 0, T: int = 20):
    """가짜 LaFAN1 뼈대 + 부드러운 동작 → (skel, offsets (1,1,J,3), x_raw (1,T,D), 정렬 전 rot, root)."""
    from tests.helpers import lafan_skeleton_with_fake_offsets, smooth_motion
    skel = lafan_skeleton_with_fake_offsets(seed)
    root, rot = smooth_motion(T, skel.num_joints, seed)
    return skel, skel.offsets[None, None], encode_pose(root[None], rot[None]), rot[None], root[None]


def _fk(x_raw, offsets, skel):
    from src.data.representation import decode_pose
    from src.data.skeleton import forward_kinematics, local_positions_from_root
    root, rot = decode_pose(x_raw, FeatureLayout(skel.num_joints))
    return forward_kinematics(rot, local_positions_from_root(root, offsets), skel.parents)[1]


def test_ik_to_feet_reaches_given_feet():
    from reinforce.condition import ik_to_feet
    from foot_only.data import foot_indices
    skel, offsets, x_gt, rot, root = _motion_x_raw()
    fr = slice(6, 15)
    fidx = foot_indices(skel)
    g_gt = _fk(x_gt, offsets, skel)
    legs = [skel.names.index(n) for s in ("Left", "Right") for n in (f"{s}UpLeg", f"{s}Leg", f"{s}Foot")]
    rot_b = rot.clone()
    rot_b[:, :, legs] = random_rotations((1, rot.shape[1], len(legs)), seed=3, max_mid_deg=20.0) @ rot[:, :, legs]
    x_b = encode_pose(root, rot_b)                                       # 다리만 틀린 바탕 (엉덩이 위치는 정답과 같음)
    out = ik_to_feet(x_b, offsets, skel, fr, g_gt[:, :, fidx])
    g_o, g_b = _fk(out, offsets, skel), _fk(x_b, offsets, skel)
    assert (g_o[:, fr][:, :, fidx] - g_gt[:, fr][:, :, fidx]).norm(dim=-1).max() < 1e-3    # 발목·발가락 모두 도달
    assert (g_b[:, fr][:, :, fidx] - g_gt[:, fr][:, :, fidx]).norm(dim=-1).max() > 1.0     # 원래는 틀림
    others = [j for j in range(skel.num_joints) if j not in legs + list(fidx)
              and skel.names[j] not in ("LeftToe", "RightToe")]
    assert torch.allclose(g_o[:, :, others], g_b[:, :, others], atol=1e-9)                 # 다리 밖은 그대로
    outside = [0, 1, 2, 3, 4, 5, 15, 16, 17, 18, 19]
    assert torch.allclose(out[:, outside], x_b[:, outside])                                # transition 밖 그대로
    # 루트를 옮긴 바탕: _rik 은 루트 XZ 를 발 중심 차이만큼 되돌려 정답과 같아진다
    root_s = root.clone()
    root_s[:, fr, 0] += 5.0
    root_s[:, fr, 2] -= 3.0
    x_s = encode_pose(root_s, rot)
    out_r = ik_to_feet(x_s, offsets, skel, fr, g_gt[:, :, fidx], root_shift=True)
    assert (_fk(out_r, offsets, skel) - g_gt).norm(dim=-1).max() < 1e-6


def test_footstep_weights_rule():
    from reinforce.condition import footstep_weights
    L, s, e = 20, 5, 15                                                   # n = 10
    c = np.zeros(L, dtype=bool)
    c[[4, 5]] = True                                                      # 경계 s−1 에 닿은 구간 → 0
    c[[8, 9, 10]] = True                                                  # 안쪽 구간 → 중심 9 의 값으로 일정
    c[[14, 15]] = True                                                    # 경계 e 에 닿은 구간 → 0
    w = footstep_weights(c, s, e)
    val = np.sin(np.pi * (9 - s + 1) / (e - s + 1))
    assert np.all(w[:s] == 0) and np.all(w[e:] == 0) and w[5] == 0 and w[14] == 0
    assert np.allclose(w[8:11], val)
    assert np.allclose(w[6:8], [val / 3, 2 * val / 3]) and np.allclose(w[11:14], [3 * val / 4, val / 2, val / 4])
    assert np.all(footstep_weights(np.zeros(L, dtype=bool), s, e) == 0)  # 접촉이 없으면 경계 0 사이 보간 = 0


def test_edit_feet_moves_planted_feet_rigidly():
    from reinforce.condition import edit_feet, leg_extension
    B, L, fr = 2, 20, slice(5, 15)
    feet = torch.randn(B, L, 4, 3, dtype=torch.float64)
    con = torch.zeros(B, L, 4, dtype=torch.bool)
    con[:, 8:11, 0] = True                                                # 왼발: 발목 라벨만 → 발 전체가 접촉
    con[:, 9:12, 3] = True                                                # 오른발: 발가락 라벨만
    fe, off = edit_feet(feet, con, fr, "z", 30.0)
    assert torch.all(off[..., [0, 1]] == 0) and torch.all(off[:, :5] == 0) and torch.all(off[:, 15:] == 0)
    assert torch.equal(off[:, :, 0], off[:, :, 1]) and torch.equal(off[:, :, 2], off[:, :, 3])   # 같은 발은 같은 양
    assert torch.allclose(off[:, 8:11, 0, 2], off[:, 8:9, 0, 2].expand(B, 3))                    # 디딘 동안 일정
    assert float(off[..., 2].max()) <= 30.0 + 1e-9 and float(off[:, 9, 0, 2].min()) > 20.0
    assert torch.allclose(fe - off, feet)
    with pytest.raises(ValueError):
        edit_feet(feet, con, fr, "y", 10.0)
    skel, offsets, x_gt, _, _ = _motion_x_raw()
    ext = leg_extension(_fk(x_gt, offsets, skel), offsets, skel, slice(6, 15), 0.0)
    assert torch.allclose(ext, torch.ones(1, dtype=ext.dtype))           # 문턱 0 이면 모든 다리·프레임


def test_noninferior_needs_clip_and_file_upper_bounds_below_margin():
    """K24 비열등: 상한 둘 다 < 0.05 × 기준선 값일 때만 성립 (같으면 불성립, 기준선 부호와 무관하게 |값| 사용)."""
    base = {"baseline_value": 2.0}
    assert noninferior({**base, "ci_hi": 0.09, "ci_hi_file": 0.099}, 0.05)
    assert not noninferior({**base, "ci_hi": 0.09, "ci_hi_file": 0.1}, 0.05)      # 파일 상한 = 여유
    assert not noninferior({**base, "ci_hi": 0.11, "ci_hi_file": -1.0}, 0.05)     # 클립 상한이 여유 위
    assert noninferior({**base, "ci_hi": -0.5, "ci_hi_file": -0.2}, 0.05)         # "좋다" 면 비열등도 성립


def test_boundary_jump_parts_split_and_meaning():
    """K26: (시작 + 끝) / 2 = boundary_jump_per_clip, 경계 밖이 정답이면 각 값 = 경계 프레임 위치 오차."""
    from reinforce.condition import boundary_jump_parts
    from src.evaluation.metrics import boundary_jump_per_clip
    g = torch.Generator().manual_seed(0)
    B, T, J = 3, 20, 22
    gt = torch.randn(B, T, J, 3, generator=g)
    fr = slice(10, 16)
    pred = gt.clone()
    pred[:, fr] += torch.randn(B, 6, J, 3, generator=g)       # transition 만 바뀜
    js, je = boundary_jump_parts(pred, gt, fr)
    assert torch.allclose((js + je) / 2, boundary_jump_per_clip(pred, gt, fr), atol=1e-6)
    assert torch.allclose(js, (pred[:, 10] - gt[:, 10]).norm(dim=-1).mean(dim=-1), atol=1e-6)
    assert torch.allclose(je, (pred[:, 15] - gt[:, 15]).norm(dim=-1).mean(dim=-1), atol=1e-6)


def test_variant_names_config():
    """K24 의 true = 네 변형, 목록은 그대로, 모르는 이름은 ValueError, 없으면 []."""
    from reinforce.eval_k22 import F2B_VARIANTS, variant_names
    assert variant_names({}) == [] and variant_names({"f2b_variants": False}) == []
    assert variant_names({"f2b_variants": True}) == list(F2B_VARIANTS)
    assert variant_names({"f2b_variants": ["f2b_gt_ramp_ik"]}) == ["f2b_gt_ramp_ik"]
    with pytest.raises(ValueError):
        variant_names({"f2b_variants": ["f2b_gt_typo"]})


def test_base_ramp_variants_same_boundaries():
    """K28: ramp_raw 는 정규화와 순서를 바꿔도 같고, 바탕이 달라도 ramp · ramp_ik · ramp_rik 의 경계 프레임 위치가 같다."""
    from foot_only.data import foot_indices
    from reinforce.eval_k22 import BASE_VARIANTS, base_variant_names, base_variants, ramp_raw
    from src.data.representation import ZScoreNormalizer
    from src.training.context_inputs import postprocess
    skel, offsets, x_gt, rot, root = _motion_x_raw(T=20)
    D = x_gt.shape[-1]
    spec = TransitionSpec(context_len=6, target_idx=15)                   # transition [6, 15), target+1 = 16 < 20
    fr = spec.seq_slice
    g = torch.Generator().manual_seed(1)
    norm = ZScoreNormalizer(torch.randn(D, generator=g, dtype=x_gt.dtype),
                            torch.rand(D, generator=g, dtype=x_gt.dtype) + 0.5)
    fidx = foot_indices(skel)
    feet = _fk(x_gt, offsets, skel)[:, :, fidx]                            # 준 발 = 정답 발
    outs = []
    for seed in (2, 3):                                                    # 서로 다른 두 바탕 (transition 만 틀림)
        rot_b = rot.clone()
        rot_b[:, fr] = random_rotations((1, 9, rot.shape[2]), seed=seed, max_mid_deg=25.0) @ rot[:, fr]
        root_b = root.clone()
        root_b[:, fr] += torch.randn(1, 9, 3, generator=g, dtype=root.dtype) * 3.0
        xb = encode_pose(root_b, rot_b)
        rb = ramp_raw(xb, norm, norm.normalize(x_gt), spec)
        assert torch.allclose(rb, postprocess(xb, x_gt, spec, mode="ramp"), atol=1e-9)   # 정규화와 순서 무관
        outs.append(base_variants(rb, offsets, skel, fr, feet, BASE_VARIANTS))
    for v in BASE_VARIANTS:
        ga, gb = _fk(outs[0][v], offsets, skel), _fk(outs[1][v], offsets, skel)
        for f in (fr.start, fr.stop - 1):                                  # 첫 · 마지막 transition 프레임
            assert (ga[:, f] - gb[:, f]).norm(dim=-1).max() < 1e-6, (v, f)
        assert (ga[:, fr.start + 3] - gb[:, fr.start + 3]).norm(dim=-1).max() > 1e-2   # 가운데는 바탕마다 다름
    assert base_variant_names({}) == [] and base_variant_names({"base_variants": ["ramp_ik"]}) == ["ramp_ik"]
    with pytest.raises(ValueError):
        base_variant_names({"base_variants": ["post_ik"]})


def test_frame_leg_extension_and_jitter_match_clip_metrics():
    """K30: 프레임별 값의 transition 평균이 클립 지표 (leg_extension, jitter_per_clip) 와 같다."""
    from reinforce.condition import leg_extended, leg_extension
    from reinforce.render_k30 import frame_jitter
    from src.evaluation.metrics import jitter_per_clip
    skel, offsets, x_gt, rot, root = _motion_x_raw(T=20)
    gpos = _fk(x_gt, offsets, skel)
    fr = slice(6, 15)
    # 다리 하나를 거의 끝까지 펴진 길이로 만든 프레임이 생기도록 비율을 낮춰 참/거짓이 섞이게 한다
    for ratio in (0.995, 0.9, 0.8):
        ext = leg_extended(gpos, offsets, skel, ratio)                                   # (1, T, 2)
        assert ext.shape == (1, 20, 2) and ext.dtype == torch.bool
        assert torch.allclose(ext[:, fr].float().mean(dim=(1, 2)), leg_extension(gpos, offsets, skel, fr, ratio))
    fj = frame_jitter(gpos[0])
    assert np.isnan(fj[0]) and np.isnan(fj[-1])
    assert np.isclose(fj[fr].mean(), float(jitter_per_clip(gpos, fr)[0]), atol=1e-9)


def test_select_clips_rules():
    """K30: quantile 은 백분위수에 가장 가까운 클립, max / min, 동점이면 작은 번호, 같은 클립은 한 항목에 합친다."""
    from reinforce.render_k30 import select_clips
    a = {"p__m": np.array([0.0, 5.0, 1.0, 5.0, 2.0, 3.0, -4.0]), "b__m": np.zeros(7)}
    rules = [{"name": "q50", "metric": "m", "primary": "p", "baseline": "b", "kind": "quantile", "q": 50},
             {"name": "hi", "metric": "m", "primary": "p", "baseline": "b", "kind": "max"},
             {"name": "lo", "metric": "m", "primary": "p", "baseline": "b", "kind": "min"},
             {"name": "lo_rev", "metric": "m", "primary": "b", "baseline": "p", "kind": "max"}]
    got = select_clips(a, rules)
    assert [g["idx"] for g in got] == [4, 1, 6]                  # 중앙값 2.0 → 4, 최대 5 의 첫 번째 → 1, 최소 → 6
    assert got[2]["rules"] == ["lo", "lo_rev"] and got[2]["diff"] == {"lo": -4.0, "lo_rev": 4.0}
    with pytest.raises(ValueError):
        select_clips(a, [{**rules[0], "kind": "median"}])
