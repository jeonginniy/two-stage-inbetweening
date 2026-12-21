"""
발 → 몸 보강 공용 함수: 모델 불러오기, 공식 예측 끼워 넣기, 클립별 지표, 발 오차 분해 (docs/assumptions.md K 절)
==============================================================================================================

쓰는 곳: reinforce/eval_all.py (A1–A5 의 클립별 계산), reinforce/diag_short.py (A6), tests/test_reinforce.py

사용 순서
---------
    rcfg, ecfg = load_configs()                       # configs/eval/reinforce.yaml + lengths.yaml
    models = load_models(rcfg, device)                # ctx_base, det_cont, 발 → 몸 2 개, 발 전용 2 개 (K1)
    off = OfficialPreds(rcfg, ecfg, set_name, trans)  # 공식 Context / Two-stage 예측 (A1, K3)
    preds = predict_batch(batch, idx, trans, models, off)    # 방법별 (B, L, D) 전신 / (B, L, 4, 3) 발
    preds = predict_batch(..., body_window="train_hold")      # B1 (K14): 발 → 몸 을 학습 창 길이로 채워 실행
    models = load_models(rcfg, device, foot_det=True)          # B2 (K15, K18): 발 전용 Detail 도 불러옴
    preds = predict_batch(..., methods=BODY_METHODS + FEET_ONLY + B2_METHODS, body_window="train_hold")
    per_clip = clip_metrics(...)                      # L2P, L2Q, 발 L2, 미끄러짐, 분해 (클립별)

좌표: 모두 학습용 정렬 좌표 (마지막 context 프레임 루트 XZ = 0, +X 방향, Y 위, cm).
shape 표기: B = 배치, L = ctx + trans + 2 (창), J = 22, D = 135, n = trans (transition 프레임 수).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from feet_to_body.data import foot_condition
from feet_to_body.evaluate import BodyRun, check_same_stats, load_body_run, predict_bodies, predicted_cond
from feet_to_body.train_utils import run_body_model
from foot_detail.evaluate import FootDetailRun, foot_detail_cond, load_foot_detail_run
from foot_only.data import FOOT_DIM, FOOT_JOINT_NAMES, N_FOOT, FootBatch, foot_indices
from foot_only.evaluate import FootRun, load_foot_run
from src.config import load_named_config, resolve_path
from src.data.representation import encode_pose
from src.evaluation.inference import DetailRun, LoadedRun, cut_batch, load_detail, load_run
from src.training.context_inputs import TransitionSpec, postprocess
from src.evaluation.metrics import (
    foot_skating_per_clip,
    global_quats,
    global_rot_pos,
    l2p_per_clip,
    l2q_per_clip,
    npss_parts,
    skating_ratio_per_clip,
)

BODY_METHODS = ("off_two_stage", "off_ctx_post", "two_stage", "ctx_post", "f2b_pred_post", "f2b_pred", "f2b_gt", "interp")
FEET_ONLY = ("foot_only", "foot_g22")
TOE_IN_FEET = (1, 3)        # FOOT_JOINT_NAMES 안 LeftToe, RightToe 의 위치
BODY_WINDOWS = ("eval", "train_hold")   # 발 → 몸 모델 창 규칙 [결정 K14]. eval = A 단계 (기존)
F2B_NAMES = {"f2b_pred": "body_pred", "f2b_pred_post": "body_pred_post"}
# B2 [결정 K15, K18]: 발 전용 Detail 의 발 (발만) 과, 그 발을 조건으로 한 발 → 몸 (feet_to_body_pred, K14 창 규칙 + 후처리)
B2_BODY = ("f2b_fdet_post",)
B2_FEET = ("foot_det",)
B2_METHODS = B2_BODY + B2_FEET


def load_configs() -> tuple[dict, dict]:
    """(reinforce.yaml, lengths.yaml). 평가셋·L2P 통계·F4 미끄러짐은 lengths.yaml 그대로 (기존 평가와 같은 조건)."""
    return load_named_config("eval", "reinforce"), load_named_config("eval", "lengths")


# -----------------------------------------------------------------------------
# 모델 (K1)
# -----------------------------------------------------------------------------
@dataclass
class Models:
    """평가에 쓰는 학습 결과 전부 (eval 모드)."""

    ctx: LoadedRun          # ctx_base/best
    det: DetailRun          # det_cont/best (Context = ctx_base/best)
    body_pred: BodyRun      # feet_to_body_pred/best (예측 발로 학습)
    body_gt: BodyRun        # feet_to_body/best (정답 발로 학습)
    foot: FootRun           # foot_only/best (f2b_pred* 의 발)
    foot_g22: FootRun       # foot_g22/best (발 지표만)
    foot_det: FootDetailRun | None = None   # B2: foot_det/best (1 단계 = foot). load_models(foot_det=True) 일 때만

    def describe(self) -> dict:
        """run_info 용: 체크포인트 경로와 iteration."""
        out = {}
        for k in ("ctx", "det", "body_pred", "body_gt", "foot", "foot_g22", "foot_det"):
            r = getattr(self, k)
            if r is not None:
                out[k] = {"ckpt": str(r.ckpt_path), "iteration": int(r.ckpt["iteration"])}
        return out


def load_models(rcfg: dict, device: str | None = None, foot_det: bool = False) -> Models:
    """reinforce.yaml 의 ckpts → Models. 정규화 통계가 서로 같은지 확인한다 (같은 정답 창을 공유하기 위한 조건).

    foot_det=True (B2): reinforce.yaml b2.ckpt 의 발 전용 Detail 도 불러온다. 학습 때의 1 단계가
    ckpts.foot (f2b_pred* 의 발과 같은 모델) 와 다르면 ValueError (foot_detail.evaluate.check_stage1).
    """
    c = rcfg["ckpts"]
    ctx = load_run(c["ctx"], device=device)
    det = load_detail(c["detail"], ctx)
    foot = load_foot_run(c["foot"], ctx.layout, ctx.device)
    foot_g22 = load_foot_run(c["foot_g22"], ctx.layout, ctx.device)
    body_pred = load_body_run(c["body_pred"], ctx.layout, ctx.device)
    body_gt = load_body_run(c["body_gt"], ctx.layout, ctx.device)
    check_same_stats(body_pred, ctx, foot)
    check_same_stats(body_gt, ctx, foot)
    check_same_stats(body_gt, ctx, foot_g22)
    fdet = load_foot_detail_run(rcfg["b2"]["ckpt"], foot, ctx.layout, ctx.device) if foot_det else None
    return Models(ctx, det, body_pred, body_gt, foot, foot_g22, fdet)


# -----------------------------------------------------------------------------
# 공식 예측 (A1, K3)
# -----------------------------------------------------------------------------
class OfficialPreds:
    """공식 clone ext/reinforce_export.py 가 만든 <set>_t<trans>.npz 를 읽어 내 정답 창에 끼워 넣는다.

    npz (행 i = 내 평가셋 클립 i, 프레임 [ctx−1, tgt] = t + 2 프레임):
        ctx_root (N, t+2, 3), ctx_rot (N, t+2, J, 3, 3)  공식 Context + 후처리
        det_root, det_rot                               공식 Two-stage (Detail 후처리 없음)
        gt_root, gt_rot                                 공식 쪽 정답 (내 정답과 같은지 확인)
    """

    KEYS = {"off_ctx_post": "ctx", "off_two_stage": "det"}

    def __init__(self, rcfg: dict, set_name: str, trans: int):
        path = resolve_path(rcfg["official"]["pred_dir"]) / f"{set_name}_t{trans}.npz"
        if not path.exists():
            raise FileNotFoundError(f"{path} 가 없습니다 (reinforce/README.md 의 공식 내보내기 단계).")
        with np.load(path, allow_pickle=False) as f:
            self.arr = {k: torch.from_numpy(f[k]) for k in f.files}
        self.trans = trans
        self.tol_root = float(rcfg["official"]["tol_root_cm"])
        self.tol_rot = float(rcfg["official"]["tol_rot"])
        self.max_err = {"gt_root": 0.0, "gt_rot": 0.0, "bnd_root": 0.0, "bnd_rot": 0.0}

    def __len__(self) -> int:
        return int(self.arr["gt_root"].shape[0])

    def x_raw(self, method: str, idx: slice, x_gt_raw: Tensor, ctx: int, layout_dim: int) -> Tensor:
        """공식 예측을 내 정답 창 (B, L, D) 의 transition 프레임에 넣은 정규화 전 벡터.

        확인 (K3 합격 조건, 넘으면 ValueError):
            - 공식 정답 (gt_root, gt_rot) 이 내 정답과 같다 (프레임 [ctx−1, tgt] 전부)
            - 공식 예측의 경계 프레임 (ctx−1, tgt) 이 내 정답과 같다
        입력:  idx = 이 배치의 클립 행 범위, x_gt_raw (B, L, D) 내 정답 (정규화 전)
        """
        k = self.KEYS[method]
        dev, dt = x_gt_raw.device, x_gt_raw.dtype
        root = self.arr[f"{k}_root"][idx].to(dev, dt)                  # (B, t+2, 3)
        rot = self.arr[f"{k}_rot"][idx].to(dev, dt)                    # (B, t+2, J, 3, 3)
        x_win = encode_pose(root, rot)                                 # (B, t+2, D)
        if x_win.shape[-1] != layout_dim:
            raise ValueError(f"공식 예측 차원 {x_win.shape[-1]} ≠ {layout_dim}")
        tgt = ctx + self.trans
        mine = x_gt_raw[:, ctx - 1:tgt + 1]                            # (B, t+2, D)
        gt_win = encode_pose(self.arr["gt_root"][idx].to(dev, dt), self.arr["gt_rot"][idx].to(dev, dt))
        self._check("gt", gt_win, mine)
        self._check("bnd", x_win[:, [0, -1]], mine[:, [0, -1]])
        out = x_gt_raw.clone()
        out[:, ctx:tgt] = x_win[:, 1:-1]
        return out

    def _check(self, name: str, a: Tensor, b: Tensor) -> None:
        """루트 위치 (마지막 3 차원, cm) 와 6D 회전 차이의 최댓값을 기록하고 허용치를 넘으면 에러."""
        er = float((a[..., -3:] - b[..., -3:]).abs().max())
        eq = float((a[..., :-3] - b[..., :-3]).abs().max())
        self.max_err[f"{name}_root"] = max(self.max_err[f"{name}_root"], er)
        self.max_err[f"{name}_rot"] = max(self.max_err[f"{name}_rot"], eq)
        if er > self.tol_root or eq > self.tol_rot:
            raise ValueError(f"공식 {name} 프레임이 내 정답과 다릅니다: 루트 {er:.2e} cm, 회전 {eq:.2e} (K3)")


# -----------------------------------------------------------------------------
# 방법별 예측
# -----------------------------------------------------------------------------
@dataclass
class BatchPred:
    """배치 하나의 방법별 결과 (정렬 좌표).

    gpos_gt  : (B, L, J, 3) 정답 전역 위치,  grot_gt : (B, L, J, 3, 3)
    body     : {방법: (grot (B,L,J,3,3), gpos (B,L,J,3))}   BODY_METHODS
    feet     : {방법: (B, L, 4, 3)}  발 4 관절 (전신 방법은 FK 에서, 발 전용은 모델 출력)
    feet_gt  : (B, L, 4, 3) 정답 발 4 관절 [LeftFoot, LeftToe, RightFoot, RightToe]
    contacts : (B, L, 4) 정답 접촉 라벨 (bool, 데이터셋, H4)
    frames   : transition slice [ctx, ctx + trans)
    x_gt_raw : (B, L, D),  offsets (B, 1, J, 3)
    """

    gpos_gt: Tensor
    grot_gt: Tensor
    body: dict
    feet: dict
    feet_gt: Tensor
    contacts: Tensor
    frames: slice
    x_gt_raw: Tensor
    offsets: Tensor


@torch.no_grad()
def foot_batch(pb, batch: dict, L: int, models: Models) -> FootBatch:
    """정답 창 pb → 발 전용 모델 입력용 FootBatch (feet_to_body.evaluate.predict_bodies 와 같은 방식)."""
    B = pb.x_gt.shape[0]
    labels = cut_batch(batch, 0, L)["contacts"].to(device=pb.x_gt.device, dtype=pb.x_gt.dtype)
    foot_raw = pb.gpos_gt[:, :, foot_indices(models.ctx.skel)].reshape(B, L, FOOT_DIM)
    return FootBatch(pb=pb, foot_raw=foot_raw, foot=models.foot.foot_norm.normalize(foot_raw), contact=labels)


# -----------------------------------------------------------------------------
# B1: 발 → 몸 모델의 창 규칙 (K14)
# -----------------------------------------------------------------------------
def body_train_window(body: BodyRun) -> int:
    """몸 run 의 학습 창 길이 (experiments/<run>/config.yaml 의 data.splits.train.window, 발 → 몸 은 42)."""
    return int(body.cfg["data"]["splits"]["train"]["window"])


def pad_body_inputs(x_gt: Tensor, cond: Tensor, tgt: int, train_window: int) -> tuple[Tensor, Tensor]:
    """몸 모델 입력을 학습 창 길이로 늘리고, target 뒤 발 조건을 target 값으로 고정한다 [결정 K14].

    입력:
        x_gt  : (B, L, D)  정규화된 정답 전신 (평가 창, L = ctx + trans + 2)
        cond  : (B, L, 16) 발 조건 (발 위치 12 정규화 + 접촉 4)
        tgt   : target 프레임 번호 (= ctx + trans)
        train_window : 몸 모델의 학습 창 (42)
    출력:  (B, W, D), (B, W, 16),  W = max(L, train_window)
        x_gt 의 늘린 프레임은 마지막 프레임 복사다. target 뒤 프레임은 data mask (m_in) 가 0 이라
        build_context_input 에서 0 이 되므로, 이 값은 모델에 들어가지 않는다 (정답을 더 쓰지 않음).
        cond 는 target 뒤 (target+1 부터) 를 모두 target 프레임 값으로 바꾼다 (hold_after_target).
    """
    B, L, _ = x_gt.shape
    W = max(L, int(train_window))
    if W > L:
        x_gt = torch.cat([x_gt, x_gt[:, -1:].expand(B, W - L, x_gt.shape[2])], dim=1)
        cond = torch.cat([cond, cond[:, -1:].expand(B, W - L, cond.shape[2])], dim=1)
    return x_gt, hold_after_target(cond, tgt)


@torch.no_grad()
def run_body_window(body: BodyRun, x_gt: Tensor, cond: Tensor, spec: TransitionSpec, layout,
                    body_window: str = "eval") -> Tensor:
    """발 → 몸 모델 한 번 실행. 출력 (B, L, D) 정규화된 전신 (transition 은 예측, 나머지는 정답).

    body_window:
        "eval"       : 평가 창 그대로 (A 단계, feet_to_body.evaluate.predict_bodies 와 같은 계산)
        "train_hold" : pad_body_inputs 로 학습 창까지 늘려 실행하고 앞 L 프레임만 돌려준다 (K14)
    """
    if body_window not in BODY_WINDOWS:
        raise ValueError(f"body_window 는 {BODY_WINDOWS} 중 하나: {body_window!r}")
    if body_window == "eval":
        return run_body_model(body.model, x_gt, cond, spec, layout, body.attend_all)
    L = x_gt.shape[1]
    xp, cp = pad_body_inputs(x_gt, cond, spec.target_idx, body_train_window(body))
    return run_body_model(body.model, xp, cp, spec, layout, body.attend_all)[:, :L]


@torch.no_grad()
def predict_batch(batch: dict, idx: slice, trans: int, models: Models, off: OfficialPreds | None,
                  methods=BODY_METHODS + FEET_ONLY, body_window: str = "eval") -> BatchPred:
    """평가셋 배치 하나 → 방법별 전신 (FK) 과 발 위치.

    입력:  batch (LafanDataset 배치, 길이 W ≥ ctx + trans + 2), idx = 이 배치의 클립 행 범위 (공식 npz 용)
    전신 방법 (K1):
        f2b_pred / f2b_pred_post / ctx_post / two_stage / interp : feet_to_body.evaluate.predict_bodies (body_pred, foot)
        f2b_gt  : predict_bodies (body_gt, 정답 발)
        off_*   : OfficialPreds.x_raw
    발 전용:  foot_only = f2b_pred 에 조건으로 준 발 (foot_only/best 예측), foot_g22 = predicted_cond(foot_g22)
    B2 (K15, K18, body_window="train_hold" 에서만):
        foot_det      : 발 전용 Detail 의 발 (foot_detail.evaluate.foot_detail_cond, 1 단계 = models.foot)
        f2b_fdet_post : body_pred 몸 모델 (재학습 없음) 에 foot_det 의 발 조건 → run_body_window → 후처리 (식 23)
    body_window (K14): "eval" = A 단계 그대로. "train_hold" = 발 → 몸 세 방법만 run_body_window 로 다시 계산
                       (나머지 방법은 창과 무관하므로 같은 값)
    """
    if body_window not in BODY_WINDOWS:
        raise ValueError(f"body_window 는 {BODY_WINDOWS} 중 하나: {body_window!r}")
    want_b2 = [m for m in B2_METHODS if m in methods]
    if want_b2 and body_window != "train_hold":
        raise ValueError(f"{want_b2} 는 K15 에 따라 body_window='train_hold' 로만 계산합니다.")
    if want_b2 and models.foot_det is None:
        raise ValueError("발 전용 Detail 이 없습니다 (load_models(..., foot_det=True)).")
    run = models.ctx
    m1 = [m for m in ("ctx_post", "two_stage", "interp") if m in methods]
    want_pred = [m for m in ("f2b_pred", "f2b_pred_post") if m in methods]
    x_raw: dict[str, Tensor] = {}
    if body_window == "eval":                                   # A 단계와 같은 코드 경로 (결과가 바뀌지 않게)
        names1 = m1 + [F2B_NAMES[m] for m in want_pred]
        if "foot_only" in methods and "body_pred" not in names1:
            names1.append("body_pred")
        bp = predict_bodies(batch, trans, run, names1, body=models.body_pred, foot=models.foot, det=models.det)
        pb, spec = bp.pb, bp.spec
        L = pb.x_gt.shape[1]
        x_raw.update({m: bp.preds[m] for m in m1})
        for m in want_pred:
            x_raw[m] = bp.preds[F2B_NAMES[m]]
        if "f2b_gt" in methods:
            x_raw["f2b_gt"] = predict_bodies(batch, trans, run, ["body_gt"], body=models.body_gt).preds["body_gt"]
        feet_pred = bp.cond_feet.get("body_pred")
    else:                                                       # B1: 발 → 몸 만 학습 창 규칙으로
        bp = predict_bodies(batch, trans, run, m1, det=models.det)
        pb, spec = bp.pb, bp.spec
        L = pb.x_gt.shape[1]
        x_raw.update({m: bp.preds[m] for m in m1})
        fb = foot_batch(pb, batch, L, models)                   # 발 통계는 load_models 에서 같음을 확인함
        feet_pred = None
        if want_pred or "foot_only" in methods:
            cond_p, feet_pred = predicted_cond(models.foot, fb, spec, run.layout)   # 발 전용 모델: 창과 무관
            y = run_body_window(models.body_pred, pb.x_gt, cond_p, spec, run.layout, body_window)
            if "f2b_pred" in methods:
                x_raw["f2b_pred"] = run.norm.denormalize(y)
            if "f2b_pred_post" in methods:
                x_raw["f2b_pred_post"] = run.norm.denormalize(postprocess(y, pb.x_gt, spec))   # 식 23
        if "f2b_gt" in methods:
            y = run_body_window(models.body_gt, pb.x_gt, foot_condition(fb), spec, run.layout, body_window)
            x_raw["f2b_gt"] = run.norm.denormalize(y)
        feet_det = None
        if want_b2:                                             # B2: 발 전용 Detail 의 발 (창과 무관, key mask)
            cond_d, feet_det = foot_detail_cond(models.foot_det, models.foot, fb, spec, run.layout)
            if "f2b_fdet_post" in methods:
                y = run_body_window(models.body_pred, pb.x_gt, cond_d, spec, run.layout, body_window)
                x_raw["f2b_fdet_post"] = run.norm.denormalize(postprocess(y, pb.x_gt, spec))   # 식 23
    for m in ("off_two_stage", "off_ctx_post"):
        if m in methods:
            x_raw[m] = off.x_raw(m, idx, pb.x_gt_raw, run.ctx, run.layout.dim)

    grot_gt, gpos_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, run.skel, run.layout)
    fidx = foot_indices(run.skel)
    body, feet = {}, {}
    for m, xr in x_raw.items():
        grot, gpos = global_rot_pos(xr, pb.offsets, run.skel, run.layout)
        body[m] = (grot, gpos)
        feet[m] = gpos[:, :, fidx]
    B = gpos_gt.shape[0]
    if "foot_only" in methods:
        feet["foot_only"] = feet_pred.reshape(B, L, N_FOOT, 3)
    if "foot_det" in methods:
        feet["foot_det"] = feet_det.reshape(B, L, N_FOOT, 3)
    if "foot_g22" in methods:
        fb = foot_batch(pb, batch, L, models)
        feet["foot_g22"] = predicted_cond(models.foot_g22, fb, spec, run.layout)[1].reshape(B, L, N_FOOT, 3)
    contacts = cut_batch(batch, 0, L)["contacts"].to(pb.x_gt.device) > 0.5
    return BatchPred(gpos_gt, grot_gt, body, feet, gpos_gt[:, :, fidx], contacts, spec.seq_slice, pb.x_gt_raw,
                     pb.offsets)


# -----------------------------------------------------------------------------
# 발 오차 분해 (A2, K4)
# -----------------------------------------------------------------------------
DECOMP_KEYS = ("l2", "xz", "y", "cen", "rel_cen", "root", "rel_root",
               "sq_l2", "sq_xz", "sq_y", "sq_cen", "sq_rel_cen", "sq_root", "sq_rel_root")


def foot_error_parts(feet_p: Tensor, feet_g: Tensor, frames: slice, root_p: Tensor | None = None,
                     root_g: Tensor | None = None) -> dict[str, Tensor]:
    """발 오차를 (전체 위치 / 상대 위치 / 높이) 로 나눈 관절·프레임별 값 [결정 K4].

    e_j = p̂_j − p_j (발 4 관절),  e_xz = 수평 성분,  ē_xz = 4 관절 평균 (발 중심 오차)
        l2 = ‖e‖, xz = ‖e_xz‖, y = |e_y|
        cen = ‖ē_xz‖ (프레임마다 같은 값을 4 관절에 줌), rel_cen = ‖e_xz − ē_xz‖
        root = ‖XZ(r̂ − r)‖, rel_root = ‖e_xz − XZ(r̂ − r)‖   (루트가 있을 때만, 없으면 nan)
        sq_* = 같은 것의 제곱. 프레임마다 mean_j sq_xz = sq_cen + mean_j sq_rel_cen (정확한 분해)
    입력:  feet_p, feet_g (B, L, 4, 3), root_p, root_g (B, L, 3) 또는 None
    출력:  {키: (B, n, 4)}
    """
    e = feet_p[:, frames] - feet_g[:, frames]                                  # (B, n, 4, 3)
    exz = e[..., [0, 2]]
    cen = exz.mean(dim=2, keepdim=True)                                        # (B, n, 1, 2)
    rel = exz - cen
    shape = e.shape[:-1]
    out = {"l2": e.norm(dim=-1), "xz": exz.norm(dim=-1), "y": e[..., 1].abs(),
           "cen": cen.norm(dim=-1).expand(shape), "rel_cen": rel.norm(dim=-1)}
    if root_p is not None:
        er = (root_p[:, frames] - root_g[:, frames])[..., [0, 2]][:, :, None]   # (B, n, 1, 2)
        out["root"] = er.norm(dim=-1).expand(shape)
        out["rel_root"] = (exz - er).norm(dim=-1)
    else:
        nan = torch.full(shape, float("nan"), dtype=e.dtype, device=e.device)
        out["root"], out["rel_root"] = nan, nan.clone()
    for k in ("l2", "xz", "y", "cen", "rel_cen", "root", "rel_root"):
        out[f"sq_{k}"] = out[k] ** 2
    return out


def thirds(n: int, device=None) -> Tensor:
    """transition 프레임 k ∈ [0, n) → 구간 번호 ⌊3k/n⌋ (0 앞, 1 중간, 2 끝). 출력 (n,) long."""
    return torch.div(torch.arange(n, device=device) * 3, n, rounding_mode="floor")


class DecompAccumulator:
    """발 오차 분해의 합을 (방법, 접촉, 구간) 별로 모은다 (A2). 접촉 = 정답 라벨 (관절·프레임별)."""

    def __init__(self):
        self.sums: dict[tuple, dict[str, float]] = {}

    def add(self, method: str, parts: dict[str, Tensor], contact: Tensor) -> None:
        """parts {키: (B, n, 4)}, contact (B, n, 4) bool."""
        n = contact.shape[1]
        q = thirds(n, contact.device)[None, :, None].expand_as(contact)
        for c in (0, 1):
            for t in (0, 1, 2):
                m = (contact == bool(c)) & (q == t)
                cnt = int(m.sum())
                d = self.sums.setdefault((method, c, t), {k: 0.0 for k in DECOMP_KEYS} | {"n": 0})
                d["n"] += cnt
                if cnt:
                    for k in DECOMP_KEYS:
                        d[k] += float(parts[k][m].double().sum())

    def rows(self) -> list[dict]:
        """[{method, contact, third, n, <키 합> ...}] (평균 = 합 / n 은 분석 단계에서)."""
        return [{"method": m, "contact": c, "third": t, **v} for (m, c, t), v in sorted(self.sums.items())]


# -----------------------------------------------------------------------------
# 클립별 지표 (A1, A3, A4, A5)
# -----------------------------------------------------------------------------
def skate_cfg_frames(rcfg: dict, fps: float) -> dict:
    """reinforce.yaml skate_ratio → skating_ratio_per_clip 인자 (주 정의, 민감도) [결정 K8].

    주: 속도 문턱 speed_cm_s / fps (cm/프레임), 창 = round(window_s · fps) 를 가장 가까운 홀수로.
    """
    sc = rcfg["skate_ratio"]
    w = int(round(float(sc["window_s"]) * fps))
    if w % 2 == 0:
        w += 1 if (float(sc["window_s"]) * fps) >= w else -1
    main = {"height_cm": float(sc["height_cm"]), "speed_cm_per_frame": float(sc["speed_cm_s"]) / fps, "window": w}
    var = {"height_cm": float(sc["height_cm"]), "speed_cm_per_frame": float(sc["variant"]["speed_cm_per_frame"]),
           "window": int(sc["variant"]["window"])}
    return {"main": main, "variant": var}


@torch.no_grad()
def clip_metrics(bp: BatchPred, method: str, mean: Tensor, std: Tensor, q_gt: Tensor, skate: dict,
                 f4_height: float) -> tuple[dict[str, np.ndarray], tuple[np.ndarray, np.ndarray] | None, dict]:
    """방법 하나의 클립별 지표.

    출력:
        per_clip : {"L2P", "L2Q", "gpos_l2", "foot_l2", "foot_skate", "skate_ratio", "skate_ratio_v",
                    "foot_xz", "foot_y", "foot_cen", "foot_rel_cen", "foot_root", "foot_rel_root",
                    "sq_xz", "sq_y", "sq_cen", "sq_rel_cen", "root_xz"} 각 (B,) numpy
                   (발만 있는 방법은 전신 지표가 nan)
        npss     : (emd (B, J*4), weight (B, J*4)) 또는 None (발만 있는 방법)
        parts    : foot_error_parts 결과 (분해 누적용)
    """
    s = bp.frames
    B = bp.gpos_gt.shape[0]
    feet = bp.feet[method]                                                      # (B, L, 4, 3)
    nan = np.full(B, np.nan)
    out: dict[str, np.ndarray] = {}
    npss = None
    root_p = root_g = None
    if method in bp.body:
        grot, gpos = bp.body[method]
        out["L2P"] = l2p_per_clip(gpos, bp.gpos_gt, mean.to(gpos), std.to(gpos), s).cpu().numpy()
        q = global_quats(grot)
        out["L2Q"] = l2q_per_clip(q, q_gt, s).cpu().numpy()
        npss = npss_parts(q, q_gt, s)
        out["gpos_l2"] = (gpos[:, s] - bp.gpos_gt[:, s]).norm(dim=-1).mean(dim=(1, 2)).cpu().numpy()
        root_p, root_g = gpos[:, :, 0], bp.gpos_gt[:, :, 0]
        out["root_xz"] = (root_p[:, s] - root_g[:, s])[..., [0, 2]].norm(dim=-1).mean(dim=1).cpu().numpy()
    else:
        for k in ("L2P", "L2Q", "gpos_l2", "root_xz"):
            out[k] = nan.copy()
    parts = foot_error_parts(feet, bp.feet_gt, s, root_p, root_g)
    for k in ("l2", "xz", "y", "cen", "rel_cen", "root", "rel_root"):
        out[f"foot_{k}"] = parts[k].mean(dim=(1, 2)).cpu().numpy()
    for k in ("sq_xz", "sq_y", "sq_cen", "sq_rel_cen"):
        out[k] = parts[k].mean(dim=(1, 2)).cpu().numpy()
    toes = feet[:, :, list(TOE_IN_FEET)]                                       # (B, L, 2, 3)
    out["foot_skate"] = foot_skating_per_clip(toes, [0, 1], f4_height, s).cpu().numpy()
    out["skate_ratio"] = skating_ratio_per_clip(toes, [0, 1], s, **skate["main"]).cpu().numpy()
    out["skate_ratio_v"] = skating_ratio_per_clip(toes, [0, 1], s, **skate["variant"]).cpu().numpy()
    return out, npss, parts


def joint_names() -> tuple[str, ...]:
    """발 4 관절 이름 (분해 표 설명용)."""
    return FOOT_JOINT_NAMES


def out_dir(rcfg: dict) -> Path:
    """결과 폴더 (reinforce.yaml out_dir = outputs/reinforce; eval_all/analyze 의 --tag 가 있으면 그 아래 폴더)."""
    p = resolve_path(rcfg["out_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def hold_after_target(cond: Tensor, tgt: int) -> Tensor:
    """발 조건 (B, W, 16) 의 target 뒤 프레임 (tgt+1 ..) 을 target 프레임 값으로 바꾼 새 텐서 [K9 진단].

    target 뒤의 정답 발 (미래 정보) 을 없애고 창 길이만 학습 (42) 과 맞출 때 쓴다 (reinforce/diag_short.py).
    """
    out = cond.clone()
    out[:, tgt + 1:] = cond[:, tgt:tgt + 1]
    return out
