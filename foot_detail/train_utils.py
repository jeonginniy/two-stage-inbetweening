"""
발 전용 Detail 학습/검증 한 스텝 (B2, docs/assumptions.md K15)
=============================================================

    stage1_condition     고정된 발 전용 모델 (1 단계) → 발 조건 (B, T, 16). 제약 (midway) 프레임은 정답으로 되돌림
    foot_detail_forward  발 조건 + 정답 창 → 발 전용 Detail → transition 만 교체 → 손실 dict + 예측
    foot_losses          손실 (발 전용 모델과 같은 식, H7)
    validate             val 분할에서 transition 길이별 손실·발 L2·접촉 지표. 같은 배치의 1 단계 값도 같이 잰다

두 단계 흐름 (논문 3.4 의 Context → Detail 과 같은 모양)
-------------------------------------------------------
    정답 창 (B, T, ...) ─▶ 1 단계 발 전용 모델 (고정, key mask: 아는 프레임만 봄)
                          → transition 의 발 위치 12 + 접촉 확률 4 를 채움 (그 밖은 정답)
                       ─▶ 발 조건 cond (B, T, 16): 발 위치는 정규화 공간, 접촉은 0~1
                       ─▶ 2 단계 입력 (B, T, 152) = [전신 135 (아는 프레임만) | cond 16 | m_in 1]
                          (feet_to_body.data.build_body_input 과 같은 배치)
                       ─▶ DetailTransformer (마스크 = 그림 5b: target 까지 모든 프레임, target 뒤는 key 에서 가림, G2)
                       ─▶ 발 위치 12 (정규화된 절대값) + 접촉 로짓 4, transition 만 교체

프레임 번호 예 (context_len 10, trans 30, window 42):
    0..9 context | 10..39 transition | 40 target | 41 (target 다음: key 에서 가려서 2 단계 출력에 영향 없음)

손실 [foot_only H7, 결정 K15] (transition 프레임 [t_ctx, target) 만, 제약 프레임 포함)
    L_pos     = mean |p̂ − p|            p = 정렬 좌표 발 위치 (cm), 12 좌표 평균 (L1)
    L_contact = BCE(sigmoid(logit), c)   c = 데이터셋 접촉 라벨 (0/1)
    L         = w_pos·L_pos + w_contact·L_contact

shape 표기: B = 배치, T = 프레임 (창), D = 135, n = transition 프레임 수.
좌표: 학습용 정렬 좌표 (마지막 context 프레임 루트 XZ = 0, +X 방향, Y 위, cm).
"""

from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from feet_to_body.data import build_body_input
from feet_to_body.evaluate import predicted_cond
from foot_only.data import FOOT_DIM, FOOT_JOINT_NAMES, N_FOOT, FootBatch, prepare_foot_batch
from foot_only.evaluate import FootRun
from src.data.representation import FeatureLayout, ZScoreNormalizer
from src.data.skeleton import Skeleton
from src.training.context_inputs import TransitionSpec, merge_prediction
from src.training.detail import detail_key_mask


@torch.no_grad()
def stage1_condition(stage1: FootRun, fb: FootBatch, spec: TransitionSpec,
                     layout: FeatureLayout) -> tuple[Tensor, Tensor]:
    """1 단계 (발 전용 모델, 고정) 의 예측 → 2 단계 입력용 발 조건.

    입력:  stage1 (load_foot_run 결과, eval 모드), fb (prepare_foot_batch 결과), spec
    출력:
        cond      : (B, T, 16) = 정규화한 발 위치 12 ⊕ 접촉 4.
                    transition = 1 단계 예측 (접촉은 확률), context·target·그 뒤 = 정답,
                    제약 (midway) 프레임 = 정답 (src.training.detail.build_detail_input 과 같은 규칙, 논문 3.4)
        foot_raw  : (B, T, 12) 1 단계 발 위치 (cm, 정렬 좌표). 제약 프레임도 1 단계 예측 그대로 (비교용)
    gradient 는 흐르지 않는다 (1 단계는 학습하지 않음, 논문 3.6.1 의 Context 고정과 같음).
    """
    cond, foot_raw = predicted_cond(stage1, fb, spec, layout)
    if spec.midway:
        idx = list(spec.midway)
        gt = torch.cat([fb.foot, fb.contact.to(fb.foot.dtype)], dim=-1)         # (B, T, 16)
        cond = cond.clone()
        cond[:, idx] = gt[:, idx]
    return cond, foot_raw


def foot_losses(foot_pred: Tensor, logit: Tensor, fb: FootBatch, spec: TransitionSpec,
                loss_w: dict) -> dict[str, Tensor]:
    """발 전용 모델 (foot_only.train_utils.foot_forward) 과 같은 손실 [H7].

    입력:  foot_pred (B, T, 12) 발 위치 (cm), logit (B, T, 4) 접촉 로짓, fb 정답, loss_w (w_pos, w_contact, contact_pos_weight)
    출력:  {"pos" (cm), "contact" (BCE), "loss" (가중합)}   transition 프레임만
    """
    s = spec.seq_slice
    pw = loss_w.get("contact_pos_weight")
    pw = torch.as_tensor(pw, dtype=logit.dtype, device=logit.device) if pw is not None else None
    losses = {
        "pos": (foot_pred[:, s] - fb.foot_raw[:, s]).abs().mean(),
        "contact": F.binary_cross_entropy_with_logits(logit[:, s], fb.contact[:, s], pos_weight=pw),
    }
    losses["loss"] = float(loss_w.get("w_pos", 1.0)) * losses["pos"] + \
        float(loss_w.get("w_contact", 1.0)) * losses["contact"]
    return losses


def foot_detail_forward(
    model: nn.Module,
    fb: FootBatch,
    cond: Tensor,
    spec: TransitionSpec,
    layout: FeatureLayout,
    foot_norm: ZScoreNormalizer,
    loss_w: dict,
    amp_dtype: torch.dtype | None = None,
) -> tuple[dict[str, Tensor], Tensor, Tensor]:
    """2 단계 순전파 + 손실.

    입력:  model (build_foot_detail 결과), fb, cond (stage1_condition 의 (B, T, 16)), spec
    출력:
        losses    : {"loss", "pos" (cm), "contact" (BCE)}
        foot_pred : (B, T, 12) 정렬 좌표 발 위치 (cm). transition 은 2 단계 예측, 나머지는 정답
        prob      : (B, T, 4)  접촉 확률. transition 은 2 단계 예측, 나머지는 정답 라벨
    amp_dtype 를 주면 모델 부분만 autocast (손실은 원래 정밀도).
    """
    x_gt, T = fb.pb.x_gt, fb.pb.x_gt.shape[1]
    x_in = build_body_input(x_gt, cond, spec, layout)                       # (B, T, D + 16 + 1) = (B, T, 152)
    mask = detail_key_mask(T, spec, x_gt.device)                            # (T, T) target 까지 (그림 5b, G2)
    with torch.autocast(device_type=x_gt.device.type, dtype=amp_dtype or torch.float16,
                        enabled=amp_dtype is not None):
        pos_n, logit = model(x_in, mask)                                    # (B, T, 12), (B, T, 4)
    pos_n, logit = pos_n.to(x_gt.dtype), logit.to(x_gt.dtype)
    foot_pred = foot_norm.denormalize(merge_prediction(fb.foot, pos_n, spec))
    losses = foot_losses(foot_pred, logit, fb, spec, loss_w)
    prob = merge_prediction(fb.contact, torch.sigmoid(logit), spec)
    return losses, foot_pred, prob


@torch.no_grad()
def validate(
    model: nn.Module,
    stage1: FootRun,
    loader,
    trans_list: list[int],
    data_cfg: dict,
    skel: Skeleton,
    layout: FeatureLayout,
    ctx_norm: ZScoreNormalizer,
    foot_norm: ZScoreNormalizer,
    loss_w: dict,
    device,
) -> dict[str, float]:
    """val 분할, transition 길이마다 (제약 프레임 없음, 후처리 없음). 클립은 ctx + trans + 2 프레임으로 자른다.

    val{t}_loss / _pos / _contact                 학습과 같은 손실 (배치 평균)
    val{t}_foot_l2, _foot_l2_<관절>               2 단계 발 위치 L2 오차 (cm), transition 프레임 평균
    val{t}_contact_acc, _contact_f1_<관절>        2 단계 접촉 출력 (> 0.5) vs 라벨
    val{t}_stage1_foot_l2 / _stage1_contact_acc   같은 배치에서 1 단계 (발 전용 모델) 값
    → foot_only 의 log.csv 에 있는 val{t}_foot_l2 와 같은 식이라 바로 비교할 수 있다.
    """
    ctx, wf = data_cfg["context_len"], data_cfg["forward_world_axis"]
    loss_sum: dict[str, float] = defaultdict(float)
    cnt: dict[str, Tensor] = defaultdict(lambda: torch.zeros(N_FOOT, dtype=torch.float64))
    n_batches = 0
    model.eval()
    for batch in loader:
        n_batches += 1
        for trans in trans_list:
            L = ctx + trans + 2
            cut = {k: (v[:, :L] if k in ("root_pos", "local_rot", "contacts") else v) for k, v in batch.items()}
            fb = prepare_foot_batch(cut, skel, ctx_norm, foot_norm, ctx, wf, device)
            spec = TransitionSpec(ctx, ctx + trans)
            s = spec.seq_slice
            cond, feet1 = stage1_condition(stage1, fb, spec, layout)
            losses, foot_pred, prob = foot_detail_forward(model, fb, cond, spec, layout, foot_norm, loss_w)
            for k, v in losses.items():
                loss_sum[f"val{trans}_{k}"] += float(v)
            B = foot_pred.shape[0]
            lab = fb.contact[:, s] > 0.5                                                  # (B, n, 4)
            for tag, feet, pr in (("d", foot_pred, prob), ("s1", feet1, cond[..., FOOT_DIM:])):
                err = (feet[:, s] - fb.foot_raw[:, s]).reshape(B, -1, N_FOOT, 3).norm(dim=-1)   # (B, n, 4)
                cnt[f"{trans}_{tag}_l2"] += err.sum(dim=(0, 1)).double().cpu()
                p = pr[:, s] > 0.5
                cnt[f"{trans}_{tag}_ok"] += (p == lab).sum(dim=(0, 1)).double().cpu()
                cnt[f"{trans}_{tag}_tp"] += (p & lab).sum(dim=(0, 1)).double().cpu()
                cnt[f"{trans}_{tag}_fp"] += (p & ~lab).sum(dim=(0, 1)).double().cpu()
                cnt[f"{trans}_{tag}_fn"] += (~p & lab).sum(dim=(0, 1)).double().cpu()
            cnt[f"{trans}_n"] += float(lab.shape[0] * lab.shape[1])
    model.train()

    res = {k: v / max(n_batches, 1) for k, v in loss_sum.items()}
    for t in trans_list:
        n = cnt[f"{t}_n"]
        for tag, pre in (("d", ""), ("s1", "stage1_")):
            l2 = cnt[f"{t}_{tag}_l2"] / n
            res[f"val{t}_{pre}foot_l2"] = float(l2.mean())
            res[f"val{t}_{pre}contact_acc"] = float((cnt[f"{t}_{tag}_ok"] / n).mean())
            if tag == "d":
                tp, fp, fn = cnt[f"{t}_d_tp"], cnt[f"{t}_d_fp"], cnt[f"{t}_d_fn"]
                f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1.0)
                for j, name in enumerate(FOOT_JOINT_NAMES):
                    res[f"val{t}_foot_l2_{name}"] = float(l2[j])
                    res[f"val{t}_contact_f1_{name}"] = float(f1[j])
    return res
