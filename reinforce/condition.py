"""
발 조건 기준선 (사후 IK) 과 바꾼 발 만들기 (docs/assumptions.md K22)
================================================================

무엇을 하나
    K20 주장 ("발 궤적을 주면 발 → 몸 모델이 그 발을 따르는 전신을 만들고 공식 Two-stage 보다 정확·덜 미끄러짐") 은
    발 정보가 없는 기준선과 비교한 것이라 공정하지 않다. 여기서는 같은 발 정보를 쓰는 가장 단순한 기준선과
    "사용자가 바꾼 발" 을 만든다.

    ik_to_feet      : 바탕 방법 (예: 공식 Two-stage) 의 출력을 준 발에 두 다리 IK 로 맞춘다 (_ik).
                      root_shift=True 면 IK 전에 루트 수평 위치를 발 중심 차이만큼 옮긴다 (_rik, 더 강한 기준선).
    footstep_weights: 발 하나의 편집 가중치 w(k) ∈ [0, 1]. 디딘 구간은 일정 (미끄러지지 않음), 경계는 0.
    edit_feet       : 정답 발을 transition 안에서 옆 (z) / 앞 (x) 으로 d · w(k) 만큼 옮긴 "바꾼 발".
    leg_extension   : 다리가 거의 끝까지 펴진 (IK 가 닿지 않을 때 생김) 다리·프레임 비율 (자연스러움 대용 지표).
    leg_extended    : 같은 기준의 프레임 · 다리별 참/거짓 (K30 영상용). transition 평균 = leg_extension.
    boundary_jump_parts : 경계 점프 (J8) 를 시작 경계와 끝 경계로 나눈 값 (K26 기술 지표). 둘의 평균 = 기존 경계 점프.

좌표: 모두 정렬 좌표 (마지막 context 프레임의 루트 XZ = 0, +X 방향, Y 위, cm). 발 4 관절 순서는
      foot_only.data.FOOT_JOINT_NAMES = [LeftFoot, LeftToe, RightFoot, RightToe] (발목, 발가락).
shape: B = 배치, L = 창 길이 (ctx + trans + 2), J = 22, D = 135.

쓰는 곳: reinforce/eval_k22.py, reinforce/render_k30.py, tests/test_reinforce.py (boundary_jump_parts 는 K26, leg_extended 는 K30)
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor

from src.data.representation import FeatureLayout, decode_pose, encode_pose
from src.data.skeleton import Skeleton, forward_kinematics, local_positions_from_root, rotation_between, two_bone_ik
from src.evaluation.inference import LEGS

AXES = {"x": 0, "z": 2}            # 편집 축 (정렬 좌표: x = 앞, z = 옆)
FOOT_JOINTS = ((0, 1), (2, 3))     # 발 4 관절 배열 안에서 (왼 발목, 왼 발가락), (오른 발목, 오른 발가락)


def _frame_mask(B: int, L: int, frames: slice, device) -> Tensor:
    """(B, L) bool: transition 프레임 [s, e) 만 True."""
    m = torch.zeros(B, L, dtype=torch.bool, device=device)
    m[:, frames] = True
    return m


def ik_to_feet(x_raw: Tensor, offsets: Tensor, skel: Skeleton, frames: slice, feet_target: Tensor,
               root_shift: bool = False) -> Tensor:
    """바탕 출력을 준 발에 맞춘다 (사후 IK 기준선) [결정 K22 E1].

    transition 프레임마다 두 다리에 대해
      (0) root_shift=True 이면 먼저 루트 XZ 를 (준 발 4 관절 평균 − 바탕 발 4 관절 평균) 의 XZ 만큼 옮긴다
      (1) 2-뼈 IK (two_bone_ik): 엉덩이는 그대로, 발목을 준 발목 위치에 (닿지 않으면 다리를 최대로 폄).
          허벅지·정강이 전역 회전을 최소 회전으로 돌린다 (J9 foot_lock 과 같은 방식)
      (2) 발 (Foot) 전역 회전을 최소 회전으로 돌려 "새 발목 → 발가락" 방향을 "새 발목 → 준 발가락" 에 맞춘다
          (180° 에 가까우면 돌리지 않음: rotation_between 이 다루지 않는 경우)
    바뀌는 것: 루트 XZ (root_shift 일 때), UpLeg · Leg · Foot 로컬 회전. 상체, 발가락 로컬 회전, 뼈 길이는 그대로.

    입력:
        x_raw       : (B, L, D) 정규화 전 바탕 출력 (transition 밖은 정답)
        offsets     : (B, 1, J, 3) 뼈 offset
        frames      : transition slice [s, e)
        feet_target : (B, L, 4, 3) 준 발 [LeftFoot, LeftToe, RightFoot, RightToe] (cm)
    출력:  (B, L, D) 새 x_raw (transition 밖은 입력과 같음)
    """
    layout = FeatureLayout(skel.num_joints)
    if x_raw.shape[-1] != layout.dim:
        raise ValueError(f"x_raw 마지막 차원 {x_raw.shape[-1]} ≠ {layout.dim}")
    B, L = x_raw.shape[:2]
    m = _frame_mask(B, L, frames, x_raw.device)                               # (B, L)
    root, rot = decode_pose(x_raw, layout)                                     # (B,L,3), (B,L,J,3,3)
    parents = skel.parents
    if root_shift:
        _, gpos0 = forward_kinematics(rot, local_positions_from_root(root, offsets), parents)
        fidx = [skel.names.index(n) for leg in LEGS for n in leg[2:]]         # LeftFoot, LeftToe, RightFoot, RightToe
        delta = (feet_target - gpos0[:, :, fidx]).mean(dim=2)                  # (B, L, 3)
        root = root.clone()
        for ax in (0, 2):
            root[..., ax] = torch.where(m, root[..., ax] + delta[..., ax], root[..., ax])
    grot, gpos = forward_kinematics(rot, local_positions_from_root(root, offsets), parents)
    new_rot = rot.clone()
    for leg_i, names in enumerate(LEGS):
        hip, knee, ankle, toe = (skel.names.index(n) for n in names)
        a_i, t_i = FOOT_JOINTS[leg_i]
        ankle_t, toe_t = feet_target[:, :, a_i], feet_target[:, :, t_i]       # (B, L, 3)
        knee_n, ankle_n = two_bone_ik(gpos[..., hip, :], gpos[..., knee, :], gpos[..., ankle, :], ankle_t)
        r1 = rotation_between(gpos[..., knee, :] - gpos[..., hip, :], knee_n - gpos[..., hip, :])
        up_n = r1 @ grot[..., hip, :, :]
        shin = (r1 @ (gpos[..., ankle, :] - gpos[..., knee, :])[..., None])[..., 0]
        leg_n = rotation_between(shin, ankle_n - knee_n) @ r1 @ grot[..., knee, :, :]
        cur = gpos[..., toe, :] - gpos[..., ankle, :]                          # 지금 발 방향 (발 전역 회전과 함께 돎)
        tgt = toe_t - ankle_n
        cos = (cur * tgt).sum(-1) / (cur.norm(dim=-1) * tgt.norm(dim=-1)).clamp_min(1e-8)
        r2 = rotation_between(cur, tgt)
        eye = torch.eye(3, dtype=r2.dtype, device=r2.device).expand_as(r2)
        r2 = torch.where((cos > -0.999)[..., None, None], r2, eye)
        foot_n = r2 @ grot[..., ankle, :, :]
        parent = grot[..., parents[hip], :, :]
        upd = {hip: parent.transpose(-1, -2) @ up_n, knee: up_n.transpose(-1, -2) @ leg_n,
               ankle: leg_n.transpose(-1, -2) @ foot_n}
        for j, r in upd.items():
            new_rot[..., j, :, :] = torch.where(m[..., None, None], r, rot[..., j, :, :])
    return encode_pose(root, new_rot)


def footstep_weights(contact: np.ndarray, s: int, e: int) -> np.ndarray:
    """발 하나의 편집 가중치 w (L,) [결정 K22 E2].

    입력:  contact (L,) bool 이 발의 접촉 (발목 또는 발가락 라벨), s = 첫 transition 프레임, e = target 프레임
    규칙 (n = e − s):
        - transition 밖 (k < s 또는 k ≥ e) 은 0
        - 접촉 구간 (연속 True) 은 구간 중심 c 에서의 값 sin(π (c − s + 1) / (n + 1)) 로 일정 → 디딘 발은 움직이지 않음
          단 경계 프레임 s − 1 또는 e 에 닿은 구간은 0 (정답 경계와 이어져야 함)
        - 나머지 (뜬 프레임) 는 앞뒤의 정해진 프레임 사이를 선형 보간
    출력:  (L,) float, 값은 [0, 1]
    """
    L = contact.shape[0]
    n = e - s
    w = np.zeros(L)
    known = np.ones(L, dtype=bool)
    known[s:e] = False
    k = s - 1
    while k <= e:                                                              # 프레임 s−1 .. e 안의 접촉 구간
        if not contact[k]:
            k += 1
            continue
        a = k
        while k + 1 <= e and contact[k + 1]:
            k += 1
        b = k
        val = 0.0 if (a <= s - 1 or b >= e) else math.sin(math.pi * ((a + b) / 2 - s + 1) / (n + 1))
        lo, hi = max(a, s), min(b, e - 1)
        if lo <= hi:
            w[lo:hi + 1] = val
            known[lo:hi + 1] = True
        k += 1
    idx = np.arange(L)
    kn = idx[known]
    w[~known] = np.interp(idx[~known], kn, w[kn])
    return w


def edit_feet(feet: Tensor, contacts: Tensor, frames: slice, axis: str, cm: float) -> tuple[Tensor, Tensor]:
    """정답 발을 옮긴 "바꾼 발" [결정 K22 E2].

    입력:
        feet     : (B, L, 4, 3) 정답 발 [LeftFoot, LeftToe, RightFoot, RightToe] (cm)
        contacts : (B, L, 4) bool 정답 접촉 라벨 (같은 순서)
        axis     : "x" (앞) 또는 "z" (옆),  cm = 편집 크기 d
    출력:  (바꾼 발 (B, L, 4, 3), 편집량 (B, L, 4, 3)). 같은 발의 두 관절은 같은 양만큼 옮긴다 (발 모양 유지).
           높이 (y) 와 접촉 라벨은 바꾸지 않는다.
    """
    if axis not in AXES:
        raise ValueError(f"axis 는 {tuple(AXES)} 중 하나: {axis!r}")
    s, e = frames.start, frames.stop
    c = contacts.detach().cpu().numpy().astype(bool)
    B, L = feet.shape[:2]
    off = torch.zeros_like(feet)
    for f, (ja, jt) in enumerate(FOOT_JOINTS):
        w = np.stack([footstep_weights(c[b, :, ja] | c[b, :, jt], s, e) for b in range(B)])   # (B, L)
        wt = torch.as_tensor(w, dtype=feet.dtype, device=feet.device) * float(cm)
        off[:, :, ja, AXES[axis]] = wt
        off[:, :, jt, AXES[axis]] = wt
    return feet + off, off


def leg_extension(gpos: Tensor, offsets: Tensor, skel: Skeleton, frames: slice, ratio: float) -> Tensor:
    """다리 펴짐 비율 (클립별) [결정 K22]: 엉덩이–발목 거리 ≥ ratio × (허벅지 + 정강이) 인 (다리, 프레임) 의 비율.

    입력:  gpos (B, L, J, 3), offsets (B, 1, J, 3), frames = transition [s, e)
    출력:  (B,) ∈ [0, 1]. 허벅지 = |offset(무릎)|, 정강이 = |offset(발목)| (로컬 offset 길이 = 뼈 길이)
    """
    out = []
    for names in LEGS:
        hip, knee, ankle = (skel.names.index(n) for n in names[:3])
        reach = offsets[:, 0, knee].norm(dim=-1) + offsets[:, 0, ankle].norm(dim=-1)          # (B,)
        d = (gpos[:, frames, hip] - gpos[:, frames, ankle]).norm(dim=-1)                      # (B, n)
        out.append((d >= ratio * reach[:, None]).float())
    return torch.cat(out, dim=1).mean(dim=1)


def leg_extended(gpos: Tensor, offsets: Tensor, skel: Skeleton, ratio: float) -> Tensor:
    """프레임 · 다리별 "펴짐" 여부 [결정 K30]: leg_extension 과 같은 기준을 모든 프레임에.

    입력:  gpos (B, L, J, 3), offsets (B, 1, J, 3), ratio (예: 0.995)
    출력:  (B, L, 2) bool, 마지막 차원 = LEGS 순서 (왼, 오른). transition 프레임의 평균 = leg_extension 값.
    """
    out = []
    for names in LEGS:
        hip, knee, ankle = (skel.names.index(n) for n in names[:3])
        reach = offsets[:, 0, knee].norm(dim=-1) + offsets[:, 0, ankle].norm(dim=-1)          # (B,)
        d = (gpos[:, :, hip] - gpos[:, :, ankle]).norm(dim=-1)                                # (B, L)
        out.append(d >= ratio * reach[:, None])
    return torch.stack(out, dim=-1)


def boundary_jump_parts(gpos_pred: Tensor, gpos_gt: Tensor, frames: slice) -> tuple[Tensor, Tensor]:
    """경계 점프 (J8, cm/frame) 를 두 경계로 나눈 값 [결정 K26].

    src.evaluation.metrics.boundary_jump_per_clip 과 같은 계산이고, 평균하지 않고 두 경계를 따로 돌려준다.
        시작: (g_s − g_{s−1})_예측 − (g_s − g_{s−1})_정답,  끝: (g_e − g_{e−1})_예측 − (g_e − g_{e−1})_정답
        관절별 L2 → 관절 평균.
    context (s − 1) 와 target (e) 프레임이 정답과 같으면, 시작 값 = 첫 transition 프레임의 관절 평균 위치 오차,
    끝 값 = 마지막 transition 프레임의 관절 평균 위치 오차다.

    입력:  gpos_pred, gpos_gt (B, T, J, 3), frames = transition 구간 [s, e)
    출력:  (시작 (B,), 끝 (B,))
    """
    s, e = frames.start, frames.stop
    out = []
    for a, b in ((s - 1, s), (e - 1, e)):
        d = (gpos_pred[:, b] - gpos_pred[:, a]) - (gpos_gt[:, b] - gpos_gt[:, a])   # (B, J, 3)
        out.append(d.norm(dim=-1).mean(dim=-1))
    return out[0], out[1]
