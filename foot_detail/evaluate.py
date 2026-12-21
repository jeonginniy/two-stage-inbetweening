"""
발 전용 Detail 평가용 불러오기·예측 (B2, docs/assumptions.md K15, K18)
=====================================================================

쓰는 곳: reinforce/common.py (eval_all.py --foot-det), tests/test_foot_detail.py

사용 순서
---------
    stage1 = load_foot_run("experiments/foot_only/best.pth", layout, device)     # 1 단계 (발 전용 모델)
    fd = load_foot_detail_run("experiments/foot_det/best.pth", stage1, layout, device)
                                                       # 학습 때의 1 단계와 같은 체크포인트인지 확인
    cond, feet = foot_detail_cond(fd, stage1, fb, spec, layout)
                                                       # 발 조건 (B, L, 16) → 발 → 몸 모델에 그대로 넣음

두 단계 흐름 (학습과 같은 함수: foot_detail.train_utils.stage1_condition, foot_detail_forward)
    정답 창 fb ─▶ 1 단계 (고정) ─▶ 발 조건 (transition = 1 단계 예측) ─▶ 발 전용 Detail
              ─▶ 발 위치 12 + 접촉 확률 4 (transition 만 교체, 나머지는 정답)

평가 창은 ctx + trans + 2 프레임이고 학습 창 (42) 과 다를 수 있다. 두 단계 모두 key mask 를 쓰므로
(1 단계: 아는 프레임만, 2 단계: target 까지, 그림 5b / G2) transition 출력은 창 길이와 무관하다
(tests/test_foot_detail.py 의 target 뒤 프레임 테스트).

shape 표기: B = 배치, L = 창 프레임 수, D = 135.
좌표: 학습용 정렬 좌표 (마지막 context 프레임 루트 XZ = 0, +X 방향, Y 위, cm).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from foot_detail.model import build_foot_detail
from foot_detail.train_utils import foot_detail_forward, stage1_condition
from foot_only.data import FootBatch
from foot_only.evaluate import FootRun
from src.config import load_yaml, resolve_path
from src.data.representation import FeatureLayout, ZScoreNormalizer
from src.training.context_inputs import TransitionSpec
from src.training.utils import load_checkpoint

STAGE = "foot_detail"       # train_foot_detail.py 가 config.yaml 에 남기는 표시


@dataclass
class FootDetailRun:
    """학습된 발 전용 Detail 하나.

    cfg       : <run 폴더>/config.yaml (train_foot_detail.py 가 저장; stage1 = 학습 때 쓴 1 단계)
    model     : DetailTransformer (입력 152 → 발 위치 12 + 접촉 로짓 4), eval 모드
    foot_norm : 발 위치 12 정규화 통계 (1 단계와 같은 파일)
    loss_w    : cfg["loss"] (foot_detail_forward 가 손실을 계산할 때만 씀, 지표와 무관)
    """

    cfg: dict
    model: torch.nn.Module
    foot_norm: ZScoreNormalizer
    loss_w: dict
    ckpt: dict
    ckpt_path: Path

    @property
    def name(self) -> str:
        return self.ckpt_path.parent.name


def check_stage1(cfg: dict, stage1: FootRun) -> None:
    """발 전용 Detail 이 학습 때 쓴 1 단계 (cfg["stage1"]) 와 지금 주어진 1 단계가 같은지 확인한다.

    경로 (resolve 후) 와 iteration 이 모두 같아야 한다. 다르면 ValueError
    (inference.load_detail 이 다른 Context 위에서 학습한 Detail 을 거부하는 것과 같은 규칙).
    """
    s1 = cfg.get("stage1") or {}
    want = resolve_path(s1.get("ckpt", "")).resolve()
    have = Path(stage1.ckpt_path).resolve()
    it_want, it_have = s1.get("iteration"), stage1.ckpt.get("iteration")
    if want != have or it_want != it_have:
        raise ValueError(f"1 단계가 다릅니다: 학습 때 {want} (iteration {it_want}) ≠ 지금 {have} (iteration {it_have})")


def load_foot_detail_run(ckpt: str | Path, stage1: FootRun, layout: FeatureLayout,
                         device: torch.device | str) -> FootDetailRun:
    """체크포인트 + 같은 폴더 config.yaml → FootDetailRun.

    확인 (넘으면 ValueError):
        - config.stage == "foot_detail" (다른 종류의 run 이 아님), fake_data 가 아님
        - 학습 때의 1 단계 == 주어진 stage1 (check_stage1)
        - 발 정규화 통계가 stage1 과 같음 (발 조건을 같은 공간에서 주고받기 위해)
    """
    ckpt_path = resolve_path(ckpt)
    cfg_path = ckpt_path.parent / "config.yaml"
    for p in (ckpt_path, cfg_path):
        if not p.exists():
            raise FileNotFoundError(f"{p} 가 없습니다.")
    cfg = load_yaml(cfg_path)
    if cfg.get("stage") != STAGE:
        raise ValueError(f"{cfg_path} 는 발 전용 Detail run 이 아닙니다 (stage = {cfg.get('stage')!r}).")
    if cfg.get("fake_data"):
        raise ValueError(f"{cfg_path} 는 --fake-data 로 학습한 결과입니다 (평가 의미 없음).")
    check_stage1(cfg, stage1)
    ck = load_checkpoint(ckpt_path, map_location=device)
    model = build_foot_detail(cfg["model"], layout).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    foot_norm = ZScoreNormalizer.load(resolve_path(cfg["foot_stats"])).to(device=device, dtype=torch.float32)
    same = all(torch.allclose(a, b.to(a)) for a, b in ((foot_norm.mean, stage1.foot_norm.mean),
                                                       (foot_norm.std, stage1.foot_norm.std)))
    if not same:
        raise ValueError("발 정규화 통계가 1 단계와 다릅니다.")
    return FootDetailRun(cfg, model, foot_norm, dict(cfg["loss"]), ck, ckpt_path)


@torch.no_grad()
def foot_detail_cond(fd: FootDetailRun, stage1: FootRun, fb: FootBatch, spec: TransitionSpec,
                     layout: FeatureLayout) -> tuple[Tensor, Tensor]:
    """1 단계 → 발 전용 Detail → 발 조건 (feet_to_body.evaluate.predicted_cond 와 같은 형식).

    입력:  fd, stage1 (eval 모드), fb (정답 창의 FootBatch, L 프레임), spec (평가 transition)
    출력:
        cond     : (B, L, 16) = 정규화한 발 위치 12 ⊕ 접촉 확률 4.
                   transition = 발 전용 Detail 예측, 그 밖 (context·target·target 뒤) = 정답
        foot_raw : (B, L, 12) 같은 발 위치 (cm, 정렬 좌표)
    """
    cond1, _ = stage1_condition(stage1, fb, spec, layout)                         # (B, L, 16) 1 단계
    _, foot_raw, prob = foot_detail_forward(fd.model, fb, cond1, spec, layout, fd.foot_norm, fd.loss_w)
    return torch.cat([fd.foot_norm.normalize(foot_raw), prob], dim=-1), foot_raw
