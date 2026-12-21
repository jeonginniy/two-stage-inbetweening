"""
발 전용 Detail 모델: Detail Transformer (논문 3.4) 를 그대로 쓰고 입출력 차원만 바꾼다 [결정 K15]
=============================================================================================

    load_foot_detail_config   configs/foot_detail.yaml (또는 주어진 경로) → dict
    build_foot_detail         설정 dict + FeatureLayout → DetailTransformer
                              (d_in = D + 16 + d_mask = 152, d_pose = 12, n_contact = 4)

구조 (src/models/detail_transformer.py): 입력 MLP → pre-LN Transformer 블록 6개 (상대 위치 어텐션,
Keyframe PE 없음) → LayerNorm → 출력 MLP. 출력 앞 12 = 발 위치 (정규화된 절대값), 뒤 4 = 접촉 로짓.
바뀐 곳은 처음과 마지막 선형층의 차원뿐이다. 숫자 135 는 여기 적지 않고 FeatureLayout 에서 받는다.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from feet_to_body.data import COND_DIM
from foot_only.data import FOOT_DIM, N_FOOT
from src.config import CONFIG_DIR, resolve_path
from src.data.representation import FeatureLayout
from src.models.detail_transformer import DetailTransformer


def load_foot_detail_config(path: str | Path | None = None) -> dict[str, Any]:
    """configs/foot_detail.yaml (또는 주어진 yaml 경로) → dict."""
    p = resolve_path(path) if path else CONFIG_DIR / "foot_detail.yaml"
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_foot_detail(model_cfg: dict[str, Any], layout: FeatureLayout) -> DetailTransformer:
    """configs/foot_detail.yaml 의 model 절 → DetailTransformer.

    입력 차원 = layout.dim (전신 D = 135) + COND_DIM (발 위치 12 + 접촉 4) + d_mask (1) = 152
    출력 = 발 위치 FOOT_DIM (12) + 접촉 N_FOOT (4)   (forward 는 (발 위치 (B,T,12), 접촉 로짓 (B,T,4)) 을 돌려줌)
    """
    cfg = dict(model_cfg)
    d_mask = int(cfg.pop("d_mask", 1))
    if d_mask != 1:
        raise NotImplementedError("지금은 프레임 단위 마스크 (d_mask=1) 만 지원합니다.")
    return DetailTransformer(d_in=layout.dim + COND_DIM + d_mask, d_pose=FOOT_DIM, n_contact=N_FOOT, **cfg)
