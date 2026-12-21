"""
[연구실] 공식 기준선용 클립 목록 내보내기 (A1 1/3, docs/assumptions.md K3)
========================================================================

이 스크립트가 하는 일
--------------------
내 평가셋 (configs/eval/lengths.yaml 의 official = 공식 벤치마크 2232 클립, long = window 312 의 2151 클립) 의
클립을 **내 데이터셋 순서대로** [BVH 파일 이름, 절대 시작 프레임] 으로 적는다.
공식 clone 의 ext/reinforce_export.py 가 이 목록으로 같은 클립을 잘라 공식 모델을 돌린다.
그래서 공식 결과 npz 의 i 번째 행 = 내 평가셋의 i 번째 클립이다.

    입력: configs/eval/reinforce.yaml (길이), configs/eval/lengths.yaml (평가셋), ctx_base 의 config.yaml (context 10)
    출력: outputs/reinforce/clips.json
          {"context_len": 10,
           "sets": {"official": {"window": 65, "lengths": [5, 15, 30, 40, 45], "clips": [["aiming1_subject5.bvh", 0], ...]},
                    "long":     {"window": 312, "lengths": [60, 90], "clips": [...]}}}

실행 (프로젝트 루트, CPU 로 몇 초):
    python reinforce/export_clips.py
그다음 공식 clone 으로 복사: reinforce/README.md 의 2 단계
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_named_config, resolve_path  # noqa: E402
from src.evaluation.inference import build_eval_dataset, load_run  # noqa: E402


def clip_list(ds, start_frame: int) -> list[list]:
    """LafanDataset → [[BVH 파일 이름, 절대 시작 프레임], ...] (데이터셋 순서).

    절대 시작 = 분할의 start_frame + 데이터셋 안 시작 (공식 BvhDataSet(start_frame=0) 에서 그대로 자를 수 있게).
    """
    out = []
    for i in range(len(ds)):
        fi, st = ds.locate(i)
        out.append([ds.files[fi].name, int(start_frame + st)])
    return out


def main() -> None:
    rcfg = load_named_config("eval", "reinforce")
    ecfg = load_named_config("eval", "lengths")
    run = load_run(rcfg["ckpts"]["ctx"], device="cpu")
    out = {"context_len": run.ctx, "sets": {}}
    for set_name, lengths in rcfg["lengths"].items():
        ds, sp = build_eval_dataset(run, ecfg, set_name)
        need = run.ctx + max(lengths) + 2
        if sp["window"] < need:
            raise ValueError(f"{set_name}: window {sp['window']} < ctx + {max(lengths)} + 2")
        out["sets"][set_name] = {"window": int(sp["window"]), "offset": int(sp["offset"]),
                                 "start_frame": int(sp["start_frame"]), "actors": list(sp["actors"]),
                                 "lengths": [int(t) for t in lengths],
                                 "clips": clip_list(ds, int(sp["start_frame"]))}
        print(f"{set_name}: {len(ds)} 클립 (window {sp['window']}, offset {sp['offset']}), 길이 {lengths}")
    path = resolve_path(rcfg["official"]["clips_json"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"저장: {path}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
