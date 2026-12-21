"""
[연구실] 발 → 몸 보강 A1–A5: 모든 방법의 클립별 지표 계산 (docs/assumptions.md K1–K8)
====================================================================================

이 스크립트가 하는 일
--------------------
평가셋 (official 2232 클립, long 2151 클립) × 길이 (reinforce.yaml lengths) 마다, 배치마다:
    정답 창 (inference.prepare_window: 정렬 + z-score + FK, L = ctx + trans + 2)
    → 방법별 예측 (reinforce.common.predict_batch, K1):
        off_two_stage / off_ctx_post : 공식 예측 npz 를 내 정답 창의 transition 에 끼움 (경계·정답 일치 확인, K3)
        two_stage / ctx_post / f2b_pred / f2b_pred_post / f2b_gt / interp : 내 모델
        foot_only / foot_g22 : 발 전용 모델의 발 4 관절 (전신 없음)
    → 클립별 지표 (reinforce.common.clip_metrics):
        L2P, L2Q, NPSS 성분 (emd, 가중치), 전역 위치 L2, 발 4 관절 L2, F4 발 미끄러짐, GMD 미끄러짐 비율 (K8, 주 + 민감도),
        발 오차 분해 (K4: 발 중심 / 루트 기준 / 높이)
    → 발 오차 분해 합 (방법 × 정답 접촉 × transition 앞/중간/끝)

출력 (outputs/reinforce/perclip/, git 제외)
    <set>_t<trans>.npz   : clip_file (N,) 문자열, clip_start (N,), "<방법>__<지표>" (N,), "npss_emd__<방법>" (N, 88),
                           "npss_w" (N, 88) (정답 파워, 방법과 무관), "gt__foot_skate" / "gt__skate_ratio" / "gt__skate_ratio_v"
    <set>_t<trans>_decomp.json : DecompAccumulator.rows()
    run_info.json        : 체크포인트, iteration, 공식 예측 확인 오차, 미끄러짐 비율 설정, 시각
분석·표는 reinforce/analyze.py.

실행 (프로젝트 루트, GPU, 학습이 돌고 있지 않을 때):
    python reinforce/eval_all.py                         # 전부
    python reinforce/eval_all.py --sets official --lengths 30
    python reinforce/eval_all.py --body-window train_hold     # B1 (K14) → outputs/reinforce/b1_train_hold/perclip/
    python reinforce/eval_all.py --body-window train_hold --foot-det
                                         # B2 (K15, K18): + foot_det, f2b_fdet_post → outputs/reinforce/b2_foot_det/perclip/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval_lengths import load_bench_stats  # noqa: E402  (L2P 통계: 기존 평가와 같은 캐시)
from foot_only.evaluate import motion_name  # noqa: E402
from reinforce.common import (  # noqa: E402
    B2_BODY, B2_METHODS, BODY_METHODS, BODY_WINDOWS, FEET_ONLY, DecompAccumulator, OfficialPreds, clip_metrics, load_configs, load_models, out_dir,
    predict_batch, skate_cfg_frames,
)
from src.evaluation.inference import build_eval_dataset  # noqa: E402
from src.evaluation.metrics import foot_skating_per_clip, global_quats, skating_ratio_per_clip  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=None, choices=["official", "long"])
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="기본: reinforce.yaml lengths (각 셋)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--env", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--body-window", default="eval", choices=BODY_WINDOWS,
                    help="발 → 몸 모델 창 규칙 [K14]. eval = A 단계 (기본), train_hold = 학습 창 길이 + target 뒤 발 고정")
    ap.add_argument("--tag", default=None,
                    help="결과를 outputs/reinforce/<tag>/ 에 저장 "
                         "(기본: eval 이면 없음, train_hold 이면 b1_train_hold, --foot-det 이면 reinforce.yaml b2.tag)")
    ap.add_argument("--foot-det", action="store_true",
                    help="B2 (K15, K18): 발 전용 Detail (reinforce.yaml b2.ckpt) 의 foot_det, f2b_fdet_post 도 계산. "
                         "--body-window train_hold 가 필요")
    return ap.parse_args()


@torch.no_grad()
def eval_set_length(ds, set_name: str, trans: int, models, rcfg, mean, std, skate, f4_height: float,
                    batch_size: int, body_window: str = "eval",
                    methods=BODY_METHODS + FEET_ONLY) -> tuple[dict, list, dict]:
    """평가셋 하나 × 길이 하나. 출력: (npz 로 저장할 배열 dict, 분해 행 목록, 공식 예측 확인 오차)."""
    run = models.ctx
    off = OfficialPreds(rcfg, set_name, trans)
    if len(off) != len(ds):
        raise ValueError(f"공식 예측 {len(off)} 클립 ≠ 평가셋 {len(ds)} 클립 (clips.json 을 다시 만드세요)")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=run.env["num_workers"])
    acc: dict[str, list] = {}
    dec = DecompAccumulator()
    start = 0
    for batch in loader:
        B = batch["root_pos"].shape[0]
        idx = slice(start, start + B)
        start += B
        bp = predict_batch(batch, idx, trans, models, off, methods, body_window)
        q_gt = global_quats(bp.grot_gt)
        s = bp.frames
        toes_gt = bp.feet_gt[:, :, [1, 3]]
        acc.setdefault("gt__foot_skate", []).append(foot_skating_per_clip(toes_gt, [0, 1], f4_height, s).cpu().numpy())
        acc.setdefault("gt__skate_ratio", []).append(
            skating_ratio_per_clip(toes_gt, [0, 1], s, **skate["main"]).cpu().numpy())
        acc.setdefault("gt__skate_ratio_v", []).append(
            skating_ratio_per_clip(toes_gt, [0, 1], s, **skate["variant"]).cpu().numpy())
        contact = bp.contacts[:, s]
        w_added = False                       # NPSS 가중치 (정답 파워) 는 방법과 무관 → 배치마다 한 번만
        for m in methods:
            per, npss, parts = clip_metrics(bp, m, mean, std, q_gt, skate, f4_height)
            for k, v in per.items():
                acc.setdefault(f"{m}__{k}", []).append(v)
            if npss is not None:
                acc.setdefault(f"npss_emd__{m}", []).append(npss[0])
                if not w_added:
                    acc.setdefault("npss_w", []).append(npss[1])
                    w_added = True
            dec.add(m, parts, contact)
    arrs = {k: np.concatenate(v) for k, v in acc.items()}
    return arrs, dec.rows(), dict(off.max_err)


def main() -> None:
    args = parse_args()
    rcfg, ecfg = load_configs()
    if args.foot_det and args.body_window != "train_hold":
        raise ValueError("--foot-det 는 K15 에 따라 --body-window train_hold 와 함께 씁니다.")
    tag = args.tag or (rcfg["b2"]["tag"] if args.foot_det else
                       (None if args.body_window == "eval" else f"b1_{args.body_window}"))
    if tag:                                                       # A 단계 결과 (outputs/reinforce/perclip) 는 그대로 둔다
        rcfg["out_dir"] = f"{rcfg['out_dir']}/{tag}"
    if args.env:
        import os
        os.environ["TSI_ENV"] = args.env
    models = load_models(rcfg, args.device, foot_det=args.foot_det)
    methods = BODY_METHODS + FEET_ONLY + (B2_METHODS if args.foot_det else ())
    body_methods = BODY_METHODS + (B2_BODY if args.foot_det else ())
    run = models.ctx
    mean, std = load_bench_stats(run, ecfg)
    skate = skate_cfg_frames(rcfg, float(run.data_cfg["fps"]))
    f4_height = float(ecfg["foot_skating"]["height_threshold_cm"])
    bs = int(args.batch_size or rcfg["batch_size"])
    od = out_dir(rcfg) / "perclip"
    od.mkdir(parents=True, exist_ok=True)
    info = {"models": models.describe(), "body_window": args.body_window, "tag": tag, "methods": list(methods), "skate_ratio": skate, "f4_height_cm": f4_height, "batch_size": bs,
            "official_check": {}, "time": datetime.now().isoformat(timespec="seconds")}
    print("모델:", json.dumps(info["models"], ensure_ascii=False))
    print("미끄러짐 비율 설정 (K8):", skate)
    for set_name in args.sets or list(rcfg["lengths"]):
        ds, sp = build_eval_dataset(run, ecfg, set_name)
        files, starts = [], []
        for i in range(len(ds)):
            fi, st = ds.locate(i)
            files.append(ds.files[fi].stem)
            starts.append(int(sp["start_frame"] + st))
        cats = [motion_name(f) for f in files]
        lengths = args.lengths or rcfg["lengths"][set_name]
        for trans in lengths:
            if trans not in rcfg["lengths"][set_name]:
                raise ValueError(f"{set_name} trans {trans} 는 reinforce.yaml 에 없습니다 (공식 예측이 없음).")
            tic = time.time()
            arrs, rows, chk = eval_set_length(ds, set_name, trans, models, rcfg, mean, std, skate, f4_height, bs,
                                              args.body_window, methods)
            arrs["clip_file"] = np.array(files)
            arrs["clip_start"] = np.array(starts, dtype=np.int64)
            arrs["clip_category"] = np.array(cats)
            np.savez(od / f"{set_name}_t{trans}.npz", **arrs)
            with open(od / f"{set_name}_t{trans}_decomp.json", "w", encoding="utf-8") as f:
                json.dump(rows, f)
            info["official_check"][f"{set_name}_t{trans}"] = chk
            msg = ", ".join(f"{m} {np.nanmean(arrs[f'{m}__L2P']):.4f}" for m in body_methods)
            print(f"[{set_name} t {trans:3d}] {len(ds)} 클립, {time.time() - tic:.0f}초 | L2P {msg} | "
                  f"공식 확인 최대오차 {chk}", flush=True)
    with open(od / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
