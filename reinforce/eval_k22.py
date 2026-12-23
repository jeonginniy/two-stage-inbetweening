"""
[연구실] K22: 발 조건 IK 기준선 (E1) + 바꾼 발 시험 (E2) 의 클립별 지표 (docs/assumptions.md K22)
================================================================================================

이 스크립트가 하는 일 (official 셋 2232 클립, 길이 = reinforce.yaml k22.e1_lengths ∪ e2_lengths)
    배치마다
      바탕 출력: off_two_stage (공식 npz, K3 확인), two_stage (ctx_base → det_cont), f2b_gt (정답 발 → 몸, K14 창 규칙)
      E1 (준 발 = 정답 발):
          <바탕>_ik  = ik_to_feet(바탕, 정답 발)              두 다리 IK + 발 방향
          <바탕>_rik = ik_to_feet(바탕, 정답 발, root_shift)  루트 XZ 이동 + IK
          → clip_metrics (L2P, L2Q, NPSS, 발 L2 = 추적 오차, F4, 미끄러짐 비율 …) + 떨림 · 경계 점프 (J8) + 다리 펴짐
      E2 (trans ∈ e2_lengths, 편집 = k22.edits):
          바꾼 발 = edit_feet(정답 발, 접촉 라벨, 축, d)
          f2b_gt   : 같은 몸 모델에 바꾼 발 조건 (위치만 바꿈, 접촉 그대로)
          IK 4 종  : 같은 바탕을 바꾼 발로 IK
          → 추적 오차 (전체 / 접촉 프레임), 편집 전 출력과 바꾼 발의 거리 (따름 비율 r 의 분모), F4, 미끄러짐 비율,
            떨림, 다리 펴짐, 몸 따라옴 (분자·분모), 바꾼 발 자체의 F4·비율

출력 (outputs/reinforce/<k22.out>/perclip/, git 제외)
    official_t<trans>.npz : clip_file, clip_start, clip_category,
                            E1 "<방법>__<지표>" (N,), "npss_emd__<방법>" (N, 88), "npss_w", "gt__<지표>",
                            E2 "e2_<편집>__<방법>__<지표>" (N,), "e2_<편집>__given__<지표>"
    run_info.json
분석·표·판정은 reinforce/analyze_k22.py.

실행 (프로젝트 루트, GPU, 학습이 돌고 있지 않을 때, 약 5 분):
    python reinforce/eval_k22.py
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
from torch import Tensor  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval_lengths import load_bench_stats  # noqa: E402  (L2P 통계: 기존 평가와 같은 캐시)
from feet_to_body.data import foot_condition  # noqa: E402
from feet_to_body.evaluate import predict_bodies  # noqa: E402
from foot_only.data import FOOT_DIM, FootBatch, foot_indices  # noqa: E402
from foot_only.evaluate import motion_name  # noqa: E402
from reinforce.common import (  # noqa: E402
    TOE_IN_FEET, BatchPred, OfficialPreds, clip_metrics, foot_batch, load_configs, load_models, out_dir,
    run_body_window, skate_cfg_frames,
)
from reinforce.condition import AXES, edit_feet, ik_to_feet, leg_extension  # noqa: E402
from src.evaluation.inference import build_eval_dataset, cut_batch  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    boundary_jump_per_clip, foot_skating_per_clip, global_quats, global_rot_pos, jitter_per_clip, skating_ratio_per_clip,
)

SET = "official"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="기본: k22.e1_lengths ∪ e2_lengths")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def ik_methods(bases) -> list[str]:
    """IK 기준선 이름: [<바탕>_ik, <바탕>_rik, …] (bases 순서)."""
    return [f"{b}_{v}" for b in bases for v in ("ik", "rik")]


@torch.no_grad()
def base_outputs(batch: dict, idx: slice, trans: int, models, off: OfficialPreds, body_window: str):
    """바탕 세 방법의 정규화 전 출력.

    출력:  pb (PreparedBatch), spec, fb (FootBatch, 정답 발), x {"off_two_stage", "two_stage", "f2b_gt": (B, L, D)}
    계산은 reinforce.common.predict_batch 의 train_hold 경로와 같다 (K21 값과 같아야 함, analyze_k22 가 확인).
    """
    run = models.ctx
    bp = predict_bodies(batch, trans, run, ["two_stage"], det=models.det)
    pb, spec = bp.pb, bp.spec
    L = pb.x_gt.shape[1]
    fb = foot_batch(pb, batch, L, models)
    y = run_body_window(models.body_gt, pb.x_gt, foot_condition(fb), spec, run.layout, body_window)
    x = {"two_stage": bp.preds["two_stage"], "f2b_gt": run.norm.denormalize(y),
         "off_two_stage": off.x_raw("off_two_stage", idx, pb.x_gt_raw, run.ctx, run.layout.dim)}
    return pb, spec, fb, x


@torch.no_grad()
def f2b_with_feet(models, pb, spec, fb: FootBatch, feet: Tensor, body_window: str) -> Tensor:
    """f2b_gt 몸 모델에 다른 발 (B, L, 4, 3) 을 조건으로 준 출력 (B, L, D) 정규화 전. 접촉 라벨은 fb 그대로."""
    run = models.ctx
    B, L = feet.shape[:2]
    raw = feet.reshape(B, L, FOOT_DIM)
    fb_e = FootBatch(pb=pb, foot_raw=raw, foot=models.foot.foot_norm.normalize(raw), contact=fb.contact)
    y = run_body_window(models.body_gt, pb.x_gt, foot_condition(fb_e), spec, run.layout, body_window)
    return run.norm.denormalize(y)


def extra_metrics(gpos: Tensor, gpos_gt: Tensor, offsets: Tensor, skel, s: slice, ratio: float) -> dict:
    """떨림·경계 점프 (J8) 와 다리 펴짐 (K22), 각 (B,) numpy."""
    return {"jitter": jitter_per_clip(gpos, s).cpu().numpy(),
            "bjump": boundary_jump_per_clip(gpos, gpos_gt, s).cpu().numpy(),
            "leg_ext": leg_extension(gpos, offsets, skel, s, ratio).cpu().numpy()}


def skate_pair(feet: Tensor, s: slice, skate: dict, f4_height: float) -> dict:
    """발 4 관절 (B, L, 4, 3) 의 발가락으로 F4 · 미끄러짐 비율 (K8 주 설정), 각 (B,) numpy."""
    toes = feet[:, :, list(TOE_IN_FEET)]
    return {"foot_skate": foot_skating_per_clip(toes, [0, 1], f4_height, s).cpu().numpy(),
            "skate_ratio": skating_ratio_per_clip(toes, [0, 1], s, **skate["main"]).cpu().numpy()}


@torch.no_grad()
def eval_length(ds, trans: int, models, rcfg, mean, std, skate, f4_height: float, batch_size: int, do_e2: bool):
    """길이 하나의 E1 (+ E2) 클립별 배열 dict 와 공식 예측 확인 오차."""
    kc = rcfg["k22"]
    run = models.ctx
    skel = run.skel
    fidx = foot_indices(skel)
    ratio = float(kc["leg_ext_ratio"])
    bw = kc["body_window"]
    ikm = ik_methods(kc["bases"])
    off = OfficialPreds(rcfg, SET, trans)
    if len(off) != len(ds):
        raise ValueError(f"공식 예측 {len(off)} 클립 ≠ 평가셋 {len(ds)} 클립")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=run.env["num_workers"])
    acc: dict[str, list] = {}
    put = lambda k, v: acc.setdefault(k, []).append(v)          # noqa: E731
    start = 0
    for batch in loader:
        B = batch["root_pos"].shape[0]
        idx = slice(start, start + B)
        start += B
        pb, spec, fb, x = base_outputs(batch, idx, trans, models, off, bw)
        s = spec.seq_slice
        L = pb.x_gt.shape[1]
        grot_gt, gpos_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, skel, run.layout)
        feet_gt = gpos_gt[:, :, fidx]
        contacts = cut_batch(batch, 0, L)["contacts"].to(pb.x_gt.device) > 0.5          # (B, L, 4)
        # ---- E1: 준 발 = 정답 발 ----
        for b in kc["bases"]:
            x[f"{b}_ik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_gt)
            x[f"{b}_rik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_gt, root_shift=True)
        body, feet = {}, {}
        for m, xr in x.items():
            grot, gpos = global_rot_pos(xr, pb.offsets, skel, run.layout)
            body[m], feet[m] = (grot, gpos), gpos[:, :, fidx]
        bpred = BatchPred(gpos_gt, grot_gt, body, feet, feet_gt, contacts, s, pb.x_gt_raw, pb.offsets)
        q_gt = global_quats(grot_gt)
        w_added = False
        for m in x:
            per, npss, _ = clip_metrics(bpred, m, mean, std, q_gt, skate, f4_height)
            per.update(extra_metrics(body[m][1], gpos_gt, pb.offsets, skel, s, ratio))
            for k, v in per.items():
                put(f"{m}__{k}", v)
            put(f"npss_emd__{m}", npss[0])
            if not w_added:
                put("npss_w", npss[1])
                w_added = True
        for k, v in {**skate_pair(feet_gt, s, skate, f4_height),
                     **extra_metrics(gpos_gt, gpos_gt, pb.offsets, skel, s, ratio)}.items():
            if k != "bjump":
                put(f"gt__{k}", v)
        if not do_e2:
            continue
        # ---- E2: 바꾼 발 ----
        c_tr = contacts[:, s]                                                            # (B, n, 4)
        for name, (axis, cm) in kc["edits"].items():
            ax = AXES[axis]
            feet_e, off_e = edit_feet(feet_gt, contacts, s, axis, float(cm))
            for k, v in skate_pair(feet_e, s, skate, f4_height).items():
                put(f"e2_{name}__given__{k}", v)
            xe = {"f2b_gt": f2b_with_feet(models, pb, spec, fb, feet_e, bw)}
            for b in kc["bases"]:
                xe[f"{b}_ik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_e)
                xe[f"{b}_rik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_e, root_shift=True)
            for m, xr in xe.items():
                gpos = global_rot_pos(xr, pb.offsets, skel, run.layout)[1]
                fo = gpos[:, :, fidx]
                err = (fo[:, s] - feet_e[:, s]).norm(dim=-1)                              # (B, n, 4)
                rec = {"track": err.mean(dim=(1, 2)),
                       "track_c_sum": (err * c_tr).sum(dim=(1, 2)), "track_c_n": c_tr.sum(dim=(1, 2)).to(err.dtype),
                       "ignore": (feet[m][:, s] - feet_e[:, s]).norm(dim=-1).mean(dim=(1, 2)),
                       "follow_num": (gpos[:, s, 0, ax] - body[m][1][:, s, 0, ax]).sum(dim=1),
                       "follow_den": off_e[:, s].mean(dim=2)[..., ax].sum(dim=1)}
                for k, v in rec.items():
                    put(f"e2_{name}__{m}__{k}", v.cpu().numpy())
                for k, v in skate_pair(fo, s, skate, f4_height).items():
                    put(f"e2_{name}__{m}__{k}", v)
                put(f"e2_{name}__{m}__jitter", jitter_per_clip(gpos, s).cpu().numpy())
                put(f"e2_{name}__{m}__leg_ext", leg_extension(gpos, pb.offsets, skel, s, ratio).cpu().numpy())
    return {k: np.concatenate(v) for k, v in acc.items()}, dict(off.max_err), ["off_two_stage", "two_stage", "f2b_gt"] + ikm


def main() -> None:
    args = parse_args()
    rcfg, ecfg = load_configs()
    kc = rcfg["k22"]
    rcfg["out_dir"] = f"{rcfg['out_dir']}/{kc['out']}"
    models = load_models(rcfg, args.device)
    run = models.ctx
    mean, std = load_bench_stats(run, ecfg)
    skate = skate_cfg_frames(rcfg, float(run.data_cfg["fps"]))
    f4_height = float(ecfg["foot_skating"]["height_threshold_cm"])
    bs = int(args.batch_size or rcfg["batch_size"])
    od = out_dir(rcfg) / "perclip"
    od.mkdir(parents=True, exist_ok=True)
    ds, sp = build_eval_dataset(run, ecfg, SET)
    files, starts = [], []
    for i in range(len(ds)):
        fi, st = ds.locate(i)
        files.append(ds.files[fi].stem)
        starts.append(int(sp["start_frame"] + st))
    lengths = args.lengths or sorted(set(kc["e1_lengths"]) | set(kc["e2_lengths"]))
    info = {"models": models.describe(), "k22": kc, "skate_ratio": skate, "f4_height_cm": f4_height, "batch_size": bs,
            "official_check": {}, "time": datetime.now().isoformat(timespec="seconds")}
    print("모델:", json.dumps(info["models"], ensure_ascii=False))
    for trans in lengths:
        tic = time.time()
        arrs, chk, methods = eval_length(ds, trans, models, rcfg, mean, std, skate, f4_height, bs,
                                         trans in kc["e2_lengths"])
        arrs["clip_file"] = np.array(files)
        arrs["clip_start"] = np.array(starts, dtype=np.int64)
        arrs["clip_category"] = np.array([motion_name(f) for f in files])
        np.savez(od / f"{SET}_t{trans}.npz", **arrs)
        info["official_check"][f"{SET}_t{trans}"] = chk
        msg = ", ".join(f"{m} {np.mean(arrs[f'{m}__L2P']):.4f}/{np.mean(arrs[f'{m}__foot_l2']):.2f}" for m in methods)
        print(f"[t {trans:3d}] {len(ds)} 클립, {time.time() - tic:.0f}초 | L2P/발 L2: {msg}", flush=True)
    with open(od / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
