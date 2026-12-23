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

K24 (--section k24, 설정 reinforce.yaml k24 = k22 + f2b_variants): E1·E2 모두 발 → 몸 변형을 더 계산한다
      f2b_gt_post    = 출력 y 에 식 23 후처리 (postprocess, mode mean; f2b_pred_post 와 같은 방식)
      f2b_gt_ramp    = J5 ramp 후처리 (참고)
      f2b_gt_ik      = ik_to_feet(f2b_gt, 준 발)
      f2b_gt_post_ik = ik_to_feet(f2b_gt_post, 준 발)   (K24 주 방법)
    출력은 outputs/reinforce/<k24.out>/perclip/. K22 방법도 같이 계산한다 (analyze_k24 가 K23 값과 같은지 확인).

K26 (--section k26, 설정 k26 = k22 + f2b_variants 목록 + bjump_parts): 위 네 변형에 더해
      f2b_gt_ramp_ik = ik_to_feet(f2b_gt_ramp, 준 발)   (K26 주 방법)
    E1 의 모든 방법에 경계별 점프 "<방법>__bjump_s" (시작 경계), "<방법>__bjump_e" (끝 경계) 도 저장한다.
    출력은 outputs/reinforce/<k26.out>/perclip/ (analyze_k26 이 K25 값과 같은지 확인).

K28 (--section k28, 설정 k28 = k26 + base_variants): 같은 후처리 기준선. 바탕 b (k22.bases) 마다
      <b>_ramp     = 바탕 출력을 정규화 → ramp 후처리 (J5) → 되돌림   (f2b_gt_ramp 와 같은 경로)
      <b>_ramp_ik  = ik_to_feet(<b>_ramp, 준 발)                      (K28 주 기준선: f2b_gt_ramp_ik 와 같은 처리 순서)
      <b>_ramp_rik = ik_to_feet(<b>_ramp, 준 발, root_shift)
    E2 (옮긴 발) 에서는 IK 를 한 두 종만 옮긴 발에 맞춘다 (ramp 자체는 발과 무관).
    출력은 outputs/reinforce/<k28.out>/perclip/ (analyze_k28 이 K27 값과 같은지 확인).

실행 (프로젝트 루트, GPU, 학습이 돌고 있지 않을 때, 약 1–2 분):
    python reinforce/eval_k22.py                    # K22
    python reinforce/eval_k22.py --section k24      # K24
    python reinforce/eval_k22.py --section k26      # K26
    python reinforce/eval_k22.py --section k28      # K28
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
from reinforce.condition import AXES, boundary_jump_parts, edit_feet, ik_to_feet, leg_extension  # noqa: E402
from src.evaluation.inference import build_eval_dataset, cut_batch  # noqa: E402
from src.training.context_inputs import postprocess  # noqa: E402
from src.evaluation.metrics import (  # noqa: E402
    boundary_jump_per_clip, foot_skating_per_clip, global_quats, global_rot_pos, jitter_per_clip, skating_ratio_per_clip,
)

SET = "official"
F2B_VARIANTS = ("f2b_gt_post", "f2b_gt_ramp", "f2b_gt_ik", "f2b_gt_post_ik")   # K24 (f2b_variants: true)
ALL_F2B_VARIANTS = F2B_VARIANTS + ("f2b_gt_ramp_ik",)                             # K26 까지 고를 수 있는 변형
BASE_VARIANTS = ("ramp", "ramp_ik", "ramp_rik")      # K28: 바탕 (공식 · 우리 Two-stage) 에 붙는 접미사


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lengths", type=int, nargs="+", default=None, help="기본: k22.e1_lengths ∪ e2_lengths")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--section", default="k22", choices=["k22", "k24", "k26", "k28"],
                    help="reinforce.yaml 의 설정 절 (k22 = K22, k24 = K24: 발 → 몸 후처리 · 마지막 IK 변형 추가, "
                         "k26 = K26: + ramp 후처리 → IK, 경계별 점프, k28 = K28: 기준선에도 같은 ramp → IK)")
    return ap.parse_args()


def ik_methods(bases) -> list[str]:
    """IK 기준선 이름: [<바탕>_ik, <바탕>_rik, …] (bases 순서)."""
    return [f"{b}_{v}" for b in bases for v in ("ik", "rik")]


@torch.no_grad()
def base_outputs(batch: dict, idx: slice, trans: int, models, off: OfficialPreds, body_window: str):
    """바탕 세 방법의 정규화 전 출력.

    출력:  pb (PreparedBatch), spec, fb (FootBatch, 정답 발), x {"off_two_stage", "two_stage", "f2b_gt": (B, L, D)},
           y (B, L, D) f2b_gt 의 정규화된 출력 (후처리 변형용)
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
    return pb, spec, fb, x, y


@torch.no_grad()
def f2b_with_feet(models, pb, spec, fb: FootBatch, feet: Tensor, body_window: str) -> tuple[Tensor, Tensor]:
    """f2b_gt 몸 모델에 다른 발 (B, L, 4, 3) 을 조건으로 준 출력. 접촉 라벨은 fb 그대로.

    출력:  (정규화 전 x_raw (B, L, D), 정규화된 y (B, L, D))
    """
    run = models.ctx
    B, L = feet.shape[:2]
    raw = feet.reshape(B, L, FOOT_DIM)
    fb_e = FootBatch(pb=pb, foot_raw=raw, foot=models.foot.foot_norm.normalize(raw), contact=fb.contact)
    y = run_body_window(models.body_gt, pb.x_gt, foot_condition(fb_e), spec, run.layout, body_window)
    return run.norm.denormalize(y), y


def variant_names(kc: dict) -> list[str]:
    """설정 f2b_variants 를 변형 이름 목록으로: 없음/false → [], true → K24 네 종, 목록 → 그 목록 (ALL_F2B_VARIANTS 안에서)."""
    v = kc.get("f2b_variants", False)
    if v is True:
        return list(F2B_VARIANTS)
    if not v:
        return []
    bad = [n for n in v if n not in ALL_F2B_VARIANTS]
    if bad:
        raise ValueError(f"f2b_variants 에 모르는 변형 {bad} (가능: {list(ALL_F2B_VARIANTS)})")
    return list(v)


def f2b_variants(x: dict, y: Tensor, run, pb, spec, feet: Tensor, names=F2B_VARIANTS) -> dict:
    """K24 · K26: 발 → 몸 출력의 후처리 · 마지막 IK 변형 (같은 준 발 feet (B, L, 4, 3) 에 맞춤).

    입력:  x["f2b_gt"] (B, L, D) 정규화 전, y (B, L, D) 같은 출력의 정규화 값, names = 돌려줄 변형 이름
    출력:  {"f2b_gt_post": 식 23 (mean), "f2b_gt_ramp": J5 ramp, "f2b_gt_ik": IK, "f2b_gt_post_ik": 식 23 → IK,
            "f2b_gt_ramp_ik": ramp → IK (K26)} 중 names 에 있는 것, 각 (B, L, D)
    """
    s = spec.seq_slice
    post = run.norm.denormalize(postprocess(y, pb.x_gt, spec))
    ramp = run.norm.denormalize(postprocess(y, pb.x_gt, spec, mode="ramp"))
    make = {"f2b_gt_post": lambda: post,
            "f2b_gt_ramp": lambda: ramp,
            "f2b_gt_ik": lambda: ik_to_feet(x["f2b_gt"], pb.offsets, run.skel, s, feet),
            "f2b_gt_post_ik": lambda: ik_to_feet(post, pb.offsets, run.skel, s, feet),
            "f2b_gt_ramp_ik": lambda: ik_to_feet(ramp, pb.offsets, run.skel, s, feet)}
    return {n: make[n]() for n in names}


def base_variant_names(kc: dict) -> list[str]:
    """설정 base_variants (K28) 를 접미사 목록으로: 없음 → [], 목록 → 그 목록 (BASE_VARIANTS 안에서)."""
    v = kc.get("base_variants") or []
    bad = [n for n in v if n not in BASE_VARIANTS]
    if bad:
        raise ValueError(f"base_variants 에 모르는 접미사 {bad} (가능: {list(BASE_VARIANTS)})")
    return list(v)


def ramp_raw(x_raw: Tensor, norm, x_gt: Tensor, spec) -> Tensor:
    """K28: 정규화 전 출력 x_raw (B, L, D) 에 ramp 후처리 (J5) 를 f2b_gt_ramp 와 같은 경로로 한다.

    정규화 (norm.normalize) → postprocess(·, x_gt, spec, mode="ramp") → norm.denormalize.
    x_gt (B, L, D) 는 정규화된 정답 (pb.x_gt). 후처리의 외삽 계수 합이 1 이라 정규화 (차원별 아핀) 와
    순서를 바꿔도 값은 같다 (부동소수 반올림만 다름).
    출력:  (B, L, D) 정규화 전
    """
    return norm.denormalize(postprocess(norm.normalize(x_raw), x_gt, spec, mode="ramp"))


def base_variants(ramp: Tensor, offsets: Tensor, skel, s: slice, feet: Tensor, names) -> dict:
    """K28: 이미 ramp 한 바탕 출력 ramp (B, L, D) 의 변형 (준 발 feet (B, L, 4, 3) 에 맞춤).

    출력:  {"ramp": ramp, "ramp_ik": IK, "ramp_rik": 루트 XZ 이동 + IK} 중 names (접미사) 에 있는 것, 각 (B, L, D)
    """
    make = {"ramp": lambda: ramp,
            "ramp_ik": lambda: ik_to_feet(ramp, offsets, skel, s, feet),
            "ramp_rik": lambda: ik_to_feet(ramp, offsets, skel, s, feet, root_shift=True)}
    return {n: make[n]() for n in names}


def extra_metrics(gpos: Tensor, gpos_gt: Tensor, offsets: Tensor, skel, s: slice, ratio: float,
                  parts: bool = False) -> dict:
    """떨림·경계 점프 (J8) 와 다리 펴짐 (K22), 각 (B,) numpy. parts=True 면 경계별 점프 bjump_s · bjump_e 도 (K26)."""
    out = {"jitter": jitter_per_clip(gpos, s).cpu().numpy(),
           "bjump": boundary_jump_per_clip(gpos, gpos_gt, s).cpu().numpy(),
           "leg_ext": leg_extension(gpos, offsets, skel, s, ratio).cpu().numpy()}
    if parts:
        js, je = boundary_jump_parts(gpos, gpos_gt, s)
        out.update(bjump_s=js.cpu().numpy(), bjump_e=je.cpu().numpy())
    return out


def skate_pair(feet: Tensor, s: slice, skate: dict, f4_height: float) -> dict:
    """발 4 관절 (B, L, 4, 3) 의 발가락으로 F4 · 미끄러짐 비율 (K8 주 설정), 각 (B,) numpy."""
    toes = feet[:, :, list(TOE_IN_FEET)]
    return {"foot_skate": foot_skating_per_clip(toes, [0, 1], f4_height, s).cpu().numpy(),
            "skate_ratio": skating_ratio_per_clip(toes, [0, 1], s, **skate["main"]).cpu().numpy()}


@torch.no_grad()
def eval_length(ds, trans: int, models, rcfg, mean, std, skate, f4_height: float, batch_size: int, do_e2: bool,
                section: str = "k22"):
    """길이 하나의 E1 (+ E2) 클립별 배열 dict 와 공식 예측 확인 오차. section = reinforce.yaml 의 설정 절."""
    kc = rcfg[section]
    variants = variant_names(kc)                                          # K24 · K26 ([] = K22)
    bvars = base_variant_names(kc)                                        # K28 ([] = 이전 절)
    parts = bool(kc.get("bjump_parts", False))                            # K26 경계별 점프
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
        pb, spec, fb, x, y = base_outputs(batch, idx, trans, models, off, bw)
        s = spec.seq_slice
        L = pb.x_gt.shape[1]
        grot_gt, gpos_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, skel, run.layout)
        feet_gt = gpos_gt[:, :, fidx]
        contacts = cut_batch(batch, 0, L)["contacts"].to(pb.x_gt.device) > 0.5          # (B, L, 4)
        # ---- E1: 준 발 = 정답 발 ----
        for b in kc["bases"]:
            x[f"{b}_ik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_gt)
            x[f"{b}_rik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_gt, root_shift=True)
        if variants:
            x.update(f2b_variants(x, y, run, pb, spec, feet_gt, variants))
        ramps = {b: ramp_raw(x[b], run.norm, pb.x_gt, spec) for b in kc["bases"]} if bvars else {}
        for b, rb in ramps.items():
            x.update({f"{b}_{v}": xv for v, xv in base_variants(rb, pb.offsets, skel, s, feet_gt, bvars).items()})
        body, feet = {}, {}
        for m, xr in x.items():
            grot, gpos = global_rot_pos(xr, pb.offsets, skel, run.layout)
            body[m], feet[m] = (grot, gpos), gpos[:, :, fidx]
        bpred = BatchPred(gpos_gt, grot_gt, body, feet, feet_gt, contacts, s, pb.x_gt_raw, pb.offsets)
        q_gt = global_quats(grot_gt)
        w_added = False
        for m in x:
            per, npss, _ = clip_metrics(bpred, m, mean, std, q_gt, skate, f4_height)
            per.update(extra_metrics(body[m][1], gpos_gt, pb.offsets, skel, s, ratio, parts))
            for k, v in per.items():
                put(f"{m}__{k}", v)
            put(f"npss_emd__{m}", npss[0])
            if not w_added:
                put("npss_w", npss[1])
                w_added = True
        for k, v in {**skate_pair(feet_gt, s, skate, f4_height),
                     **extra_metrics(gpos_gt, gpos_gt, pb.offsets, skel, s, ratio)}.items():
            if not k.startswith("bjump"):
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
            xe_f, ye = f2b_with_feet(models, pb, spec, fb, feet_e, bw)
            xe = {"f2b_gt": xe_f}
            if variants:
                xe.update(f2b_variants(xe, ye, run, pb, spec, feet_e, variants))
            for b in kc["bases"]:
                xe[f"{b}_ik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_e)
                xe[f"{b}_rik"] = ik_to_feet(x[b], pb.offsets, skel, s, feet_e, root_shift=True)
            e2_bvars = [v for v in bvars if v != "ramp"]                    # ramp 자체는 발과 무관 → E2 에서 뺌
            for b, rb in ramps.items():
                xe.update({f"{b}_{v}": xv for v, xv in base_variants(rb, pb.offsets, skel, s, feet_e, e2_bvars).items()})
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
    methods = ["off_two_stage", "two_stage", "f2b_gt"] + ikm + variants + [f"{b}_{v}" for b in kc["bases"] for v in bvars]
    return {k: np.concatenate(v) for k, v in acc.items()}, dict(off.max_err), methods


def main() -> None:
    args = parse_args()
    rcfg, ecfg = load_configs()
    kc = rcfg[args.section]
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
    info = {"models": models.describe(), "section": args.section, args.section: kc, "skate_ratio": skate, "f4_height_cm": f4_height, "batch_size": bs,
            "official_check": {}, "time": datetime.now().isoformat(timespec="seconds")}
    print("모델:", json.dumps(info["models"], ensure_ascii=False))
    for trans in lengths:
        tic = time.time()
        arrs, chk, methods = eval_length(ds, trans, models, rcfg, mean, std, skate, f4_height, bs,
                                         trans in kc["e2_lengths"], args.section)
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
