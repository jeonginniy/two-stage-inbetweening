"""
[연구실] 발 → 몸 보강 A6: 짧은 구간 이상 진단 (학습 없음, docs/assumptions.md K9)
==============================================================================

질문: 정답 발을 줘도 발 → 몸 (feet_to_body/best) 의 trans 5 L2P (후처리 0.140, 후처리 없음 0.360) 가
      Context (0.129 / 0.166) 보다 나쁜 이유는?
가설 (K9, 결과 전): 학습은 window 42 전체를 쓰는데 (target 뒤 31 − t 프레임의 정답 발이 attend_all 로 보임),
      평가는 ctx + t + 2 로 잘라서 target 뒤 1 프레임만 보인다. 불일치는 t = 5 에서 가장 크고 t = 30 에서 0.

이 스크립트가 하는 일 (official 2232 클립, t = 5 / 15 / 30, 모델은 읽기만)
--------------------------------------------------------------------------
변형 (창 W, target 뒤 발 조건):
    eval        W = ctx + t + 2 (지금까지의 평가), target+1 의 발 = 정답
    eval_hold   W = ctx + t + 2, target+1 의 발 = target 프레임 발 (target 뒤 정보 없음)
    train42     W = 42 (학습과 같음), target 뒤 발 = 정답 (미래 정보 → 진단용, 공정한 결과 아님)
    train42_hold W = 42, target 뒤 발 = target 프레임 발 그대로 (미래 정보 없음, 공정)
각각 후처리 (식 23) 없음 / 있음. 후처리는 어느 변형이든 target, target+1 의 정답 전신을 쓴다 (기존 평가와 같음).
모델:
    gt    : feet_to_body/best (164000) + 정답 발         (그리고 last.pth (500000) 로 eval / train42_hold)
    pred  : feet_to_body_pred/best (152000) + foot_only 예측 발 (발 예측은 key 마스크라 창 길이와 무관)
기준: ctx_base (Context, 후처리 ±), 같은 클립.
추가 출력:
    transition 안 프레임별 전역 위치 오차 (cm, t = 5, 15) 와 경계 점프 (J8)
    학습 로그의 val5 / val30 위치 오차 곡선 (feet_to_body vs ctx_base, 같은 val 분할·같은 식)

출력: outputs/reinforce/diag_short/{variants.csv, profile.csv, val_curves.csv, diag.md}
실행: python reinforce/diag_short.py
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from eval_lengths import load_bench_stats  # noqa: E402
from feet_to_body.data import foot_condition  # noqa: E402
from feet_to_body.evaluate import load_body_run, predicted_cond  # noqa: E402
from feet_to_body.train_utils import run_body_model  # noqa: E402
from foot_only.data import FOOT_DIM, N_FOOT, FootBatch, foot_indices  # noqa: E402
from reinforce.common import hold_after_target, load_configs, load_models, out_dir  # noqa: E402
from src.evaluation.inference import build_eval_dataset, cut_batch  # noqa: E402
from src.evaluation.metrics import boundary_jump_per_clip, global_rot_pos, l2p_per_clip  # noqa: E402
from src.training.context import prepare_batch, run_model  # noqa: E402
from src.training.context_inputs import TransitionSpec, postprocess  # noqa: E402

VARIANTS = ("eval", "eval_hold", "train42", "train42_hold")


@torch.no_grad()
def run_variants(ds, t, models, body_runs, mean, std, train_window, bs):
    """한 길이 t 의 모든 변형. 출력: ({(모델, 변형, post): {"L2P","jump"} 클립별 배열}, {(이름): (n,) 프레임별 오차 합}, N)."""
    run = models.ctx
    ctx, wf = run.ctx, run.data_cfg["forward_world_axis"]
    tgt = ctx + t
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=run.env["num_workers"])
    vals: dict = defaultdict(lambda: defaultdict(list))
    prof: dict = defaultdict(lambda: torch.zeros(t, dtype=torch.float64))
    n_clips = 0
    for batch in loader:
        spec = TransitionSpec(ctx, tgt)
        s = spec.seq_slice
        for W in sorted({ctx + t + 2, max(train_window, ctx + t + 2)}):
            pb = prepare_batch(cut_batch(batch, 0, W), run.skel, run.norm, ctx, wf, run.device)
            B = pb.x_gt.shape[0]
            _, gpos_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, run.skel, run.layout)

            def record(name, y_norm):
                for post in (False, True):
                    y = postprocess(y_norm, pb.x_gt, spec) if post else y_norm
                    _, gpos = global_rot_pos(run.norm.denormalize(y), pb.offsets, run.skel, run.layout)
                    key = (*name, "post" if post else "nopost")
                    vals[key]["L2P"].append(l2p_per_clip(gpos, gpos_gt, mean.to(gpos), std.to(gpos), s).cpu().numpy())
                    vals[key]["jump"].append(boundary_jump_per_clip(gpos, gpos_gt, s).cpu().numpy())
                    prof[key] += (gpos[:, s] - gpos_gt[:, s]).norm(dim=-1).mean(dim=-1).sum(0).double().cpu()

            if W == ctx + t + 2:                                              # Context 기준 (창 길이와 무관)
                record(("ctx", "eval"), run_model(run.model, pb.x_gt, spec, run.layout))
            labels = cut_batch(batch, 0, W)["contacts"].to(device=pb.x_gt.device, dtype=pb.x_gt.dtype)
            foot_raw = pb.gpos_gt[:, :, foot_indices(run.skel)].reshape(B, W, FOOT_DIM)
            fb = FootBatch(pb=pb, foot_raw=foot_raw, foot=models.foot.foot_norm.normalize(foot_raw), contact=labels)
            conds = {"gt": foot_condition(fb), "gt_last": foot_condition(fb),
                     "pred": predicted_cond(models.foot, fb, spec, run.layout)[0]}
            for mname, body in body_runs.items():
                cond = conds[mname]
                tags = ("eval", "eval_hold") if W == ctx + t + 2 else ("train42", "train42_hold")
                if W == ctx + t + 2 and W == max(train_window, ctx + t + 2):        # t = 30: 두 창이 같음
                    tags = VARIANTS
                for tag in tags:
                    if mname == "gt_last" and tag not in ("eval", "train42_hold"):
                        continue
                    c = hold_after_target(cond, tgt) if tag.endswith("hold") else cond
                    y = run_body_model(body.model, pb.x_gt, c, spec, run.layout, body.attend_all)
                    record((mname, tag), y)
        n_clips += batch["root_pos"].shape[0]
    out = {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in vals.items()}
    return out, {k: (v / n_clips).numpy() for k, v in prof.items()}, n_clips


def val_curves() -> list[dict]:
    """학습 로그 (log.csv) 의 val{5,30}_gpos_l2 (후처리 있음) / _nopost: feet_to_body vs ctx_base (같은 val 분할·식)."""
    rows = []
    for run_name in ("feet_to_body", "ctx_base"):
        p = ROOT / "experiments" / run_name / "log.csv"
        data = defaultdict(dict)
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["kind"] == "val":
                    data[int(r["iteration"])][r["name"]] = float(r["value"])
        for it in (10000, 20000, 50000, 100000, 164000, 200000, 338000, 500000):
            if it in data:
                d = data[it]
                rows.append({"run": run_name, "iteration": it,
                             **{k: d.get(k, float("nan")) for k in ("val5_gpos_l2", "val5_gpos_l2_nopost", "val15_gpos_l2",
                                                                     "val30_gpos_l2", "val30_gpos_l2_nopost",
                                                                     "val5_loss", "val30_loss")}})
    return rows


def main() -> None:
    rcfg, ecfg = load_configs()
    dc = rcfg["diag_short"]
    models = load_models(rcfg)
    run = models.ctx
    mean, std = load_bench_stats(run, ecfg)
    body_runs = {"gt": models.body_gt, "pred": models.body_pred,
                 "gt_last": load_body_run(dc["last_ckpt"], run.layout, run.device)}
    ds, _ = build_eval_dataset(run, ecfg, "official")
    od = out_dir(rcfg) / "diag_short"
    od.mkdir(parents=True, exist_ok=True)
    rows, prow = [], []
    for t in dc["lengths"]:
        vals, prof, n = run_variants(ds, t, models, body_runs, mean, std, int(dc["train_window"]),
                                     int(rcfg["batch_size"]))
        for (mname, tag, post), d in sorted(vals.items()):
            rows.append({"trans": t, "model": mname, "variant": tag, "post": post, "n_clips": n,
                         "L2P": float(d["L2P"].mean()), "boundary_jump": float(d["jump"].mean())})
        for (mname, tag, post), v in sorted(prof.items()):
            prow.append({"trans": t, "model": mname, "variant": tag, "post": post,
                         **{f"k{k}": float(x) for k, x in enumerate(v)}})
        print(f"t {t}: " + ", ".join(f"{r['model']}/{r['variant']}/{r['post']} {r['L2P']:.4f}"
                                      for r in rows if r["trans"] == t), flush=True)
    for name, rr in (("variants", rows), ("profile", prow), ("val_curves", val_curves())):
        keys = list(dict.fromkeys(k for r in rr for k in r))
        with open(od / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rr)
    md = ["| trans | model | variant | post | L2P | boundary jump (cm/frame) |", "|---|---|---|---|---|---|"]
    md += [f"| {r['trans']} | {r['model']} | {r['variant']} | {r['post']} | {r['L2P']:.4f} | {r['boundary_jump']:.2f} |"
           for r in rows]
    (od / "diag.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
