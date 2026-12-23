"""
[연구실] K30 영상 비교: GT / 공식 Two-stage + ramp + IK / 발 → 몸 + ramp + IK (docs/assumptions.md K30)
=====================================================================================================

무엇을 하나
    K29 에서 같은 후처리 (ramp + 마지막 IK) 를 준 공식 Two-stage 대비 발 → 몸 의 다리 펴짐이 적고 (trans 30:
    1.34 vs 4.48 %) 떨림이 6–7 % 크다고 나왔다. 이 차이가 눈에 보이는지 영상으로 확인한다 (정량 판정 없음).

사용 순서
    1) python reinforce/eval_k22.py --section k28      (클립별 값 outputs/reinforce/k28/perclip/, 이미 있으면 생략)
    2) python reinforce/render_k30.py --select-only     (고른 클립만 출력, 영상 없음)
    3) python reinforce/render_k30.py                   (GPU 약 1 분 + 그리기 약 3 분)
       → outputs/videos/reinforce_k30/trans<t>/<규칙>_<클립>.mp4, selection.csv

클립 고르는 규칙 (K30, configs/viz/reinforce_k30.yaml rules, 영상 보기 전에 고정)
    길이마다 perclip npz 의 클립별 차이 (primary − baseline) 로
      quantile q : 백분위수 q 에 가장 가까운 클립    max / min : 가장 큰 / 작은 클립
    동점이면 클립 번호가 작은 것 (np.argmin / argmax 의 첫 번째). 같은 클립이 여러 규칙에 걸리면 한 번만 그린다.

계산 (평가와 같은 함수, 클립 하나씩)
    eval_k22.base_outputs → f2b_variants (f2b_gt_ramp_ik) / ramp_raw + base_variants (off_two_stage_ramp_ik)
    준 발 = 정답 발. 클립 하나로 다시 계산한 다리 펴짐 · 떨림 · 경계 점프가 perclip 값과 같은지 출력한다
    (배치 크기 차이로 생기는 부동소수 차이만 있어야 함).

화면 (1280x720, 0.5 배속)
    위: 세 칸 스켈레톤 (같은 카메라). 색 = 구간 (context 파랑 / generated 주황 / target 빨강).
        방법 칸에는 GT 를 회색으로 겹치고, 준 발 4 관절을 초록 점으로 그린다.
        펴진 다리 (엉덩이–발목 ≥ 0.995 × 다리 길이, K22 기준) 는 자홍색 굵은 선으로 덧그린다 (GT 칸 포함).
    아래: 프레임별 떨림 (관절 평균 가속도 크기, cm/frame²) 과 펴진 다리 수 (0–2). 세로선 = 지금 프레임.

shape: L = ctx + trans + 2 (창), J = 22. 좌표는 정렬 좌표 (cm).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from torch import Tensor  # noqa: E402

from foot_only.data import foot_indices  # noqa: E402
from reinforce.analyze_k22 import load  # noqa: E402
from reinforce.common import OfficialPreds, load_configs, load_models, out_dir  # noqa: E402
from reinforce.condition import boundary_jump_parts, leg_extended, leg_extension  # noqa: E402
from reinforce.eval_k22 import (  # noqa: E402
    ALL_F2B_VARIANTS, BASE_VARIANTS, SET, base_outputs, base_variants, f2b_variants, ramp_raw,
)
from src.config import load_named_config, resolve_path  # noqa: E402
from src.evaluation.inference import LEGS, build_eval_dataset, collate  # noqa: E402
from src.evaluation.metrics import global_rot_pos, jitter_per_clip  # noqa: E402
from src.visualization.skeleton_video import _scene_box, _setup_axis, _Skeleton3D, to_plot  # noqa: E402

# 세 칸의 화면 영역 (x0, y0, x1, y1), figure 비율
BANDS = [(0.005, 0.37, 0.33, 0.86), (0.338, 0.37, 0.663, 0.86), (0.671, 0.37, 0.996, 0.86)]
JIT_AX = [0.06, 0.20, 0.90, 0.115]         # 떨림 그래프
LEG_AX = [0.06, 0.065, 0.90, 0.095]        # 펴진 다리 수 그래프 (아래 "frame" 글자가 잘리지 않게 띄움)


# -----------------------------------------------------------------------------
# 1) 클립 고르기 (데이터 없이 테스트 가능)
# -----------------------------------------------------------------------------
def rule_diff(a: dict, rule: dict) -> np.ndarray:
    """규칙의 클립별 차이 (N,) = a["<primary>__<metric>"] − a["<baseline>__<metric>"] (float64)."""
    m = rule["metric"]
    return a[f"{rule['primary']}__{m}"].astype(np.float64) - a[f"{rule['baseline']}__{m}"].astype(np.float64)


def select_clips(a: dict, rules: list[dict]) -> list[dict]:
    """K30 규칙으로 클립을 고른다.

    입력:  a = perclip npz 의 dict ("<방법>__<지표>" (N,)), rules = 설정의 rules 목록
    출력:  [{"idx": 클립 번호, "rules": [규칙 이름 …], "diff": {규칙 이름: 그 클립의 차이}}]
           처음 걸린 규칙의 순서. 같은 클립이 여러 규칙에 걸리면 한 항목에 이름을 모은다.
    """
    out: dict[int, dict] = {}
    for r in rules:
        d = rule_diff(a, r)
        kind = r["kind"]
        if kind == "quantile":
            i = int(np.argmin(np.abs(d - np.percentile(d, float(r["q"])))))      # 동점이면 첫 번째 (작은 번호)
        elif kind == "max":
            i = int(np.argmax(d))
        elif kind == "min":
            i = int(np.argmin(d))
        else:
            raise ValueError(f"규칙 kind 는 quantile / max / min 중 하나: {kind!r}")
        item = out.setdefault(i, {"idx": i, "rules": [], "diff": {}})
        item["rules"].append(r["name"])
        item["diff"][r["name"]] = float(d[i])
    return list(out.values())


# -----------------------------------------------------------------------------
# 2) 계산
# -----------------------------------------------------------------------------
def frame_jitter(gpos: Tensor) -> np.ndarray:
    """프레임별 떨림 (L,) : t = 1 .. L−2 에서 관절 평균 |g_{t+1} − 2g_t + g_{t−1}| (cm/frame²), 양 끝은 NaN.

    입력:  gpos (L, J, 3). transition 프레임의 평균 = metrics.jitter_per_clip (J8).
    """
    acc = (gpos[2:] - 2 * gpos[1:-1] + gpos[:-2]).norm(dim=-1).mean(dim=-1)               # (L−2,)
    out = np.full(gpos.shape[0], np.nan)
    out[1:-1] = acc.cpu().numpy()
    return out


@torch.no_grad()
def clip_methods(ds, i: int, trans: int, models, off: OfficialPreds, kc: dict, methods: list[str]):
    """클립 하나의 방법별 정규화 전 출력.

    출력:  pb, spec, {"gt" 또는 방법 이름: x_raw (1, L, D)}
    방법 이름: base_outputs 의 바탕 (off_two_stage, two_stage, f2b_gt), f2b 변형 (ALL_F2B_VARIANTS),
               "<바탕>_<접미사>" (접미사 ∈ BASE_VARIANTS, K28)
    """
    run = models.ctx
    skel = run.skel
    batch = collate(ds, [i])
    pb, spec, fb, x, y = base_outputs(batch, slice(i, i + 1), trans, models, off, kc["body_window"])
    s = spec.seq_slice
    feet_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, skel, run.layout)[1][:, :, foot_indices(skel)]
    out = {"gt": pb.x_gt_raw}
    for m in methods:
        if m == "gt":
            continue
        if m in x:
            out[m] = x[m]
        elif m in ALL_F2B_VARIANTS:
            out[m] = f2b_variants(x, y, run, pb, spec, feet_gt, [m])[m]
        else:
            b, v = next(((b, m[len(b) + 1:]) for b in kc["bases"] if m.startswith(b + "_")), (None, None))
            if v not in BASE_VARIANTS:
                raise ValueError(f"모르는 방법 {m!r}")
            out[m] = base_variants(ramp_raw(x[b], run.norm, pb.x_gt, spec), pb.offsets, skel, s, feet_gt, [v])[v]
    return pb, spec, out


# -----------------------------------------------------------------------------
# 3) 그리기
# -----------------------------------------------------------------------------
def render_clip(path: Path, panels: list[dict], series: dict, ctx: int, trans: int, parents, skel, vcfg: dict,
                title: str) -> None:
    """칸 목록 + 그래프 값 → mp4.

    panels: [{"method", "label", "gpos": (L, J, 3), "legs": (L, 2) bool, "given": (L, 4, 3) 또는 None}]
            ("gt" 칸의 gpos 를 다른 칸에 회색으로 겹친다)
    series: {"jitter": {방법: (L,)}, "legs": {방법: (L,)}}  (방법 = panels 의 method)
    """
    tgt = ctx + trans
    seg_col = vcfg["segment_colors"]
    frames = list(range(tgt + 1)) + [tgt] * (int(vcfg["target_hold_frames"]) - 1)
    G = to_plot(next(p for p in panels if p["method"] == "gt")["gpos"][: tgt + 1])
    pts = [to_plot(p["gpos"][: tgt + 1]) for p in panels]
    lo, hi, floor_h = _scene_box(pts)
    leg_joints = [[skel.names.index(n) for n in names[:3]] for names in LEGS]          # 엉덩이, 무릎, 발목

    fig = plt.figure(figsize=vcfg["figsize"], dpi=vcfg["dpi"])
    sup = fig.suptitle("", fontsize=11, y=0.985)
    fig.text(0.5, 0.935, "0.5x speed  |  gray = GT,  green dots = given feet (GT),  magenta = extended leg "
             "(hip-ankle >= 99.5 % of leg length)", ha="center", fontsize=9, color="0.3")
    items = []
    for p, P, band in zip(panels, pts, BANDS):
        ax = _setup_axis(fig, lo, hi, floor_h, band)
        ghost = None if p["method"] == "gt" else _Skeleton3D(ax, parents, lw=1.0, alpha=0.7, zorder=2)
        sk = _Skeleton3D(ax, parents, lw=2.2, alpha=1.0, zorder=3)
        hl = [ax.plot([], [], [], color=vcfg["leg_ext_color"], lw=4.5, solid_capstyle="round", zorder=5)[0]
              for _ in leg_joints]
        given = None
        if p["given"] is not None:
            (given,) = ax.plot([], [], [], "o", ms=4, color=vcfg["given_feet_color"], zorder=4)
        fig.text((band[0] + band[2]) / 2, band[3] + 0.012, p["label"], ha="center", fontsize=9, linespacing=1.4)
        gp = to_plot(p["given"][: tgt + 1]) if p["given"] is not None else None
        items.append((P, ghost, sk, hl, given, gp, p["legs"]))

    xs = np.arange(tgt + 1)
    cursors = []
    for key, rect, ylab in (("jitter", JIT_AX, "jitter (cm/frame²)"), ("legs", LEG_AX, "extended legs")):
        ax2 = fig.add_axes(rect)
        ax2.axvspan(ctx - 0.5, tgt - 0.5, color=seg_col["generated"], alpha=0.08, lw=0)
        for m, v in series[key].items():
            kw = {"where": "mid"} if key == "legs" else {}
            plot = ax2.step if key == "legs" else ax2.plot
            plot(xs, v[: tgt + 1], color=vcfg["series_colors"][m], lw=1.4, label=m, **kw)
        ax2.set_xlim(0, tgt)
        ax2.set_ylabel(ylab, fontsize=8)
        ax2.tick_params(labelsize=7)
        if key == "legs":
            ax2.set_ylim(-0.2, 2.3)
            ax2.set_yticks([0, 1, 2])
            ax2.set_xlabel("frame", fontsize=8)
        else:
            ax2.legend(fontsize=7, loc="upper left", ncol=3, frameon=False)
            ax2.set_xticklabels([])
        cursors.append(ax2.axvline(0, color="k", lw=0.8))

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = FFMpegWriter(fps=int(vcfg["fps"]))
    with writer.saving(fig, str(path), dpi=vcfg["dpi"]):
        for t in frames:
            seg = "context" if t < ctx else ("generated" if t < tgt else "target")
            sup.set_text(f"{title}   frame {t}/{tgt}   {seg.upper()}")
            sup.set_color(seg_col[seg])
            for P, ghost, sk, hl, given, gp, legs in items:
                if ghost is not None:
                    ghost.update(G[t], vcfg["ghost_color"])
                sk.update(P[t], seg_col[seg])
                for k, (ln, js) in enumerate(zip(hl, leg_joints)):
                    q = P[t, js]
                    ln.set_data(q[:, 0], q[:, 1])
                    ln.set_3d_properties(q[:, 2])
                    ln.set_visible(bool(legs[t, k]))
                if given is not None:
                    given.set_data(gp[t, :, 0], gp[t, :, 1])
                    given.set_3d_properties(gp[t, :, 2])
            for c in cursors:
                c.set_xdata([t, t])
            writer.grab_frame()
    plt.close(fig)


# -----------------------------------------------------------------------------
# 4) 실행
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select-only", action="store_true", help="고른 클립만 출력하고 영상은 만들지 않는다")
    ap.add_argument("--lengths", type=int, nargs="+", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    vcfg = load_named_config("viz", "reinforce_k30")
    rcfg, ecfg = load_configs()
    kc = rcfg[vcfg["section"]]
    lengths = args.lengths or vcfg["lengths"]
    rc = dict(rcfg, out_dir=f"{rcfg['out_dir']}/{kc['out']}")
    pc = load(out_dir(rc) / "perclip", lengths)
    picks = {t: select_clips(pc[t], vcfg["rules"]) for t in lengths}
    name = lambda a, i: f"{a['clip_file'][i]}_{int(a['clip_start'][i])}"          # noqa: E731
    for t in lengths:
        for it in picks[t]:
            print(f"[t {t}] {'+'.join(it['rules']):24s} {name(pc[t], it['idx'])} "
                  + ", ".join(f"{k} {v:+.4f}" for k, v in it["diff"].items()))
    if args.select_only:
        return

    models = load_models(rcfg, args.device)
    run = models.ctx
    skel = run.skel
    ratio = float(kc["leg_ext_ratio"])
    ds, _ = build_eval_dataset(run, ecfg, SET)
    methods = [p["method"] for p in vcfg["panels"]]
    od = resolve_path(vcfg["out_dir"])
    rows = []
    for t in lengths:
        off = OfficialPreds(rcfg, SET, t)
        a = pc[t]
        for it in picks[t]:
            i = it["idx"]
            clip = name(a, i)
            pb, spec, xs = clip_methods(ds, i, t, models, off, kc, methods)
            s = spec.seq_slice
            gpos_gt = global_rot_pos(pb.x_gt_raw, pb.offsets, skel, run.layout)[1]
            panels, series = [], {"jitter": {}, "legs": {}}
            row = {"trans": t, "clip_idx": i, "clip": clip, "category": str(a["clip_category"][i]),
                   "rules": "+".join(it["rules"]), **{f"diff_{k}": v for k, v in it["diff"].items()}}
            for p in vcfg["panels"]:
                m = p["method"]
                gpos = global_rot_pos(xs[m], pb.offsets, skel, run.layout)[1]                     # (1, L, J, 3)
                legs = leg_extended(gpos, pb.offsets, skel, ratio)[0]                              # (L, 2)
                le = float(leg_extension(gpos, pb.offsets, skel, s, ratio)[0])
                jit = float(jitter_per_clip(gpos, s)[0])
                stats = f"leg ext {le * 100:.1f} %   jitter {jit:.2f}"
                row.update({f"{m}__leg_ext": le * 100, f"{m}__jitter": jit})
                if m != "gt":
                    err = float((gpos[:, s] - gpos_gt[:, s]).norm(dim=-1).mean())
                    bj = boundary_jump_parts(gpos, gpos_gt, s)
                    bjump = float((bj[0] + bj[1])[0] / 2)
                    stats = f"pos err {err:.1f} cm   {stats}   bjump {bjump:.2f}"
                    row.update({f"{m}__pos_err": err, f"{m}__bjump": bjump,
                                f"{m}__L2P_perclip": float(a[f"{m}__L2P"][i])})
                    for k, v in (("leg_ext", le), ("jitter", jit), ("bjump", bjump)):     # perclip 과 같은지
                        row[f"{m}__{k}_check"] = abs(v - float(a[f"{m}__{k}"][i]))
                panels.append({"method": m, "label": f"{p['label']}\n{stats}", "gpos": gpos[0].cpu().numpy(),
                               "legs": legs.cpu().numpy(),
                               "given": None if m == "gt" else gpos_gt[0][:, foot_indices(skel)].cpu().numpy()})
                series["jitter"][m] = frame_jitter(gpos[0])
                if m != "gt":
                    series["legs"][m] = legs.sum(dim=-1).cpu().numpy().astype(float)
            path = od / f"trans{t:03d}" / f"{row['rules']}_{clip}.mp4"
            render_clip(path, panels, series, run.ctx, t, skel.parents, skel, vcfg,
                        f"{clip}  trans {t}  [{row['rules']}]")
            row["video"] = str(path.relative_to(ROOT))
            rows.append(row)
            chk = max(v for k, v in row.items() if k.endswith("_check"))
            print(f"{path.relative_to(ROOT)}  (perclip 과의 최대 차이 {chk:.1e})", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(od / "selection.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
