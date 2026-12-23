"""
[연구실] K24 분석: 발 → 몸 + 후처리 · 마지막 IK 의 표, bootstrap, 판정 V5–V8 (docs/assumptions.md K24)
=====================================================================================================

입력: python reinforce/eval_k22.py --section k24 의 outputs/reinforce/<k24.out>/perclip/official_t<trans>.npz
      확인용: outputs/reinforce/<k22.out>/perclip/ (K23 의 클립별 값; K22 방법이 같아야 함)
출력 (outputs/reinforce/<k24.out>/tables/, git 제외):
    check.csv        K22 방법의 모든 클립별 배열이 K23 결과와 같은지 (최대 차이)
    e1_summary.csv   길이 × 방법 (발 → 몸 변형, 공식 Two-stage + IK 두 종, GT): k24.metrics_e1
    e1_bootstrap.csv 쌍별 차이와 클립·파일 95 % CI
    e1_verdict.csv   V5 (후처리), V6 (마지막 IK 비용), V7 (주 판정: f2b_gt_post_ik vs 공식 IK 두 종)
    e2_summary.csv   옮긴 발: 추적 오차, 따름 비율 r, F4, 비율, 떨림, 다리 펴짐, 몸 따라옴
    e2_bootstrap.csv / e2_verdict.csv   V8 (f2b_gt_post_ik vs 공식 IK 두 종, 같은 옮긴 발)
    tables.md        요약

판정 (K24, 결과 전에 고정):
    "좋다"         = 클립·파일 CI 상한 둘 다 < 0
    "나쁘지 않다"  = 클립·파일 CI 상한 둘 다 < noninf_margin (0.05) × 기준선 값 (비열등, 5 % 여유)
    V5: f2b_gt_post − f2b_gt       경계 점프 좋다, L2P 나쁘지 않다
    V6: f2b_gt_ik − f2b_gt         L2P 나쁘지 않다
    V7: f2b_gt_post_ik − [off_two_stage_ik, off_two_stage_rik] 둘 다에 대해
        L2P 좋다, 다리 펴짐 좋다, F4 · 미끄러짐 비율 · 경계 점프 나쁘지 않다
    V8: (옮긴 발) f2b_gt_post_ik − [off_two_stage_ik, _rik] 둘 다에 대해 다리 펴짐 좋다, F4 · 비율 나쁘지 않다

실행: python reinforce/analyze_k24.py      (약 15 초, CPU)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reinforce.analyze import fmt, write_csv  # noqa: E402
from reinforce.analyze_k22 import LABEL, boot_row, both_better, draws, follow_class, load, value  # noqa: E402
from reinforce.common import load_configs, out_dir  # noqa: E402
from src.config import resolve_path  # noqa: E402

MAIN = "f2b_gt_post_ik"
F2B = ("f2b_gt", "f2b_gt_post", "f2b_gt_ramp", "f2b_gt_ik", "f2b_gt_post_ik")


def noninferior(r: dict, margin: float) -> bool:
    """비열등 (K24): 클립·파일 CI 상한이 둘 다 margin × 기준선 값보다 작다 (모든 지표가 낮을수록 좋음).

    입력:  r = boot_row 결과 (ci_hi, ci_hi_file, baseline_value), margin = 0.05
    """
    lim = margin * abs(r["baseline_value"])
    return r["ci_hi"] < lim and r["ci_hi_file"] < lim


def check_same(pc: dict, ref_dir: Path) -> list[dict]:
    """앞 실험의 클립별 파일 (ref_dir/official_t<trans>.npz) 의 모든 숫자 배열이 지금 파일 pc 에도 같은 값으로 있는지.

    K24: ref = K23 (outputs/reinforce/k22/perclip). K22 의 방법은 K24 실행에서 다시 계산되므로 차이가 0 이어야 한다.
    K26: ref = K25 (outputs/reinforce/k24/perclip). 출력: [{"trans", "key", "max_abs_diff"}]
    """
    rows = []
    for t, a in pc.items():
        p = ref_dir / f"official_t{t}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} 가 없습니다 (앞 실험의 eval_k22.py 를 먼저 실행).")
        with np.load(p, allow_pickle=False) as f:
            for k in f.files:
                if f[k].dtype.kind not in "fiub":
                    continue
                if k not in a:
                    raise ValueError(f"K24 파일에 {k} 가 없습니다 (trans {t}).")
                d = float(np.max(np.abs(a[k].astype(np.float64) - f[k].astype(np.float64)))) if f[k].size else 0.0
                rows.append({"trans": t, "key": k, "max_abs_diff": d})
    return rows


def verdict_cell(r: dict, kind: str, margin: float) -> tuple[bool, str]:
    """(성립 여부, 표시 문자열). kind = "better" (좋다) 또는 "noninf" (나쁘지 않다)."""
    ok = both_better(r) if kind == "better" else noninferior(r, margin)
    return ok, f"{r['rel_diff'] * 100:+.1f} % {'✓' if ok else '✗'}"


def main() -> None:
    argparse.ArgumentParser(description="K24 분석").parse_args()
    rcfg, _ = load_configs()
    kc, bc = rcfg["k24"], rcfg["bootstrap"]
    margin = float(kc["noninf_margin"])
    base_dir = rcfg["out_dir"]
    rcfg["out_dir"] = f"{base_dir}/{kc['out']}"
    d = out_dir(rcfg)
    lengths = sorted(set(kc["e1_lengths"]) | set(kc["e2_lengths"]))
    pc = load(d / "perclip", lengths)
    od = d / "tables"
    od.mkdir(parents=True, exist_ok=True)
    main_ik = [f"{kc['main_base']}_ik", f"{kc['main_base']}_rik"]
    B, seed = int(bc["n"]), int(bc["seed"])
    chk = check_same(pc, resolve_path(f"{base_dir}/{rcfg['k22']['out']}") / "perclip")

    e1_methods = list(F2B) + main_ik + ["off_two_stage"]
    pairs_e1 = [("f2b_gt_post", "f2b_gt"), ("f2b_gt_ramp", "f2b_gt"), ("f2b_gt_ik", "f2b_gt"), (MAIN, "f2b_gt"),
                (MAIN, main_ik[0]), (MAIN, main_ik[1]), ("f2b_gt_ik", main_ik[0]), ("f2b_gt_post", main_ik[0])]
    e1_sum, e1_boot, e1_ver, e2_sum, e2_boot, e2_ver = [], [], [], [], [], []
    for t in kc["e1_lengths"]:
        a = pc[t]
        for m in e1_methods:
            e1_sum.append({"trans": t, "method": m, **{c: value(a, m, c) for c in kc["metrics_e1"]}})
        e1_sum.append({"trans": t, "method": "gt", **{c: (value(a, "gt", c) if f"gt__{c}" in a else float("nan"))
                                                     for c in kc["metrics_e1"]}})
        dr = draws(a, B, seed)
        R = {}
        for p, b in pairs_e1:
            for c in kc["metrics_e1"]:
                r = {"trans": t, "primary": p, "baseline": b, "metric": c, **boot_row(a, p, b, c, dr)}
                e1_boot.append(r)
                R[(p, b, c)] = r
        row = {"trans": t}
        v5a, row["V5_bjump"] = verdict_cell(R[("f2b_gt_post", "f2b_gt", "bjump")], "better", margin)
        v5b, row["V5_L2P"] = verdict_cell(R[("f2b_gt_post", "f2b_gt", "L2P")], "noninf", margin)
        v6, row["V6_L2P"] = verdict_cell(R[("f2b_gt_ik", "f2b_gt", "L2P")], "noninf", margin)
        v7 = True
        for b in main_ik:
            for c, kind in (("L2P", "better"), ("leg_ext", "better"), ("foot_skate", "noninf"),
                            ("skate_ratio", "noninf"), ("bjump", "noninf")):
                ok, row[f"V7_{c}__{b}"] = verdict_cell(R[(MAIN, b, c)], kind, margin)
                v7 &= ok
        row.update({"V5": v5a and v5b, "V6": v6, "V7": v7})
        e1_ver.append(row)

    e2m = ["f2b_gt", "f2b_gt_ik", MAIN] + main_ik
    lo_r, hi_r = (float(x) for x in kc["follow"])
    for t in kc["e2_lengths"]:
        a = pc[t]
        dr = draws(a, B, seed)
        for name in kc["edits"]:
            pre = f"e2_{name}__"
            for m in e2m:
                k = pre + m
                track, ign = float(np.mean(a[f"{k}__track"])), float(np.mean(a[f"{k}__ignore"]))
                r = 1.0 - track / ign if ign > 0 else float("nan")
                e2_sum.append({"trans": t, "edit": name, "method": m, "track": track, "ignore": ign, "follow_r": r,
                               "follow_class": follow_class(r, lo_r, hi_r),
                               "foot_skate": value(a, k, "foot_skate"), "skate_ratio": value(a, k, "skate_ratio"),
                               "jitter": value(a, k, "jitter"), "leg_ext": value(a, k, "leg_ext"),
                               "body_follow": float(a[f"{k}__follow_num"].sum() / a[f"{k}__follow_den"].sum())})
            e2_sum.append({"trans": t, "edit": name, "method": "given",
                           "foot_skate": value(a, pre + "given", "foot_skate"),
                           "skate_ratio": value(a, pre + "given", "skate_ratio")})
            row, v8 = {"trans": t, "edit": name}, True
            for b in main_ik:
                for c, kind in (("leg_ext", "better"), ("foot_skate", "noninf"), ("skate_ratio", "noninf")):
                    rr = {"trans": t, "edit": name, "primary": MAIN, "baseline": b, "metric": c,
                          **boot_row(a, pre + MAIN, pre + b, c, dr)}
                    e2_boot.append(rr)
                    ok, row[f"V8_{c}__{b}"] = verdict_cell(rr, kind, margin)
                    v8 &= ok
                rr = {"trans": t, "edit": name, "primary": MAIN, "baseline": b, "metric": "jitter",
                      **boot_row(a, pre + MAIN, pre + b, "jitter", dr)}
                e2_boot.append(rr)
            row["V8"] = v8
            e2_ver.append(row)

    for n, rows in (("check", chk), ("e1_summary", e1_sum), ("e1_bootstrap", e1_boot), ("e1_verdict", e1_ver),
                    ("e2_summary", e2_sum), ("e2_bootstrap", e2_boot), ("e2_verdict", e2_ver)):
        write_csv(rows, od / f"{n}.csv")
    (od / "tables.md").write_text(markdown(chk, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, kc), encoding="utf-8")
    mx = max(r["max_abs_diff"] for r in chk)
    print(f"K23 과의 클립별 최대 차이: {mx:.2e} ({len(chk)} 배열)")
    for r in e1_ver:
        print(f"E1 t{r['trans']}: V5 {r['V5']} (점프 {r['V5_bjump']}, L2P {r['V5_L2P']}), V6 {r['V6']} ({r['V6_L2P']}), V7 {r['V7']}")
    print("E2 V8 성립:", [f"t{r['trans']} {r['edit']}" for r in e2_ver if r["V8"]] or "없음")
    print(f"저장: {od}")


def markdown(chk, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, kc) -> str:
    cols = kc["metrics_e1"]
    mx = max(r["max_abs_diff"] for r in chk)
    L = ["# K24: 발 → 몸 + 후처리 · 마지막 IK", "", f"K22 방법이 K23 결과와 같은지: 클립별 최대 차이 {mx:.2e}", "",
         "## E1 요약 (준 발 = 정답 발)", "", "| trans | 방법 | " + " | ".join(LABEL[c] for c in cols) + " |",
         "|---|---|" + "---|" * len(cols)]
    for r in e1_sum:
        L.append(f"| {r['trans']} | {r['method']} | " + " | ".join(fmt(r[c], 4 if c in ("L2P", "L2Q", "NPSS") else 3)
                                                              for c in cols) + " |")
    vk = [k for k in e1_ver[0] if k.startswith("V7_")]
    L += ["", "## E1 판정 (✓ = 성립; 좋다 = 클립·파일 CI 상한 < 0, 나쁘지 않다 = 상한 < 5 % × 기준선)", "",
          "| trans | V5 | 점프 (좋다) | L2P (나쁘지 않다) | V6 | L2P (나쁘지 않다) | V7 | " + " | ".join(k[3:] for k in vk) + " |",
          "|---|---|---|---|---|---|---|" + "---|" * len(vk)]
    yn = lambda b: "예" if b else "아니오"     # noqa: E731
    for r in e1_ver:
        L.append(f"| {r['trans']} | {yn(r['V5'])} | {r['V5_bjump']} | {r['V5_L2P']} | {yn(r['V6'])} | {r['V6_L2P']} | "
                 f"{yn(r['V7'])} | " + " | ".join(r[k] for k in vk) + " |")
    L += ["", "## E1 bootstrap", "", "| trans | 방법 | 기준선 | 지표 | 값 | 기준선 값 | 차이 (상대) | 클립 CI | 파일 CI | 판정 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in e1_boot:
        L.append(f"| {r['trans']} | {r['primary']} | {r['baseline']} | {r['metric']} | {fmt(r['primary_value'])} | "
                 f"{fmt(r['baseline_value'])} | {fmt(r['mean_diff'])} ({r['rel_diff'] * 100:+.1f} %) | "
                 f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | [{fmt(r['ci_lo_file'])}, {fmt(r['ci_hi_file'])}] | "
                 f"{r['verdict']} / {r['verdict_file']} |")
    L += ["", "## E2 요약 (옮긴 발)", "",
          "| trans | 편집 | 방법 | 추적 cm | r | 판정 | F4 | 비율 % | 떨림 | 다리 펴짐 % | 몸 따라옴 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in e2_sum:
        if r["method"] == "given":
            L.append(f"| {r['trans']} | {r['edit']} | (준 발) | | | | {fmt(r['foot_skate'], 3)} | {fmt(r['skate_ratio'], 1)} | | | |")
        else:
            L.append(f"| {r['trans']} | {r['edit']} | {r['method']} | {fmt(r['track'], 2)} | {fmt(r['follow_r'], 2)} | "
                     f"{r['follow_class']} | {fmt(r['foot_skate'], 3)} | {fmt(r['skate_ratio'], 1)} | {fmt(r['jitter'], 3)} | "
                     f"{fmt(r['leg_ext'], 1)} | {fmt(r['body_follow'], 2)} |")
    vk = [k for k in e2_ver[0] if k.startswith("V8_")]
    L += ["", "## E2 판정 V8", "", "| trans | 편집 | V8 | " + " | ".join(k[3:] for k in vk) + " |", "|---|---|---|" + "---|" * len(vk)]
    for r in e2_ver:
        L.append(f"| {r['trans']} | {r['edit']} | {yn(r['V8'])} | " + " | ".join(r[k] for k in vk) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
