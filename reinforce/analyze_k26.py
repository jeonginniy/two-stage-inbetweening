"""
[연구실] K26 분석: 발 → 몸 + ramp 후처리 + 마지막 IK (경계 점프) 의 표, bootstrap, 판정 V9–V11 (docs/assumptions.md K26)
=========================================================================================================================

입력: python reinforce/eval_k22.py --section k26 의 outputs/reinforce/<k26.out>/perclip/official_t<trans>.npz
      확인용: outputs/reinforce/<k24.out>/perclip/ (K25 의 클립별 값; K24 까지의 방법이 같아야 함)
출력 (outputs/reinforce/<k26.out>/tables/, git 제외):
    check.csv        K25 파일의 모든 숫자 배열이 K26 파일에 같은 값으로 있는지 (최대 차이)
    e1_summary.csv   길이 × 방법: k26.metrics_e1 + 경계별 점프 bjump_s (시작) · bjump_e (끝)
    e1_bootstrap.csv f2b_gt_ramp_ik − [공식 IK 두 종, f2b_gt_post_ik, f2b_gt_ramp, f2b_gt], 클립·파일 95 % CI
    e1_verdict.csv   V9 (주 판정, vs 공식 IK 두 종), V11 (mean → ramp 교체)
    e2_summary.csv   옮긴 발: 추적 오차, 따름 비율 r, F4, 비율, 떨림, 다리 펴짐, 몸 따라옴
    e2_bootstrap.csv / e2_verdict.csv   V10 (f2b_gt_ramp_ik vs 공식 IK 두 종, 같은 옮긴 발)
    tables.md        요약

판정 (K26, 결과 전에 고정, 정의는 K24 와 같음):
    "좋다"         = 클립·파일 CI 상한 둘 다 < 0
    "나쁘지 않다"  = 클립·파일 CI 상한 둘 다 < noninf_margin (0.05) × 기준선 값
    V9 : f2b_gt_ramp_ik − [off_two_stage_ik, off_two_stage_rik] 둘 다에 대해
         L2P 좋다, 다리 펴짐 좋다, F4 · 미끄러짐 비율 · 경계 점프 나쁘지 않다   (= K24 V7 과 같은 기준)
    V10: (옮긴 발) f2b_gt_ramp_ik − [off_two_stage_ik, _rik] 둘 다에 대해 다리 펴짐 좋다, F4 · 비율 나쁘지 않다 (= V8)
    V11: f2b_gt_ramp_ik − f2b_gt_post_ik 가 경계 점프 좋다, L2P 나쁘지 않다
경계별 점프 (bjump_s, bjump_e) 는 기술 통계이고 판정에 쓰지 않는다.

실행: python reinforce/analyze_k26.py      (약 15 초, CPU)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reinforce.analyze import fmt, write_csv  # noqa: E402
from reinforce.analyze_k22 import LABEL, boot_row, draws, follow_class, load, value  # noqa: E402
from reinforce.analyze_k24 import check_same, verdict_cell  # noqa: E402
from reinforce.common import load_configs, out_dir  # noqa: E402
from src.config import resolve_path  # noqa: E402

MAIN = "f2b_gt_ramp_ik"
PARTS = ("bjump_s", "bjump_e")                     # 경계별 점프 (기술 지표)
E1_METHODS = ("f2b_gt", "f2b_gt_post", "f2b_gt_ramp", "f2b_gt_ik", "f2b_gt_post_ik", MAIN)
E2_METHODS = ("f2b_gt", "f2b_gt_post_ik", MAIN)
V9_RULES = (("L2P", "better"), ("leg_ext", "better"), ("foot_skate", "noninf"), ("skate_ratio", "noninf"),
            ("bjump", "noninf"))
V10_RULES = (("leg_ext", "better"), ("foot_skate", "noninf"), ("skate_ratio", "noninf"))
LABEL_K26 = {**LABEL, "bjump_s": "점프 시작", "bjump_e": "점프 끝"}


def main() -> None:
    argparse.ArgumentParser(description="K26 분석").parse_args()
    rcfg, _ = load_configs()
    kc, bc = rcfg["k26"], rcfg["bootstrap"]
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
    chk = check_same(pc, resolve_path(f"{base_dir}/{rcfg['k24']['out']}") / "perclip")

    cols = list(kc["metrics_e1"]) + list(PARTS)
    e1_methods = list(E1_METHODS) + main_ik + ["off_two_stage"]
    pairs = [(MAIN, main_ik[0]), (MAIN, main_ik[1]), (MAIN, "f2b_gt_post_ik"), (MAIN, "f2b_gt_ramp"), (MAIN, "f2b_gt")]
    e1_sum, e1_boot, e1_ver, e2_sum, e2_boot, e2_ver = [], [], [], [], [], []
    for t in kc["e1_lengths"]:
        a = pc[t]
        for m in e1_methods:
            e1_sum.append({"trans": t, "method": m, **{c: value(a, m, c) for c in cols}})
        e1_sum.append({"trans": t, "method": "gt", **{c: (value(a, "gt", c) if f"gt__{c}" in a else float("nan"))
                                                     for c in cols}})
        dr = draws(a, B, seed)
        R = {}
        for p, b in pairs:
            for c in cols:
                r = {"trans": t, "primary": p, "baseline": b, "metric": c, **boot_row(a, p, b, c, dr)}
                e1_boot.append(r)
                R[(p, b, c)] = r
        row, v9 = {"trans": t}, True
        for b in main_ik:
            for c, kind in V9_RULES:
                ok, row[f"V9_{c}__{b}"] = verdict_cell(R[(MAIN, b, c)], kind, margin)
                v9 &= ok
        v11a, row["V11_bjump"] = verdict_cell(R[(MAIN, "f2b_gt_post_ik", "bjump")], "better", margin)
        v11b, row["V11_L2P"] = verdict_cell(R[(MAIN, "f2b_gt_post_ik", "L2P")], "noninf", margin)
        row.update({"V9": v9, "V11": v11a and v11b})
        e1_ver.append(row)

    lo_r, hi_r = (float(x) for x in kc["follow"])
    for t in kc["e2_lengths"]:
        a = pc[t]
        dr = draws(a, B, seed)
        for name in kc["edits"]:
            pre = f"e2_{name}__"
            for m in list(E2_METHODS) + main_ik:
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
            row, v10 = {"trans": t, "edit": name}, True
            for b in main_ik:
                for c in ("leg_ext", "foot_skate", "skate_ratio", "jitter"):
                    rr = {"trans": t, "edit": name, "primary": MAIN, "baseline": b, "metric": c,
                          **boot_row(a, pre + MAIN, pre + b, c, dr)}
                    e2_boot.append(rr)
                    kind = dict(V10_RULES).get(c)
                    if kind:
                        ok, row[f"V10_{c}__{b}"] = verdict_cell(rr, kind, margin)
                        v10 &= ok
            row["V10"] = v10
            e2_ver.append(row)

    for n, rows in (("check", chk), ("e1_summary", e1_sum), ("e1_bootstrap", e1_boot), ("e1_verdict", e1_ver),
                    ("e2_summary", e2_sum), ("e2_bootstrap", e2_boot), ("e2_verdict", e2_ver)):
        write_csv(rows, od / f"{n}.csv")
    (od / "tables.md").write_text(markdown(chk, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, cols), encoding="utf-8")
    mx = max(r["max_abs_diff"] for r in chk)
    print(f"K25 와의 클립별 최대 차이: {mx:.2e} ({len(chk)} 배열)")
    for r in e1_ver:
        fails = [k[3:] for k, v in r.items() if k.startswith("V9_") and v.endswith("✗")]
        print(f"E1 t{r['trans']}: V9 {r['V9']} (실패: {', '.join(fails) or '없음'}), "
              f"V11 {r['V11']} (점프 {r['V11_bjump']}, L2P {r['V11_L2P']})")
    print("E2 V10 성립:", [f"t{r['trans']} {r['edit']}" for r in e2_ver if r["V10"]] or "없음")
    print(f"저장: {od}")


def markdown(chk, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, cols) -> str:
    mx = max(r["max_abs_diff"] for r in chk)
    yn = lambda b: "예" if b else "아니오"     # noqa: E731
    L = ["# K26: 발 → 몸 + ramp 후처리 + 마지막 IK", "", f"K24 까지의 방법이 K25 결과와 같은지: 클립별 최대 차이 {mx:.2e}", "",
         "## E1 요약 (준 발 = 정답 발; 점프 시작 · 끝 = 경계별 점프, 평균 = 경계 점프)", "",
         "| trans | 방법 | " + " | ".join(LABEL_K26[c] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for r in e1_sum:
        L.append(f"| {r['trans']} | {r['method']} | " + " | ".join(fmt(r[c], 4 if c in ("L2P", "L2Q", "NPSS") else 3)
                                                              for c in cols) + " |")
    vk = [k for k in e1_ver[0] if k.startswith("V9_")]
    L += ["", "## E1 판정 (✓ = 성립; 좋다 = 클립·파일 CI 상한 < 0, 나쁘지 않다 = 상한 < 5 % × 기준선)", "",
          "| trans | V9 | " + " | ".join(k[3:] for k in vk) + " | V11 | 점프 (좋다) | L2P (나쁘지 않다) |",
          "|---|---|" + "---|" * len(vk) + "---|---|---|"]
    for r in e1_ver:
        L.append(f"| {r['trans']} | {yn(r['V9'])} | " + " | ".join(r[k] for k in vk) +
                 f" | {yn(r['V11'])} | {r['V11_bjump']} | {r['V11_L2P']} |")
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
    vk = [k for k in e2_ver[0] if k.startswith("V10_")]
    L += ["", "## E2 판정 V10", "", "| trans | 편집 | V10 | " + " | ".join(k[4:] for k in vk) + " |", "|---|---|---|" + "---|" * len(vk)]
    for r in e2_ver:
        L.append(f"| {r['trans']} | {r['edit']} | {yn(r['V10'])} | " + " | ".join(r[k] for k in vk) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
