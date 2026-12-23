"""
[연구실] K28 분석: 같은 후처리 기준선 (공식 Two-stage + ramp + IK) 대비 발 → 몸 의 표, bootstrap, 판정 V12 · V13
================================================================================================================
(docs/assumptions.md K28)

사용 순서
    1) python reinforce/eval_k22.py --section k28     (GPU, 약 3 분) → outputs/reinforce/<k28.out>/perclip/
    2) python reinforce/analyze_k28.py                (CPU, 약 20 초) → outputs/reinforce/<k28.out>/tables/

입력: outputs/reinforce/<k28.out>/perclip/official_t<trans>.npz
      확인용: outputs/reinforce/<k26.out>/perclip/ (K27 의 클립별 값; K26 까지의 방법이 같아야 함)
출력 (outputs/reinforce/<k28.out>/tables/, git 제외):
    check.csv        K27 파일의 모든 숫자 배열이 K28 파일에 같은 값으로 있는지 (최대 차이)
    same_bjump.csv   같은 처리끼리 (바탕만 다름) 클립별 경계별 점프의 최대 차이 (K27 해석의 확인, 판정 아님)
    e1_summary.csv   길이 × 방법: k28.metrics_e1 + 경계별 점프 bjump_s · bjump_e
    e1_bootstrap.csv f2b_gt_ramp_ik − [공식 ramp_ik, 공식 ramp_rik, 우리 two_stage ramp_ik],
                     공식 ramp_ik − 공식 ik, 공식 ramp_rik − 공식 rik (ramp 가 공식 Two-stage 에 주는 효과), 클립·파일 95 % CI
    e1_verdict.csv   V12 (주 판정)
    e2_summary.csv   옮긴 발: 추적 오차, 따름 비율 r, F4, 비율, 떨림, 다리 펴짐, 몸 따라옴
    e2_bootstrap.csv / e2_verdict.csv   V13
    tables.md        요약

판정 (K28, 결과 전에 고정, 정의는 K24 · K26 과 같음):
    "좋다"         = 클립·파일 CI 상한 둘 다 < 0
    "나쁘지 않다"  = 클립·파일 CI 상한 둘 다 < noninf_margin (0.05) × 기준선 값
    V12: f2b_gt_ramp_ik − [off_two_stage_ramp_ik, off_two_stage_ramp_rik] 둘 다에 대해
         L2P 좋다, 다리 펴짐 좋다, F4 · 미끄러짐 비율 나쁘지 않다   (= K26 V9 에서 경계 점프만 뺌)
    V13: (옮긴 발) 같은 두 기준선에 대해 다리 펴짐 좋다, F4 · 비율 나쁘지 않다 (= V10 과 같은 기준)
경계 점프는 같은 처리끼리 정의상 같다고 보고 (same_bjump.csv 로 확인) 판정에서 뺀다.

실행: python reinforce/analyze_k28.py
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
PARTS = ("bjump_s", "bjump_e")
V12_RULES = (("L2P", "better"), ("leg_ext", "better"), ("foot_skate", "noninf"), ("skate_ratio", "noninf"))
V13_RULES = (("leg_ext", "better"), ("foot_skate", "noninf"), ("skate_ratio", "noninf"))
LABEL_K28 = {**LABEL, "bjump_s": "점프 시작", "bjump_e": "점프 끝"}


def same_groups(bases) -> list[tuple[str, list[str]]]:
    """같은 처리 (바탕만 다름) 묶음: (이름, [방법 …]). 경계 점프가 클립마다 같아야 하는 묶음 (K28)."""
    return [("ramp", ["f2b_gt_ramp"] + [f"{b}_ramp" for b in bases]),
            ("ramp_ik", [MAIN] + [f"{b}_ramp_ik" for b in bases]),
            ("ramp_rik", [f"{b}_ramp_rik" for b in bases])]


def same_bjump_rows(a: dict, t: int, groups) -> list[dict]:
    """묶음마다 bjump_s · bjump_e · bjump 의 클립별 최대 차이 (묶음 첫 방법 기준) 를 행으로.

    입력:  a = official_t<t>.npz 의 dict ("<방법>__<지표>" (N,))
    출력:  [{"trans", "group", "metric", "methods", "max_abs_diff"}]
    """
    rows = []
    for name, ms in groups:
        for c in PARTS + ("bjump",):
            ref = a[f"{ms[0]}__{c}"].astype(np.float64)
            mx = max(float(np.max(np.abs(a[f"{m}__{c}"].astype(np.float64) - ref))) for m in ms[1:])
            rows.append({"trans": t, "group": name, "metric": c, "methods": " = ".join(ms), "max_abs_diff": mx})
    return rows


def main() -> None:
    argparse.ArgumentParser(description="K28 분석").parse_args()
    rcfg, _ = load_configs()
    kc, bc = rcfg["k28"], rcfg["bootstrap"]
    margin = float(kc["noninf_margin"])
    tol = float(kc["same_bjump_tol"])
    base_dir = rcfg["out_dir"]
    rcfg["out_dir"] = f"{base_dir}/{kc['out']}"
    d = out_dir(rcfg)
    lengths = sorted(set(kc["e1_lengths"]) | set(kc["e2_lengths"]))
    pc = load(d / "perclip", lengths)
    od = d / "tables"
    od.mkdir(parents=True, exist_ok=True)
    mb = kc["main_base"]
    base_ramp = [f"{mb}_ramp_ik", f"{mb}_ramp_rik"]                       # V12 · V13 기준선
    base_plain = [f"{mb}_ik", f"{mb}_rik"]                                # K27 V9 의 기준선 (후처리 없음)
    ref_ts = "two_stage_ramp_ik"                                          # 우리 Two-stage (참고)
    B, seed = int(bc["n"]), int(bc["seed"])
    chk = check_same(pc, resolve_path(f"{base_dir}/{rcfg['k26']['out']}") / "perclip")
    groups = same_groups(kc["bases"])

    cols = list(kc["metrics_e1"]) + list(PARTS)
    e1_methods = ([MAIN, "f2b_gt_ramp", mb, f"{mb}_ramp"] + base_ramp + base_plain +
                  ["two_stage", "two_stage_ramp", ref_ts, "two_stage_ramp_rik"])
    pairs = ([(MAIN, b) for b in base_ramp] + [(MAIN, ref_ts)] +
             [(r, p) for r, p in zip(base_ramp, base_plain)])             # ramp 가 공식 Two-stage 에 주는 효과
    same, e1_sum, e1_boot, e1_ver, e2_sum, e2_boot, e2_ver = [], [], [], [], [], [], []
    for t in kc["e1_lengths"]:
        a = pc[t]
        same += same_bjump_rows(a, t, groups)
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
        row, v12 = {"trans": t}, True
        for b in base_ramp:
            for c, kind in V12_RULES:
                ok, row[f"V12_{c}__{b}"] = verdict_cell(R[(MAIN, b, c)], kind, margin)
                v12 &= ok
        row["V12"] = v12
        e1_ver.append(row)

    lo_r, hi_r = (float(x) for x in kc["follow"])
    for t in kc["e2_lengths"]:
        a = pc[t]
        dr = draws(a, B, seed)
        for name in kc["edits"]:
            pre = f"e2_{name}__"
            for m in [MAIN] + base_ramp + base_plain:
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
            row, v13 = {"trans": t, "edit": name}, True
            for b in base_ramp:
                for c in ("leg_ext", "foot_skate", "skate_ratio", "jitter"):
                    rr = {"trans": t, "edit": name, "primary": MAIN, "baseline": b, "metric": c,
                          **boot_row(a, pre + MAIN, pre + b, c, dr)}
                    e2_boot.append(rr)
                    kind = dict(V13_RULES).get(c)
                    if kind:
                        ok, row[f"V13_{c}__{b}"] = verdict_cell(rr, kind, margin)
                        v13 &= ok
            row["V13"] = v13
            e2_ver.append(row)

    for n, rows in (("check", chk), ("same_bjump", same), ("e1_summary", e1_sum), ("e1_bootstrap", e1_boot),
                    ("e1_verdict", e1_ver), ("e2_summary", e2_sum), ("e2_bootstrap", e2_boot), ("e2_verdict", e2_ver)):
        write_csv(rows, od / f"{n}.csv")
    (od / "tables.md").write_text(markdown(chk, same, tol, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, cols),
                                  encoding="utf-8")
    mx = max(r["max_abs_diff"] for r in chk)
    print(f"K27 와의 클립별 최대 차이: {mx:.2e} ({len(chk)} 배열)")
    smx = max(r["max_abs_diff"] for r in same)
    print(f"같은 처리끼리 경계 점프 최대 차이: {smx:.2e} cm/frame (허용 {tol:.0e}) → {'같음' if smx <= tol else '다름'}")
    for r in e1_ver:
        fails = [k[4:] for k, v in r.items() if k.startswith("V12_") and v.endswith("✗")]
        print(f"E1 t{r['trans']}: V12 {r['V12']} (실패: {', '.join(fails) or '없음'})")
    print("E2 V13 성립:", [f"t{r['trans']} {r['edit']}" for r in e2_ver if r["V13"]] or "없음")
    print(f"저장: {od}")


def markdown(chk, same, tol, e1_sum, e1_ver, e1_boot, e2_sum, e2_ver, cols) -> str:
    """tables.md 내용 (요약 · 확인 · 판정 · bootstrap · E2)."""
    mx = max(r["max_abs_diff"] for r in chk)
    yn = lambda b: "예" if b else "아니오"     # noqa: E731
    L = ["# K28: 같은 후처리 기준선 (공식 Two-stage + ramp + IK)", "",
         f"K26 까지의 방법이 K27 결과와 같은지: 클립별 최대 차이 {mx:.2e}", "",
         f"## 같은 처리끼리 경계 점프 (허용 {tol:.0e} cm/frame, 판정 아닌 확인)", "",
         "| trans | 묶음 | 지표 | 최대 차이 | 같음 |", "|---|---|---|---|---|"]
    for r in same:
        L.append(f"| {r['trans']} | {r['group']} | {r['metric']} | {r['max_abs_diff']:.2e} | "
                 f"{yn(r['max_abs_diff'] <= tol)} |")
    L += ["", "## E1 요약 (준 발 = 정답 발)", "",
          "| trans | 방법 | " + " | ".join(LABEL_K28[c] for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for r in e1_sum:
        L.append(f"| {r['trans']} | {r['method']} | " + " | ".join(fmt(r[c], 4 if c in ("L2P", "L2Q", "NPSS") else 3)
                                                              for c in cols) + " |")
    vk = [k for k in e1_ver[0] if k.startswith("V12_")]
    L += ["", "## E1 판정 V12 (✓ = 성립; 좋다 = 클립·파일 CI 상한 < 0, 나쁘지 않다 = 상한 < 5 % × 기준선)", "",
          "| trans | V12 | " + " | ".join(k[4:] for k in vk) + " |", "|---|---|" + "---|" * len(vk)]
    for r in e1_ver:
        L.append(f"| {r['trans']} | {yn(r['V12'])} | " + " | ".join(r[k] for k in vk) + " |")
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
    vk = [k for k in e2_ver[0] if k.startswith("V13_")]
    L += ["", "## E2 판정 V13", "", "| trans | 편집 | V13 | " + " | ".join(k[4:] for k in vk) + " |", "|---|---|---|" + "---|" * len(vk)]
    for r in e2_ver:
        L.append(f"| {r['trans']} | {r['edit']} | {yn(r['V13'])} | " + " | ".join(r[k] for k in vk) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
