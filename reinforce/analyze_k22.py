"""
[연구실] K22 분석: 발 조건 IK 기준선 (E1) + 바꾼 발 (E2) 의 표, bootstrap, 판정 (docs/assumptions.md K22)
======================================================================================================

입력: reinforce/eval_k22.py 의 outputs/reinforce/<k22.out>/perclip/official_t<trans>.npz
      확인용: outputs/reinforce/<control.tag>/perclip/ (K21 의 클립별 값)
출력 (outputs/reinforce/<k22.out>/tables/, git 제외):
    check.csv        E1 의 f2b_gt · off_two_stage · two_stage 클립별 값이 K21 (b1_train_hold) 과 같은지 (최대 차이)
    e1_summary.csv   길이 × 방법: L2P, L2Q, NPSS, 발 L2 (추적), F4, 미끄러짐 비율, 떨림, 경계 점프, 다리 펴짐 (+ GT)
    e1_bootstrap.csv f2b_gt − [IK 4 종, off_two_stage], 클립·파일 95 % CI
    e1_verdict.csv   V1 (L2P), V2 (F4 와 비율) vs off_two_stage_ik 와 _rik 둘 다, 둘 다 성립하는 길이
    e2_summary.csv   길이 × 편집 × 방법: 추적 오차 (전체 / 접촉), 편집 전 거리, 따름 비율 r, F4, 비율, 떨림, 다리 펴짐, 몸 따라옴
    e2_bootstrap.csv f2b_gt − IK 4 종 (같은 바꾼 발), 지표 k22.metrics_e2
    e2_verdict.csv   V3 (r 구간), V4 (F4 와 비율 vs off_two_stage_ik · _rik 둘 다)
    tables.md        요약

판정 (K22, 결과 전에 고정): "좋다" = 클립 단위와 BVH 파일 단위 95 % CI 상한이 둘 다 0 보다 작음.
bootstrap 표본: 길이마다 seed 0 으로 클립 복원추출 → 파일 복원추출 순서 (analyze.py 와 같은 표본).

실행: python reinforce/analyze_k22.py      (약 20 초, CPU)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reinforce.analyze import boot_counts, fmt, method_value, paired_values, verdict, write_csv  # noqa: E402
from reinforce.common import load_configs, out_dir  # noqa: E402
from src.config import resolve_path  # noqa: E402

PRIMARY = "f2b_gt"
SET = "official"
LABEL = {"L2P": "L2P", "L2Q": "L2Q", "NPSS": "NPSS", "foot_l2": "발 L2 (추적)", "foot_skate": "F4",
         "skate_ratio": "비율 %", "jitter": "떨림", "bjump": "경계 점프", "leg_ext": "다리 펴짐 %", "track": "추적 cm"}


def ik_methods(bases) -> list[str]:
    return [f"{b}_{v}" for b in bases for v in ("ik", "rik")]


def load(d: Path, lengths) -> dict[int, dict[str, np.ndarray]]:
    """{trans: npz 내용} (allow_pickle=False)."""
    out = {}
    for t in lengths:
        p = d / f"{SET}_t{t}.npz"
        if not p.exists():
            raise FileNotFoundError(f"{p} 가 없습니다 (python reinforce/eval_k22.py).")
        with np.load(p, allow_pickle=False) as f:
            out[t] = {k: f[k] for k in f.files}
    return out


def value(a: dict, key_prefix: str, metric: str) -> float:
    """데이터셋 값: method_value 그대로 (NPSS 가중합, 비율 %), 다리 펴짐은 %."""
    v = method_value(a, key_prefix, metric)
    return v * 100.0 if metric == "leg_ext" else v


def check_k21(pc: dict, ref_dir: Path) -> list[dict]:
    """E1 의 바탕 세 방법이 K21 (b1_train_hold) 클립별 값과 같은지."""
    rows = []
    for t, a in pc.items():
        p = ref_dir / f"{SET}_t{t}.npz"
        if not p.exists():
            continue
        with np.load(p, allow_pickle=False) as f:
            for m in ("f2b_gt", "off_two_stage", "two_stage"):
                for c in ("L2P", "foot_l2", "foot_skate", "skate_ratio"):
                    d = float(np.max(np.abs(a[f"{m}__{c}"].astype(np.float64) - f[f"{m}__{c}"].astype(np.float64))))
                    rows.append({"trans": t, "method": m, "metric": c, "max_abs_diff": d})
    return rows


def draws(a: dict, B: int, seed: int):
    """analyze.bootstrap_table 과 같은 순서의 복원추출: (클립 횟수 (B, N), 파일 횟수 (B, F), 클립→파일 번호 (N,))."""
    rng = np.random.default_rng(seed)
    N = a["clip_file"].shape[0]
    cnt = boot_counts(N, B, rng)
    files = a["clip_file"]
    uf = sorted(set(files.tolist()))
    F = len(uf)
    fidx = np.array([uf.index(f) for f in files])
    cnt_f = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(np.float64)
    return cnt, cnt_f, fidx


def boot_row(a: dict, p: str, b: str, metric: str, dr) -> dict:
    """p − b 의 평균 차이와 클립·파일 95 % CI (analyze.bootstrap_table 의 한 행과 같은 계산)."""
    cnt, cnt_f, fidx = dr
    F = cnt_f.shape[1]
    num, den = paired_values(a, p, b, metric)
    scale = 100.0 if metric == "leg_ext" else 1.0
    num = num * scale
    mean = float(num.sum() / den.sum())
    boot = (cnt @ num.astype(np.float32)) / (cnt @ den.astype(np.float32))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    nf = np.bincount(fidx, weights=num, minlength=F)
    df = np.bincount(fidx, weights=den, minlength=F)
    bf = (cnt_f @ nf) / (cnt_f @ df)
    lo_f, hi_f = np.percentile(bf, [2.5, 97.5])
    bv = value(a, b, metric)
    return {"primary_value": value(a, p, metric), "baseline_value": bv, "mean_diff": mean,
            "rel_diff": mean / bv if bv else float("nan"), "ci_lo": float(lo), "ci_hi": float(hi),
            "verdict": verdict(lo, hi), "ci_lo_file": float(lo_f), "ci_hi_file": float(hi_f),
            "verdict_file": verdict(lo_f, hi_f)}


def both_better(r: dict) -> bool:
    return r["verdict"] == "better" and r["verdict_file"] == "better"


def follow_class(r: float, lo: float, hi: float) -> str:
    """따름 비율 r 구간 (K22 V3)."""
    return "따른다" if r >= hi else ("일부" if r >= lo else "안 따른다")


def main() -> None:
    argparse.ArgumentParser(description="K22 분석").parse_args()
    rcfg, _ = load_configs()
    kc, bc = rcfg["k22"], rcfg["bootstrap"]
    base_dir = rcfg["out_dir"]
    rcfg["out_dir"] = f"{base_dir}/{kc['out']}"
    d = out_dir(rcfg)
    lengths = sorted(set(kc["e1_lengths"]) | set(kc["e2_lengths"]))
    pc = load(d / "perclip", lengths)
    od = d / "tables"
    od.mkdir(parents=True, exist_ok=True)
    ikm = ik_methods(kc["bases"])
    main_ik = [f"{kc['main_base']}_ik", f"{kc['main_base']}_rik"]
    e1_methods = [PRIMARY, "off_two_stage"] + [m for m in ikm if m.startswith("off_")] + ["two_stage"] + \
                 [m for m in ikm if not m.startswith("off_")]
    lo_r, hi_r = (float(x) for x in kc["follow"])
    B, seed = int(bc["n"]), int(bc["seed"])

    chk = check_k21(pc, resolve_path(f"{base_dir}/{rcfg['control']['tag']}") / "perclip")

    e1_sum, e1_boot, e1_ver, e2_sum, e2_boot, e2_ver = [], [], [], [], [], []
    for t in kc["e1_lengths"]:
        a = pc[t]
        for m in e1_methods:
            e1_sum.append({"trans": t, "method": m, **{c: value(a, m, c) for c in kc["metrics_e1"]}})
        e1_sum.append({"trans": t, "method": "gt", **{c: (value(a, "gt", c) if f"gt__{c}" in a else float("nan"))
                                                     for c in kc["metrics_e1"]}})
        dr = draws(a, B, seed)
        rows = {}
        for b in ikm + ["off_two_stage"]:
            for c in kc["metrics_e1"]:
                r = {"trans": t, "primary": PRIMARY, "baseline": b, "metric": c, **boot_row(a, PRIMARY, b, c, dr)}
                e1_boot.append(r)
                rows[(b, c)] = r
        v1 = all(both_better(rows[(b, "L2P")]) for b in main_ik)
        v2 = all(both_better(rows[(b, c)]) for b in main_ik for c in ("foot_skate", "skate_ratio"))
        e1_ver.append({"trans": t, "V1_L2P": v1, "V2_skate": v2, "claim_vs_ik": v1 and v2,
                       **{f"{c}__{b}": f"{rows[(b, c)]['verdict']}/{rows[(b, c)]['verdict_file']}"
                          for b in main_ik for c in ("L2P", "foot_skate", "skate_ratio")}})

    e2m = [PRIMARY] + ikm
    for t in kc["e2_lengths"]:
        a = pc[t]
        dr = draws(a, B, seed)
        for name in kc["edits"]:
            pre = f"e2_{name}__"
            for m in e2m:
                k = pre + m
                track = float(np.mean(a[f"{k}__track"]))
                ign = float(np.mean(a[f"{k}__ignore"]))
                r = 1.0 - track / ign if ign > 0 else float("nan")
                e2_sum.append({"trans": t, "edit": name, "method": m, "track": track,
                               "track_contact": float(a[f"{k}__track_c_sum"].sum() / max(a[f"{k}__track_c_n"].sum(), 1)),
                               "ignore": ign, "follow_r": r, "follow_class": follow_class(r, lo_r, hi_r),
                               "foot_skate": value(a, k, "foot_skate"), "skate_ratio": value(a, k, "skate_ratio"),
                               "jitter": value(a, k, "jitter"), "leg_ext": value(a, k, "leg_ext"),
                               "body_follow": float(a[f"{k}__follow_num"].sum() / a[f"{k}__follow_den"].sum())})
            e2_sum.append({"trans": t, "edit": name, "method": "given",
                           "foot_skate": value(a, pre + "given", "foot_skate"),
                           "skate_ratio": value(a, pre + "given", "skate_ratio")})
            rows = {}
            for b in ikm:
                for c in kc["metrics_e2"]:
                    rr = {"trans": t, "edit": name, "primary": PRIMARY, "baseline": b, "metric": c,
                          **boot_row(a, pre + PRIMARY, pre + b, c, dr)}
                    e2_boot.append(rr)
                    rows[(b, c)] = rr
            r_p = next(x for x in e2_sum if x["trans"] == t and x["edit"] == name and x["method"] == PRIMARY)
            v4 = all(both_better(rows[(b, c)]) for b in main_ik for c in ("foot_skate", "skate_ratio"))
            e2_ver.append({"trans": t, "edit": name, "follow_r": r_p["follow_r"], "V3": r_p["follow_class"],
                           "V4_skate": v4,
                           **{f"{c}__{b}": f"{rows[(b, c)]['verdict']}/{rows[(b, c)]['verdict_file']}"
                              for b in main_ik for c in ("foot_skate", "skate_ratio")}})

    for n, rows in (("check", chk), ("e1_summary", e1_sum), ("e1_bootstrap", e1_boot), ("e1_verdict", e1_ver),
                    ("e2_summary", e2_sum), ("e2_bootstrap", e2_boot), ("e2_verdict", e2_ver)):
        write_csv(rows, od / f"{n}.csv")
    (od / "tables.md").write_text(markdown(chk, e1_sum, e1_boot, e1_ver, e2_sum, e2_ver, kc, main_ik),
                                  encoding="utf-8")
    mx = max((r["max_abs_diff"] for r in chk), default=float("nan"))
    print(f"K21 과의 클립별 최대 차이: {mx:.2e} ({len(chk)} 항목)")
    print("E1 (IK 기준선 대비 주장 성립 길이):", [r["trans"] for r in e1_ver if r["claim_vs_ik"]] or "없음")
    print("E1 V1 (L2P) 성립 길이:", [r["trans"] for r in e1_ver if r["V1_L2P"]] or "없음")
    print("E2 V3:", ", ".join(f"t{r['trans']} {r['edit']} r={r['follow_r']:.2f} {r['V3']}" for r in e2_ver))
    print("E2 V4 성립:", [f"t{r['trans']} {r['edit']}" for r in e2_ver if r["V4_skate"]] or "없음")
    print(f"저장: {od}")


def markdown(chk, e1_sum, e1_boot, e1_ver, e2_sum, e2_ver, kc, main_ik) -> str:
    L = ["# K22: 발 조건 IK 기준선 (E1) + 바꾼 발 (E2)", ""]
    mx = max((r["max_abs_diff"] for r in chk), default=float("nan"))
    L += [f"K21 (b1_train_hold) 과 같은 바탕 값인지: 클립별 최대 차이 {mx:.2e}", ""]
    cols = kc["metrics_e1"]
    L += ["## E1 요약 (준 발 = 정답 발)", "", "| trans | 방법 | " + " | ".join(LABEL[c] for c in cols) + " |",
          "|---|---|" + "---|" * len(cols)]
    for r in e1_sum:
        L.append(f"| {r['trans']} | {r['method']} | " + " | ".join(fmt(r[c], 4 if c in ("L2P", "L2Q", "NPSS") else 3)
                                                              for c in cols) + " |")
    L += ["", f"## E1 판정 (f2b_gt − {' / '.join(main_ik)}, 클립 / 파일)", "",
          "| trans | V1 L2P | V2 F4·비율 | IK 대비 주장 | " + " | ".join(f"{c} vs {b}" for b in main_ik
                                                                  for c in ("L2P", "foot_skate", "skate_ratio")) + " |",
          "|---|---|---|---|" + "---|" * 6]
    for r in e1_ver:
        L.append(f"| {r['trans']} | {'예' if r['V1_L2P'] else '아니오'} | {'예' if r['V2_skate'] else '아니오'} | "
                 f"{'예' if r['claim_vs_ik'] else '아니오'} | " +
                 " | ".join(r[f"{c}__{b}"] for b in main_ik for c in ("L2P", "foot_skate", "skate_ratio")) + " |")
    L += ["", "## E1 bootstrap (f2b_gt − 기준선)", "",
          "| trans | 기준선 | 지표 | f2b_gt | 기준선 값 | 차이 (상대) | 클립 CI | 파일 CI | 판정 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in e1_boot:
        L.append(f"| {r['trans']} | {r['baseline']} | {r['metric']} | {fmt(r['primary_value'])} | {fmt(r['baseline_value'])} | "
                 f"{fmt(r['mean_diff'])} ({r['rel_diff'] * 100:+.1f} %) | [{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | "
                 f"[{fmt(r['ci_lo_file'])}, {fmt(r['ci_hi_file'])}] | {r['verdict']} / {r['verdict_file']} |")
    L += ["", "## E2 요약 (바꾼 발)", "",
          "| trans | 편집 | 방법 | 추적 cm | 접촉 추적 | 편집 전 거리 | r | V3 | F4 | 비율 % | 떨림 | 다리 펴짐 % | 몸 따라옴 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in e2_sum:
        if r["method"] == "given":
            L.append(f"| {r['trans']} | {r['edit']} | (준 발) | | | | | | {fmt(r['foot_skate'], 3)} | {fmt(r['skate_ratio'], 1)} | | | |")
            continue
        L.append(f"| {r['trans']} | {r['edit']} | {r['method']} | {fmt(r['track'], 2)} | {fmt(r['track_contact'], 2)} | "
                 f"{fmt(r['ignore'], 2)} | {fmt(r['follow_r'], 2)} | {r['follow_class']} | {fmt(r['foot_skate'], 3)} | "
                 f"{fmt(r['skate_ratio'], 1)} | {fmt(r['jitter'], 3)} | {fmt(r['leg_ext'], 1)} | {fmt(r['body_follow'], 2)} |")
    L += ["", f"## E2 판정 (V3: f2b_gt 의 r, V4: f2b_gt − {' / '.join(main_ik)} 의 F4·비율, 클립 / 파일)", "",
          "| trans | 편집 | r | V3 | V4 | " + " | ".join(f"{c} vs {b}" for b in main_ik for c in ("foot_skate", "skate_ratio"))
          + " |", "|---|---|---|---|---|" + "---|" * 4]
    for r in e2_ver:
        L.append(f"| {r['trans']} | {r['edit']} | {r['follow_r']:.2f} | {r['V3']} | {'예' if r['V4_skate'] else '아니오'} | "
                 + " | ".join(r[f"{c}__{b}"] for b in main_ik for c in ("foot_skate", "skate_ratio")) + " |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
