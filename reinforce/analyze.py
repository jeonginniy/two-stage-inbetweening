"""
[연구실] 발 → 몸 보강 A1–A5 분석: 표, 발 오차 분해, 동작별, paired bootstrap (docs/assumptions.md K4–K8)
====================================================================================================

입력: reinforce/eval_all.py 의 outputs/reinforce/perclip/<set>_t<trans>.npz, _decomp.json
출력 (outputs/reinforce/tables/, git 제외):
    main.csv        방법 × 길이: L2P, L2Q, NPSS, 전역 위치 L2, 발 L2, F4 미끄러짐 (+GT), 미끄러짐 비율 주/민감도 (+GT)
    readme_check.csv 공식 방법의 L2P/L2Q/NPSS vs README (K3 합격 조건 b)
    decomp.csv      발 오차 분해 (K4): 평균 (cm), MSE 몫, 접촉/비접촉, 앞/중간/끝
    category.csv    동작별 (K6): 클립 수, 방법별 L2P·발 L2
    bootstrap.csv   paired bootstrap (K7): 평균 차이, 클립 단위 95 % CI, BVH 파일 단위 95 % CI, 판정
    tables.md       위 표의 요약 (docs/reinforce_report.md 에 옮길 것)

bootstrap (K7)
    d_i = m_i(f2b_pred_post) − m_i(기준선), 클립 i 를 N 번 복원추출 (10,000 회, seed 0) → 평균 차이의 2.5 / 97.5 percentile.
    NPSS 는 클립 합이 아니라 데이터셋 가중합이라 뽑힌 클립으로 Σ a_i / Σ b_i 를 다시 계산한다
    (a_i = Σ_d emd_i,d · w_i,d, b_i = Σ_d w_i,d, w = 정답 파워라 두 방법에 같음).
    파일 단위: BVH 파일 F 개 (Subject 5: 13 개) 를 복원추출, 뽑힌 파일의 모든 클립 평균.
    판정: CI 상한 < 0 → "좋다", 하한 > 0 → "나쁘다", 그 외 "차이 불명" (모든 지표가 낮을수록 좋음).

실행: python reinforce/analyze.py
      python reinforce/analyze.py --tag b1_train_hold      # B1 (K14): outputs/reinforce/b1_train_hold/ 의 결과
      python reinforce/analyze.py --tag b2_foot_det        # B2 (K15, K18): foot_det, f2b_fdet_post 포함

방법 목록은 perclip npz 에 있는 것만 쓴다 (B2 방법은 --foot-det 로 계산한 결과에만 있음).
bootstrap 쌍: reinforce.yaml bootstrap (primary vs baselines) + B2 방법이 있으면 b2.bootstrap 의 쌍.
모든 쌍이 길이마다 같은 복원추출 표본을 쓴다 (기존 쌍의 값은 쌍을 더해도 바뀌지 않음).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reinforce.common import B2_BODY, B2_FEET, BODY_METHODS, FEET_ONLY, load_configs, out_dir  # noqa: E402
from src.evaluation.metrics import npss_reduce  # noqa: E402

# 표에 쓰는 순서 (npz 에 있는 것만): 전신 방법 (B2 는 f2b_pred_post 바로 뒤) → 발만 있는 방법
_i = BODY_METHODS.index("f2b_pred_post") + 1
ALL_METHODS = BODY_METHODS[:_i] + B2_BODY + BODY_METHODS[_i:] + FEET_ONLY + B2_FEET


def present_methods(a: dict) -> list[str]:
    """npz 하나 (a) 에 결과가 있는 방법 (ALL_METHODS 순서)."""
    return [m for m in ALL_METHODS if f"{m}__foot_l2" in a]
MAIN_COLS = ("L2P", "L2Q", "NPSS", "gpos_l2", "foot_l2", "foot_skate", "skate_ratio", "skate_ratio_v")


def load_perclip(rcfg: dict) -> dict[tuple[str, int], dict[str, np.ndarray]]:
    """{(set, trans): {키: 배열}} (npz 전부, allow_pickle=False)."""
    d = out_dir(rcfg) / "perclip"
    out = {}
    for set_name, lengths in rcfg["lengths"].items():
        for t in lengths:
            p = d / f"{set_name}_t{t}.npz"
            if not p.exists():
                raise FileNotFoundError(f"{p} 가 없습니다 (python reinforce/eval_all.py).")
            with np.load(p, allow_pickle=False) as f:
                out[(set_name, t)] = {k: f[k] for k in f.files}
    return out


def method_value(a: dict, m: str, col: str) -> float:
    """방법 m 의 데이터셋 값 (NPSS 는 가중합, 나머지는 클립 평균, 비율은 %)."""
    if col == "NPSS":
        return npss_reduce(a[f"npss_emd__{m}"], a["npss_w"]) if f"npss_emd__{m}" in a else float("nan")
    key = "foot_l2" if col == "foot_l2" else col
    v = a.get(f"{m}__{key}")
    if v is None or np.all(np.isnan(v)):
        return float("nan")
    return float(np.mean(v)) * (100.0 if col.startswith("skate_ratio") else 1.0)


# -----------------------------------------------------------------------------
# 1) 주 표 + README 확인
# -----------------------------------------------------------------------------
def main_table(pc, rcfg) -> list[dict]:
    rows = []
    for (s, t), a in pc.items():
        for m in present_methods(a):
            r = {"set": s, "trans": t, "method": m}
            for c in MAIN_COLS:
                r[c] = method_value(a, m, c)
            r["foot_skate_gt"] = float(np.mean(a["gt__foot_skate"]))
            r["skate_ratio_gt"] = float(np.mean(a["gt__skate_ratio"])) * 100
            r["skate_ratio_v_gt"] = float(np.mean(a["gt__skate_ratio_v"])) * 100
            r["n_clips"] = int(a["clip_file"].shape[0])
            rows.append(r)
    return rows


def readme_check(main_rows, rcfg, ecfg) -> list[dict]:
    """공식 방법 vs README 4 자리 (K3 b)."""
    ref = ecfg["readme_reference"]
    out = []
    for r in main_rows:
        name = rcfg["official"]["readme_methods"].get(r["method"])
        if r["set"] != "official" or name is None:
            continue
        rv = ref[name].get(r["trans"], ref[name].get(str(r["trans"])))
        if rv is None:
            continue
        mine = [r["L2P"], r["L2Q"], r["NPSS"]]
        same = all(round(a, 4) == round(b, 4) for a, b in zip(mine, rv))
        out.append({"trans": r["trans"], "method": r["method"], "L2P": mine[0], "L2Q": mine[1], "NPSS": mine[2],
                    "readme_L2P": rv[0], "readme_L2Q": rv[1], "readme_NPSS": rv[2], "same_4dp": same})
    return out


# -----------------------------------------------------------------------------
# 2) 발 오차 분해 (K4)
# -----------------------------------------------------------------------------
def decomp_table(rcfg) -> list[dict]:
    d = out_dir(rcfg) / "perclip"
    out = []
    for set_name, lengths in rcfg["lengths"].items():
        for t in lengths:
            rows = json.load(open(d / f"{set_name}_t{t}_decomp.json"))
            by_m = defaultdict(list)
            for r in rows:
                by_m[r["method"]].append(r)
            for m, rs in by_m.items():
                tot = defaultdict(float)
                for r in rs:
                    for k, v in r.items():
                        if k not in ("method", "contact", "third"):
                            tot[k] += v
                n = tot["n"]
                row = {"set": set_name, "trans": t, "method": m}
                for k in ("l2", "xz", "y", "cen", "rel_cen", "root", "rel_root"):
                    row[k] = tot[k] / n
                sq = tot["sq_l2"]
                row["share_cen"] = tot["sq_cen"] / sq             # 전체 위치 (발 중심 수평) 몫
                row["share_rel"] = tot["sq_rel_cen"] / sq         # 발 중심 기준 상대 수평 몫
                row["share_y"] = tot["sq_y"] / sq                 # 높이 몫
                row["share_root"] = tot["sq_root"] / sq if not np.isnan(tot["sq_root"]) else float("nan")
                row["share_rel_root"] = tot["sq_rel_root"] / sq if not np.isnan(tot["sq_rel_root"]) else float("nan")
                for c in (0, 1):
                    rc = [r for r in rs if r["contact"] == c]
                    nc = sum(r["n"] for r in rc)
                    row[f"l2_contact{c}"] = sum(r["l2"] for r in rc) / max(nc, 1)
                    row[f"frac_contact{c}"] = nc / n
                    row[f"sse_share_contact{c}"] = sum(r["sq_l2"] for r in rc) / sq
                    row[f"cen_contact{c}"] = sum(r["cen"] for r in rc) / max(nc, 1)
                    row[f"rel_contact{c}"] = sum(r["rel_cen"] for r in rc) / max(nc, 1)
                    row[f"y_contact{c}"] = sum(r["y"] for r in rc) / max(nc, 1)
                for q in (0, 1, 2):
                    rq = [r for r in rs if r["third"] == q]
                    nq = sum(r["n"] for r in rq)
                    row[f"l2_third{q}"] = sum(r["l2"] for r in rq) / max(nq, 1)
                    row[f"cen_third{q}"] = sum(r["cen"] for r in rq) / max(nq, 1)
                out.append(row)
    return out


# -----------------------------------------------------------------------------
# 3) 동작별 (K6)
# -----------------------------------------------------------------------------
def category_table(pc) -> list[dict]:
    out = []
    for (s, t), a in pc.items():
        cats = a["clip_category"]
        for c in sorted(set(cats.tolist())):
            sel = cats == c
            row = {"set": s, "trans": t, "category": c, "n_clips": int(sel.sum())}
            for m in present_methods(a):
                l2p = a[f"{m}__L2P"][sel]
                row[f"L2P__{m}"] = float(np.mean(l2p)) if not np.all(np.isnan(l2p)) else float("nan")
                row[f"foot_l2__{m}"] = float(np.mean(a[f"{m}__foot_l2"][sel]))
            out.append(row)
    return out


# -----------------------------------------------------------------------------
# 4) paired bootstrap (K7)
# -----------------------------------------------------------------------------
def boot_counts(n: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """복원추출 횟수 행렬 (B, n) float32: 행마다 합이 n (multinomial = 복원추출 n 번)."""
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float32)


def paired_values(a: dict, p: str, b: str, metric: str) -> tuple[np.ndarray, np.ndarray]:
    """bootstrap 에 쓸 (분자 (N,), 분모 (N,)). 평균 차이 = Σ 분자 / Σ 분모 (뽑힌 클립에 대해).

    NPSS: 분자 = Σ_d (emd_p − emd_b) · w, 분모 = Σ_d w.  나머지: 분자 = m_p − m_b, 분모 = 1.
    """
    if metric == "NPSS":
        w = a["npss_w"]
        return ((a[f"npss_emd__{p}"] - a[f"npss_emd__{b}"]) * w).sum(-1), w.sum(-1)
    scale = 100.0 if metric.startswith("skate_ratio") else 1.0
    d = (a[f"{p}__{metric}"] - a[f"{b}__{metric}"]) * scale
    return d, np.ones_like(d)


def bootstrap_pairs(rcfg: dict, a: dict) -> list[tuple[str, list[str]]]:
    """[(주 방법, [기준선])]: reinforce.yaml bootstrap 한 쌍 + (B2 방법이 npz 에 있으면) b2.bootstrap."""
    bc = rcfg["bootstrap"]
    pairs = [(bc["primary"], list(bc["baselines"]))]
    for p, bl in (rcfg.get("b2", {}).get("bootstrap") or {}).items():
        if f"{p}__foot_l2" in a:
            pairs.append((p, list(bl)))
    return pairs


def has_metric(a: dict, m: str, metric: str) -> bool:
    """방법 m 에 지표 값이 있는가 (발만 있는 방법은 L2P/L2Q/NPSS 가 없음)."""
    if metric == "NPSS":
        return f"npss_emd__{m}" in a
    v = a.get(f"{m}__{metric}")
    return v is not None and not np.all(np.isnan(v))


def bootstrap_table(pc, rcfg) -> list[dict]:
    bc = rcfg["bootstrap"]
    B = int(bc["n"])
    out = []
    for (s, t), a in pc.items():
        rng = np.random.default_rng(int(bc["seed"]))
        N = a["clip_file"].shape[0]
        cnt = boot_counts(N, B, rng)                                   # 같은 표본을 모든 지표·기준선에 (paired)
        files = a["clip_file"]
        uf = sorted(set(files.tolist()))
        F = len(uf)
        fidx = np.array([uf.index(f) for f in files])
        cnt_f = rng.multinomial(F, np.full(F, 1.0 / F), size=B).astype(np.float64)
        for p, bases in bootstrap_pairs(rcfg, a):
            for base in bases:
                for metric in bc["metrics"]:
                    if not (has_metric(a, p, metric) and has_metric(a, base, metric)):
                        continue
                    num, den = paired_values(a, p, base, metric)
                    mean = float(num.sum() / den.sum())
                    boot = (cnt @ num.astype(np.float32)) / (cnt @ den.astype(np.float32))
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    num_f = np.bincount(fidx, weights=num, minlength=F)
                    den_f = np.bincount(fidx, weights=den, minlength=F)
                    boot_f = (cnt_f @ num_f) / (cnt_f @ den_f)
                    lo_f, hi_f = np.percentile(boot_f, [2.5, 97.5])
                    base_val = method_value(a, base, metric)
                    out.append({"set": s, "trans": t, "primary": p, "baseline": base, "metric": metric,
                                "primary_value": method_value(a, p, metric), "baseline_value": base_val,
                                "mean_diff": mean, "rel_diff": mean / base_val if base_val else float("nan"),
                                "ci_lo": float(lo), "ci_hi": float(hi), "verdict": verdict(lo, hi),
                                "ci_lo_file": float(lo_f), "ci_hi_file": float(hi_f), "verdict_file": verdict(lo_f, hi_f),
                                "n_clips": int(N), "n_files": F})
    return out


def verdict(lo: float, hi: float) -> str:
    """낮을수록 좋은 지표의 차이 (주 방법 − 기준선) 의 CI → 판정."""
    return "better" if hi < 0 else ("worse" if lo > 0 else "unclear")


# -----------------------------------------------------------------------------
# 저장
# -----------------------------------------------------------------------------
def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def fmt(v, nd=4) -> str:
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def markdown(main_rows, chk, dec, cat, boot, rcfg) -> str:
    """tables.md: 보고서용 요약 표 (영문 방법 이름 = reinforce.yaml methods 키)."""
    L = []
    L.append("# 발 → 몸 보강 A 단계 표 (reinforce/analyze.py 자동 생성)\n")
    L.append("## 1. README 확인 (공식 방법, 내 지표 코드)\n")
    L.append("| trans | method | L2P | README | L2Q | README | NPSS | README | 4 자리 같음 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for r in chk:
        L.append(f"| {r['trans']} | {r['method']} | {r['L2P']:.4f} | {r['readme_L2P']:.4f} | {r['L2Q']:.4f} | "
                 f"{r['readme_L2Q']:.4f} | {r['NPSS']:.4f} | {r['readme_NPSS']:.4f} | {r['same_4dp']} |")
    L.append("\n## 2. 길이별 주 표\n")
    for s in rcfg["lengths"]:
        for t in rcfg["lengths"][s]:
            rs = [r for r in main_rows if r["set"] == s and r["trans"] == t]
            g = rs[0]
            L.append(f"\n### {s} trans {t} ({g['n_clips']} 클립; GT 미끄러짐 F4 {g['foot_skate_gt']:.3f}, "
                     f"비율 {g['skate_ratio_gt']:.2f} % / 민감도 {g['skate_ratio_v_gt']:.2f} %)\n")
            L.append("| method | L2P | L2Q | NPSS | 위치 L2 (cm) | 발 L2 (cm) | 미끄러짐 F4 | 비율 % | 비율 % (2.5cm) |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in rs:
                L.append(f"| {r['method']} | {fmt(r['L2P'])} | {fmt(r['L2Q'])} | {fmt(r['NPSS'])} | {fmt(r['gpos_l2'], 2)} | "
                         f"{fmt(r['foot_l2'], 2)} | {fmt(r['foot_skate'], 3)} | {fmt(r['skate_ratio'], 2)} | "
                         f"{fmt(r['skate_ratio_v'], 2)} |")
    L.append("\n## 3. 발 오차 분해 (K4, 모든 transition 프레임)\n")
    L.append("| set | trans | method | 발 L2 | 발 중심 수평 | 상대 수평 | 높이 | 루트 수평 | 루트 기준 상대 | MSE 몫 중심/상대/높이 | "
             "접촉 L2 / 비접촉 L2 (접촉 비율) | 접촉 SSE 몫 | 앞/중간/끝 L2 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in dec:
        L.append(f"| {r['set']} | {r['trans']} | {r['method']} | {r['l2']:.2f} | {r['cen']:.2f} | {r['rel_cen']:.2f} | "
                 f"{r['y']:.2f} | {fmt(r['root'], 2)} | {fmt(r['rel_root'], 2)} | "
                 f"{r['share_cen'] * 100:.0f} / {r['share_rel'] * 100:.0f} / {r['share_y'] * 100:.0f} % | "
                 f"{r['l2_contact1']:.2f} / {r['l2_contact0']:.2f} ({r['frac_contact1'] * 100:.0f} %) | "
                 f"{r['sse_share_contact1'] * 100:.0f} % | {r['l2_third0']:.2f} / {r['l2_third1']:.2f} / {r['l2_third2']:.2f} |")
    L.append("\n## 4. paired bootstrap (K7): 주 방법 − 기준선\n")
    L.append("| set | trans | primary | baseline | metric | 주 방법 | 기준선 | 차이 (상대) | 클립 95 % CI | 판정 | 파일 95 % CI | 판정 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in boot:
        nd = 2 if r["metric"].startswith("skate_ratio") or r["metric"] == "foot_l2" else 4
        L.append(f"| {r['set']} | {r['trans']} | {r['primary']} | {r['baseline']} | {r['metric']} | {r['primary_value']:.{nd}f} | "
                 f"{r['baseline_value']:.{nd}f} | {r['mean_diff']:+.{nd}f} ({r['rel_diff'] * 100:+.1f} %) | "
                 f"[{r['ci_lo']:+.{nd}f}, {r['ci_hi']:+.{nd}f}] | {r['verdict']} | "
                 f"[{r['ci_lo_file']:+.{nd}f}, {r['ci_hi_file']:+.{nd}f}] | {r['verdict_file']} |")
    L.append("\n## 5. 동작별 (official trans 30)\n")
    c30 = [r for r in cat if r["set"] == "official" and r["trans"] == 30]
    has_b2 = bool(c30) and "L2P__f2b_fdet_post" in c30[0]
    ms = ("off_two_stage", "two_stage", "ctx_post", "f2b_pred_post") + (B2_BODY if has_b2 else ()) + ("f2b_gt",)
    fs = ("off_two_stage", "two_stage", "f2b_pred_post") + (B2_BODY if has_b2 else ()) + ("foot_only",) + \
        (B2_FEET if has_b2 else ())
    L.append("| category | n | " + " | ".join(f"L2P {m}" for m in ms) + " | " + " | ".join(f"발 L2 {m}" for m in fs) + " |")
    L.append("|---|---|" + "---|" * (len(ms) + len(fs)))
    for r in c30:
        L.append(f"| {r['category']} | {r['n_clips']} | " + " | ".join(fmt(r[f'L2P__{m}'], 3) for m in ms) + " | " +
                 " | ".join(fmt(r[f'foot_l2__{m}'], 2) for m in fs) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="발 → 몸 보강 분석 (표·분해·동작별·bootstrap)")
    ap.add_argument("--tag", default=None, help="eval_all.py 의 --tag 와 같게 (outputs/reinforce/<tag>/ 를 읽고 씀)")
    args = ap.parse_args()
    rcfg, ecfg = load_configs()
    if args.tag:
        rcfg["out_dir"] = f"{rcfg['out_dir']}/{args.tag}"
    pc = load_perclip(rcfg)
    od = out_dir(rcfg) / "tables"
    od.mkdir(parents=True, exist_ok=True)
    main_rows = main_table(pc, rcfg)
    chk = readme_check(main_rows, rcfg, ecfg)
    dec = decomp_table(rcfg)
    cat = category_table(pc)
    boot = bootstrap_table(pc, rcfg)
    for name, rows in (("main", main_rows), ("readme_check", chk), ("decomp", dec), ("category", cat),
                       ("bootstrap", boot)):
        write_csv(rows, od / f"{name}.csv")
    md = markdown(main_rows, chk, dec, cat, boot, rcfg)
    (od / "tables.md").write_text(md, encoding="utf-8")
    bad = [r for r in chk if not r["same_4dp"]]
    print(f"README 확인: {len(chk) - len(bad)}/{len(chk)} 칸이 4 자리까지 같음" + (f" — 다른 칸: {bad}" if bad else ""))
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
