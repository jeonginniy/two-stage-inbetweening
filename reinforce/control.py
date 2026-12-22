"""
[연구실] 발 궤적 조건 제어 주장의 근거 표 (docs/assumptions.md K20, 사후 주장)
==========================================================================

무엇을 하나
    주장을 "발을 예측해서 Two-stage 보다 낫다" (K10·K16·K19 에서 성립하지 않음) 에서
    "발 궤적 (매 프레임 발 4 관절 위치 + 접촉) 을 조건으로 주면 그 발을 따르는 전신을 만들고,
    발 조건이 없는 공식 Two-stage 보다 정답에 가깝고 덜 미끄러진다" 로 바꾼 뒤 (K20),
    그 근거를 **이미 계산된 클립별 결과**로 정리한다. 새 추론·학습은 없다.

    - 방법 = f2b_gt (feet_to_body/best + 정답 발, K14 창 규칙, 후처리 없음, K1)
    - 기준선 = off_two_stage (주), two_stage, ctx_post, off_ctx_post
    - bootstrap = reinforce/analyze.py 의 bootstrap_table 을 그대로 쓰고 주 방법만 바꾼다
      → 길이마다 K7 과 같은 복원추출 표본 (10,000 회, seed 0), 클립·BVH 파일 단위 CI.
    - 판정 (K20, CI 계산 전에 고정): 클립 단위와 파일 단위 CI 상한이 둘 다 0 보다 작아야 "좋다".
      길이별 주장 성립 = L2P, F4, 미끄러짐 비율 세 지표 모두 공식 Two-stage 대비 "좋다".
    - 추적 오차 (출력 발 vs 준 발) 는 문턱이 없어 판정하지 않고 값만 낸다.
      준 발 = 정답 발이므로 발 L2 (K4 분해의 l2) 와 같은 값이다. 접촉 / 비접촉 프레임별로도 낸다.

입력: outputs/reinforce/<control.tag>/perclip/ (reinforce/eval_all.py --body-window train_hold 의 결과)
출력 (outputs/reinforce/<control.out>/, git 제외):
    summary.csv     길이별: 추적 오차 (전체 / 접촉 / 비접촉), L2P·F4·미끄러짐 비율 (주 방법, 기준선, GT)
    bootstrap.csv   f2b_gt − 기준선, 모든 지표 (analyze.py 와 같은 열)
    verdict.csv     길이별 K20 판정 (공식 Two-stage 대비)
    category.csv    동작별 L2P·발 L2 (analyze.category_table 그대로)
    tables.md       위 표의 요약 (docs/reinforce_report.md 에 옮길 것)

사용 순서
    1) python reinforce/eval_all.py --body-window train_hold     (B1, 이미 했으면 생략)
    2) python reinforce/control.py                               (약 10 초, CPU)
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from reinforce.analyze import (  # noqa: E402
    bootstrap_table,
    category_table,
    decomp_table,
    fmt,
    load_perclip,
    method_value,
    write_csv,
)
from reinforce.common import load_configs  # noqa: E402
from src.config import resolve_path  # noqa: E402

# K20 판정에 쓰는 지표 (모두 낮을수록 좋음): (ii) 정확도 = L2P, (iii) 미끄러짐 = F4 와 비율 둘 다
CLAIM_METRICS = ("L2P", "foot_skate", "skate_ratio")
MAIN_BASELINE = "off_two_stage"


def control_rcfg(rcfg: dict) -> tuple[dict, dict]:
    """(읽기용 rcfg, 쓰기용 rcfg) 를 만든다. 입력 rcfg 는 바꾸지 않는다.

    입력:  rcfg = reinforce.yaml 전체 (control 절 필요)
    출력:  src  = out_dir 가 outputs/reinforce/<control.tag> 이고, bootstrap 의 주 방법·기준선이
                  control 절의 값인 사본 (b2 쌍은 뺌 → 주 방법 쌍 하나만)
           dst  = out_dir 가 outputs/reinforce/<control.out> 인 사본
    """
    cc = rcfg["control"]
    src = copy.deepcopy(rcfg)
    src["out_dir"] = f"{rcfg['out_dir']}/{cc['tag']}"
    src["bootstrap"]["primary"] = cc["primary"]
    src["bootstrap"]["baselines"] = list(cc["baselines"])
    src.pop("b2", None)
    dst = copy.deepcopy(rcfg)
    dst["out_dir"] = f"{rcfg['out_dir']}/{cc['out']}"
    return src, dst


def length_verdicts(boot: list[dict], primary: str, baseline: str = MAIN_BASELINE) -> list[dict]:
    """길이별 K20 판정.

    입력:  boot = bootstrap_table 의 행 (dict: set, trans, primary, baseline, metric, verdict, verdict_file, ...)
    출력:  [{set, trans, <지표>_clip, <지표>_file, <지표>_ok, claim}]  (지표 = CLAIM_METRICS)
           <지표>_ok = 클립·파일 판정이 둘 다 "better",  claim = 세 지표 모두 ok
    """
    keys = sorted({(r["set"], r["trans"]) for r in boot}, key=lambda k: (k[0] != "official", k[1]))
    out = []
    for s, t in keys:
        row = {"set": s, "trans": t}
        ok_all = True
        for m in CLAIM_METRICS:
            r = next((b for b in boot if b["set"] == s and b["trans"] == t and b["primary"] == primary
                      and b["baseline"] == baseline and b["metric"] == m), None)
            if r is None:
                raise ValueError(f"bootstrap 행이 없습니다: {s} t{t} {primary} vs {baseline} {m}")
            ok = r["verdict"] == "better" and r["verdict_file"] == "better"
            row[f"{m}_clip"], row[f"{m}_file"], row[f"{m}_ok"] = r["verdict"], r["verdict_file"], ok
            ok_all &= ok
        row["claim"] = ok_all
        out.append(row)
    return out


def summary_table(pc: dict, dec: list[dict], primary: str, baselines: list[str]) -> list[dict]:
    """길이별 요약.

    입력:  pc = load_perclip 결과 {(set, trans): npz 내용},  dec = decomp_table 행 (K4)
    출력:  행마다 추적 오차 track_all / track_contact / track_free (cm, 주 방법의 출력 발 vs 정답 발 = 준 발),
           접촉 프레임 비율, 그리고 L2P / foot_skate / skate_ratio 의 주 방법·기준선·GT 값
    """
    rows = []
    for (s, t), a in pc.items():
        d = next(r for r in dec if r["set"] == s and r["trans"] == t and r["method"] == primary)
        row = {"set": s, "trans": t, "n_clips": int(a["clip_file"].shape[0]),
               "track_all": d["l2"], "track_contact": d["l2_contact1"], "track_free": d["l2_contact0"],
               "frac_contact": d["frac_contact1"]}
        for col in CLAIM_METRICS + ("foot_l2",):
            for m in [primary] + list(baselines):
                row[f"{col}__{m}"] = method_value(a, m, col)
        row["foot_skate__gt"] = float(np.mean(a["gt__foot_skate"]))
        row["skate_ratio__gt"] = float(np.mean(a["gt__skate_ratio"])) * 100
        rows.append(row)
    return rows


def markdown(summ: list[dict], boot: list[dict], ver: list[dict], cat: list[dict], cc: dict) -> str:
    """tables.md: 요약 표, 길이별 판정, 공식 Two-stage 대비 bootstrap, 동작별 (trans 30)."""
    p, bl = cc["primary"], cc["baselines"]
    L = [f"# 발 궤적 조건 제어 (K20, 사후 주장) — 주 방법 `{p}`, 입력 `{cc['tag']}`", ""]
    L += ["## 1. 요약 (추적 오차 = 출력 발 vs 준 발, cm)", "",
          "| set | trans | 추적 전체 | 접촉 | 비접촉 | L2P " + p + " | " + " | ".join(f"L2P {m}" for m in bl)
          + f" | F4 {p} | F4 {MAIN_BASELINE} | F4 GT | 비율 {p} | 비율 {MAIN_BASELINE} | 비율 GT |",
          "|" + "---|" * (12 + len(bl))]
    for r in summ:
        L.append(f"| {r['set']} | {r['trans']} | {fmt(r['track_all'], 2)} | {fmt(r['track_contact'], 2)} | "
                 f"{fmt(r['track_free'], 2)} | {fmt(r[f'L2P__{p}'])} | "
                 + " | ".join(fmt(r[f'L2P__{m}']) for m in bl)
                 + f" | {fmt(r[f'foot_skate__{p}'], 3)} | {fmt(r[f'foot_skate__{MAIN_BASELINE}'], 3)} | "
                 f"{fmt(r['foot_skate__gt'], 3)} | {fmt(r[f'skate_ratio__{p}'], 1)} | "
                 f"{fmt(r[f'skate_ratio__{MAIN_BASELINE}'], 1)} | {fmt(r['skate_ratio__gt'], 1)} |")
    L += ["", f"## 2. 길이별 판정 (K20: {p} − {MAIN_BASELINE}, 클립·파일 CI 상한 둘 다 < 0 이어야 좋다)", "",
          "| set | trans | L2P 클립 / 파일 | F4 클립 / 파일 | 비율 클립 / 파일 | 주장 성립 |", "|---|---|---|---|---|---|"]
    for r in ver:
        L.append(f"| {r['set']} | {r['trans']} | " + " | ".join(f"{r[f'{m}_clip']} / {r[f'{m}_file']}"
                                                              for m in CLAIM_METRICS)
                 + f" | {'예' if r['claim'] else '아니오'} |")
    L += ["", f"## 3. bootstrap ({p} − 기준선, 평균 차이 [클립 95 % CI] / [파일 95 % CI])", "",
          "| set | trans | 기준선 | 지표 | 주 방법 | 기준선 값 | 차이 (상대) | 클립 CI | 파일 CI | 판정 클립 / 파일 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in boot:
        L.append(f"| {r['set']} | {r['trans']} | {r['baseline']} | {r['metric']} | {fmt(r['primary_value'])} | "
                 f"{fmt(r['baseline_value'])} | {fmt(r['mean_diff'])} ({r['rel_diff'] * 100:+.1f} %) | "
                 f"[{fmt(r['ci_lo'])}, {fmt(r['ci_hi'])}] | [{fmt(r['ci_lo_file'])}, {fmt(r['ci_hi_file'])}] | "
                 f"{r['verdict']} / {r['verdict_file']} |")
    c30 = [r for r in cat if r["set"] == "official" and r["trans"] == 30]
    L += ["", f"## 4. 동작별 L2P (official trans 30): {p} vs {MAIN_BASELINE}", "",
          "| 동작 | 클립 | " + p + " | " + MAIN_BASELINE + " | 상대 차이 | 발 L2 " + p + " |", "|---|---|---|---|---|---|"]
    for r in c30:
        a, b = r[f"L2P__{p}"], r[f"L2P__{MAIN_BASELINE}"]
        L.append(f"| {r['category']} | {r['n_clips']} | {fmt(a, 3)} | {fmt(b, 3)} | {(a / b - 1) * 100:+.1f} % | "
                 f"{fmt(r[f'foot_l2__{p}'], 2)} |")
    return "\n".join(L) + "\n"


def main() -> None:
    argparse.ArgumentParser(description="발 궤적 조건 제어 주장의 근거 표 (K20)").parse_args()
    rcfg, _ = load_configs()
    if "control" not in rcfg:
        raise ValueError("configs/eval/reinforce.yaml 에 control 절이 없습니다 (K20).")
    cc = rcfg["control"]
    src, dst = control_rcfg(rcfg)
    pc = load_perclip(src)
    missing = [k for k, a in pc.items() for m in [cc["primary"]] + list(cc["baselines"]) if f"{m}__L2P" not in a]
    if missing:
        raise ValueError(f"perclip 에 방법이 없습니다: {missing[:3]} …")
    od = resolve_path(dst["out_dir"])
    od.mkdir(parents=True, exist_ok=True)
    dec = decomp_table(src)
    summ = summary_table(pc, dec, cc["primary"], cc["baselines"])
    boot = bootstrap_table(pc, src)
    ver = length_verdicts(boot, cc["primary"])
    cat = category_table(pc)
    for name, rows in (("summary", summ), ("bootstrap", boot), ("verdict", ver), ("category", cat)):
        write_csv(rows, od / f"{name}.csv")
    (od / "tables.md").write_text(markdown(summ, boot, ver, cat, cc), encoding="utf-8")
    held = [f"{r['set']} {r['trans']}" for r in ver if r["claim"]]
    print(f"주장 성립 길이 (K20): {', '.join(held) if held else '없음'}")
    print(f"저장: {od}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
