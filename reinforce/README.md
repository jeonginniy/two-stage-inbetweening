# reinforce/: 발 → 몸 연구 보강 (A 단계, 학습 없음)

목적: "발을 먼저 예측하고 그 발을 조건으로 전신을 채우면 (발 → 몸), 학습 범위 (trans ≤ 30) 안에서 Two-stage 보다
정확하고 발 미끄러짐이 적다" 를 **공식 Two-stage 와 같은 클립, 같은 지표 코드로** 검증한다.
설계와 판정 규칙은 `docs/assumptions.md` K1–K9 (결과 전에 고정), 결과는 K10–K13 과 `docs/reinforce_report.md`.
이 주장은 성립하지 않았고 (K10, K16, K19), 2026-12-22 에 주장을 "발 궤적 조건 제어" 로 바꿨다 (K20 사후, 결과 K21, `control.py`).
2026-12-23 에 같은 발 정보를 쓰는 사후 IK 기준선과 옮긴 발 시험을 했다 (K22 설계, 결과 K23, `eval_k22.py` · `analyze_k22.py`).
같은 날 발 → 몸 출력에 후처리 + 마지막 IK 를 더한 시험을 했다 (K24 설계, 결과 K25, `eval_k22.py --section k24` · `analyze_k24.py`).
이어서 후처리를 ramp 로 바꾼 시험을 했다 (K26 설계, 결과 K27, `eval_k22.py --section k26` · `analyze_k26.py`).
마지막으로 공식 Two-stage 에도 같은 ramp + IK 를 준 기준선과 비교했다 (K28 설계, 결과 K29, `eval_k22.py --section k28` · `analyze_k28.py`).
그 두 방법을 나란히 놓은 영상을 만들었다 (K30 설계, 결과 K31, `render_k30.py`).

모든 명령은 프로젝트 루트에서, `.venv` 를 켜고 `export TSI_ENV=lab` 한 뒤 실행한다.
설정은 `configs/eval/reinforce.yaml` (방법, 길이, 체크포인트, 미끄러짐 비율, bootstrap) + `configs/eval/lengths.yaml` (평가셋, L2P 통계, F4).

## 실행 순서

| 순서 | 어디 | 명령 | 출력 | 시간 |
|---|---|---|---|---|
| 1 | 내 저장소 | `python reinforce/export_clips.py` | `outputs/reinforce/clips.json` (평가셋의 클립 목록, 데이터셋 순서) | 수 초 |
| 2 | 내 저장소 → 공식 clone | `clips.json` 을 `~/projects/motion_inbetweening/ext/reinforce/clips.json` 으로 복사 | | |
| 3 | **공식 clone** (env inbetween, GPU, TF32 끔) | 아래 "공식 Two-stage 내보내기" | `ext/reinforce/out/*.npz`, `summary.json` | 약 2 분 |
| 4 | 공식 clone → 내 저장소 | npz 와 `summary.json` 을 `outputs/reinforce/official_preds/` 로 복사 (숫자·배열만) | 1.5 GB | |
| 5 | 내 저장소 (GPU) | `python reinforce/eval_all.py` | `outputs/reinforce/perclip/<set>_t<trans>.npz` (클립별 지표), `*_decomp.json`, `run_info.json` | 약 1.5 분 |
| 6 | 내 저장소 (CPU) | `python reinforce/analyze.py` | `outputs/reinforce/tables/{tables.md, main, readme_check, decomp, category, bootstrap}.csv` | 약 10 초 |
| 7 | 내 저장소 (GPU) | `python reinforce/diag_short.py` | `outputs/reinforce/diag_short/{variants, profile, val_curves}.csv`, `diag.md` | 약 25 초 |

### B1: 발 → 몸 창 규칙 `train_hold` (K14)

```bash
python reinforce/eval_all.py --body-window train_hold     # → outputs/reinforce/b1_train_hold/perclip/ (A 단계 결과는 그대로)
python reinforce/analyze.py --tag b1_train_hold           # → outputs/reinforce/b1_train_hold/tables/
# [official t   5] 2232 클립, 8초 | L2P ... f2b_pred_post 0.1265, f2b_pred 0.1715, f2b_gt 0.1460, ...
```

발 → 몸 세 방법 (`f2b_pred`, `f2b_pred_post`, `f2b_gt`) 만 바뀌고, 값은 `diag_short.py` 의 `train42_hold` 와 같아야 한다.

### B2: 발 전용 Detail 평가 (K15, K18)

`experiments/foot_det/best.pth` (`reinforce.yaml` `b2.ckpt`) 가 있어야 한다. B1 창 규칙과 함께만 쓴다.
`foot_det` (발만) 과 `f2b_fdet_post` (그 발로 `feet_to_body_pred` 몸 모델 + 후처리) 가 더해지고,
bootstrap 에 `b2.bootstrap` 의 쌍이 더해진다. 다른 방법 값은 B1 과 같아야 한다.

```bash
python reinforce/eval_all.py --body-window train_hold --foot-det   # → outputs/reinforce/b2_foot_det/perclip/
python reinforce/analyze.py --tag b2_foot_det                       # → outputs/reinforce/b2_foot_det/tables/
```

### 발 궤적 조건 제어 주장 (K20, 사후)

B1 결과 (`outputs/reinforce/b1_train_hold/perclip/`) 를 다시 분석한다. 새 추론·학습은 없다.
주 방법만 `f2b_gt` (정답 발 조건) 로 바꾸고, `analyze.py` 의 bootstrap 을 그대로 쓴다 (같은 복원추출 표본).
판정: 클립·파일 단위 CI 상한이 둘 다 0 아래일 때만 "좋다". 길이별 주장 성립 = L2P · F4 · 미끄러짐 비율 모두 공식 Two-stage 대비 좋음.
설정은 `reinforce.yaml` 의 `control` 절이다.

```bash
python reinforce/control.py        # → outputs/reinforce/control/{tables.md, summary.csv, bootstrap.csv, verdict.csv, category.csv}
# 주장 성립 길이 (K20): official 30, official 40, official 45
```

### 사후 IK 기준선 + 옮긴 발 (K22, K23)

E1: 공식·내 Two-stage 출력을 준 발 (정답 발) 에 두 다리 IK 로 맞춘 기준선 (`_ik`) 과 루트 수평 이동 + IK (`_rik`).
E2: 디딘 구간은 고정한 채 발자국을 옆 (lat) · 앞 (fwd) 으로 10 · 30 cm 옮긴 발로 발 → 몸 과 IK 를 비교한다.
판정 V1–V4 는 K22 (결과 전에 커밋 `f3b3dc6`) 에 있다. 설정은 `reinforce.yaml` 의 `k22` 절이다.

```bash
python reinforce/eval_k22.py       # → outputs/reinforce/k22/perclip/ (GPU 약 1 분)
python reinforce/analyze_k22.py    # → outputs/reinforce/k22/tables/ (약 20 초)
# K21 과의 클립별 최대 차이: 0.00e+00 (60 항목)
# E1 V1 (L2P) 성립 길이: [30, 40, 45]
```

### 후처리 + 마지막 IK (K24, K25)

발 → 몸 (정답 발) 출력에 식 23 후처리 (`f2b_gt_post`), 마지막 IK (`f2b_gt_ik`), 둘 다 (`f2b_gt_post_ik`, 주 방법), ramp 후처리 (`f2b_gt_ramp`, 참고) 를 더한다.
설정은 `reinforce.yaml` 의 `k24` 절 (= `k22` + `f2b_variants: true`, `noninf_margin: 0.05`) 이다. K22 방법도 다시 계산해 K23 값과 같은지 확인한다.
판정 V5–V8 은 K24 (결과 전에 커밋 `0278124`) 에 있다.

```bash
python reinforce/eval_k22.py --section k24   # → outputs/reinforce/k24/perclip/ (GPU 약 1 분)
python reinforce/analyze_k24.py              # → outputs/reinforce/k24/tables/ (약 15 초)
# K23 과의 클립별 최대 차이: 0.00e+00 (1424 배열)
# E2 V8 성립: ['t30 lat10', 't30 fwd10']
```

### ramp 후처리 + 마지막 IK (K26, K27)

K24 의 네 변형에 `f2b_gt_ramp_ik` (ramp 후처리 → IK, 주 방법) 를 더하고, E1 의 모든 방법에 경계별 점프 `bjump_s` (시작) · `bjump_e` (끝) 를 저장한다.
설정은 `reinforce.yaml` 의 `k26` 절 (= `k22` + `f2b_variants` 목록 + `bjump_parts: true`) 이다. 판정 V9–V11 은 K26 (결과 전에 커밋 `4a532da`) 에 있다.

```bash
python reinforce/eval_k22.py --section k26   # → outputs/reinforce/k26/perclip/ (GPU 약 2 분)
python reinforce/analyze_k26.py              # → outputs/reinforce/k26/tables/ (약 15 초)
# K25 와의 클립별 최대 차이: 0.00e+00 (2344 배열)
# E1 t30: V9 True (실패: 없음), V11 True (점프 -42.5 % ✓, L2P -2.9 % ✓)
```

### 같은 후처리 기준선 (K28, K29)

바탕 (`k22.bases` = 공식 Two-stage, 우리 Two-stage) 마다 `<바탕>_ramp` (정규화 → ramp → 되돌림), `<바탕>_ramp_ik` (주 기준선, 발 → 몸 + ramp + IK 와 같은 처리 순서), `<바탕>_ramp_rik` 를 더 계산한다.
옮긴 발 (E2) 에서는 IK 를 한 두 종만 계산한다. 설정은 `reinforce.yaml` 의 `k28` 절 (= `k26` + `base_variants` + `same_bjump_tol`) 이다.
판정 V12 · V13 과 경계 점프 확인 규칙은 K28 (결과 전에 커밋 `ec109ea`) 에 있다.

```bash
python reinforce/eval_k22.py --section k28   # → outputs/reinforce/k28/perclip/ (GPU 약 2.5 분)
python reinforce/analyze_k28.py              # → outputs/reinforce/k28/tables/ (약 20 초)
# K27 와의 클립별 최대 차이: 0.00e+00 (2694 배열)
# 같은 처리끼리 경계 점프 최대 차이: 6.79e-06 cm/frame (허용 1e-03) → 같음
# E1 t30: V12 True (실패: 없음)
```

### 영상 비교 (K30, K31)

GT / 공식 + ramp + IK / 발 → 몸 + ramp + IK 세 칸과 프레임별 떨림 · 펴진 다리 수 그래프 (0.5 배속). 클립은 K30 규칙 (L2P 차이의 10 · 50 · 90 백분위수,
다리 펴짐 · 떨림 차이의 양쪽 극단) 으로 `k28/perclip` 에서 고른다. 설정은 `configs/viz/reinforce_k30.yaml` 이다.

```bash
python reinforce/render_k30.py --select-only   # 고른 클립만 (영상 없음)
python reinforce/render_k30.py                 # → outputs/videos/reinforce_k30/trans<t>/<규칙>_<클립>.mp4, selection.csv (약 1.5 분)
# outputs/videos/reinforce_k30/trans030/legext_max_obstacles2_subject5_760.mp4  (perclip 과의 최대 차이 3.3e-06)
```

### 공식 Two-stage 내보내기 (3 번)

공식 저장소 파일은 고치지 않는다. 새 스크립트는 clone 의 `ext/` 안에만 둔다 (CLAUDE.md 의 비교용 예외).
두 환경을 섞지 않는다: 아래 명령은 conda env `inbetween` 의 파이썬만 쓴다.

```bash
cd ~/projects/motion_inbetweening
~/miniconda3/envs/inbetween/bin/python -I ext/reinforce_export.py 2>&1 | grep -v "^Processing file" | tee ext/logs/reinforce_export.log
# official t  30 (2232 클립): Context+post L2P 1.0354 L2Q 0.5898 NPSS 0.1210 | Two-stage L2P 0.8948 L2Q 0.5446 NPSS 0.1124
```

5 / 15 / 30 / 45 의 값이 README 와 4 자리까지 같아야 한다. 자세한 기록은 clone 의 `ext/RUNBOOK_ko.md` §12 에 있다.

### 확인할 것

```bash
python reinforce/analyze.py | grep "README 확인"
# README 확인: 8/8 칸이 4 자리까지 같음
pytest tests/test_reinforce.py -q
# 26 passed
```

`eval_all.py` 는 공식 포즈를 내 정답 창에 끼울 때 정답과 경계 프레임 차이가 허용치 (`reinforce.yaml` `official.tol_*`)
를 넘으면 ValueError 로 멈춘다 (K3). 다른 클립에 끼우는 실수를 막기 위해서다.

## 파일

| 파일 | 하는 일 |
|---|---|
| `export_clips.py` | 평가셋 (official 2232, long 2151) 의 클립 목록 (BVH 이름, 시작 프레임) 을 JSON 으로 |
| `common.py` | 모델 로드, 발 → 몸 창 규칙 (`run_body_window`, K14), 공식 포즈 읽기 (`OfficialPreds`), 한 배치의 모든 방법 예측 (`predict_batch`), 발 오차 분해 (`foot_error_parts`), 클립별 지표 (`clip_metrics`), 표준 미끄러짐 비율 설정 |
| `eval_all.py` | 셋·길이마다 모든 방법의 클립별 지표를 npz 로 저장 (A1, A2, A5) |
| `analyze.py` | 주 표, README 확인, 발 오차 분해, 동작별 (A3), paired bootstrap (A4) |
| `diag_short.py` | 정답 발 trans 5 이상 현상 진단 (A6): 창 길이 · target 뒤 발 · 후처리 · best vs last · val 곡선 |
| `control.py` | 발 궤적 조건 제어 주장 (K20): 정답 발 조건의 추적 오차, 기준선 대비 bootstrap, 길이별 판정, 동작별 |
| `condition.py` | 사후 IK 기준선 (`ik_to_feet`, 두 다리 IK + 발 방향, 루트 이동 선택), 발자국 편집 (`footstep_weights`, `edit_feet`), 다리 펴짐 비율 (K22) 과 프레임별 펴짐 (`leg_extended`, K30) |
| `eval_k22.py` | K22 E1 (IK 기준선) · E2 (옮긴 발) 의 클립별 지표 (GPU); `--section k24` 는 발 → 몸 후처리 · 마지막 IK 변형도 계산 (K24), `--section k26` 은 + ramp → IK 와 경계별 점프 (K26), `--section k28` 은 바탕에도 같은 ramp → IK (`ramp_raw`, `base_variants`, K28) |
| `analyze_k22.py` | K22 표, bootstrap (K7 과 같은 표본), 판정 V1–V4, K21 값과 같은지 확인 |
| `analyze_k24.py` | K24 표, bootstrap, 판정 V5–V8 (비열등 `noninferior` 포함), K23 값과 같은지 확인 (`check_same`) |
| `analyze_k26.py` | K26 표, bootstrap, 판정 V9–V11, 경계별 점프 표, K25 값과 같은지 확인 |
| `analyze_k28.py` | K28 표, bootstrap, 판정 V12 · V13, 같은 처리끼리 경계 점프 확인 (`same_bjump.csv`), K27 값과 같은지 확인 |
| `render_k30.py` | K30 영상: 규칙으로 클립 고르기 (`select_clips`), 클립별 계산 (평가와 같은 함수), 펴진 다리 강조 · 떨림 그래프, perclip 값과 같은지 확인 |

표준 미끄러짐 비율 (GMD / CondMDI 정의, 30 fps 적용) 은 `src/evaluation/metrics.skating_ratio_per_clip` 에 있다 (K8).
기존 F4 지표 (`MetricAccumulator`) 는 바꾸지 않았다.
