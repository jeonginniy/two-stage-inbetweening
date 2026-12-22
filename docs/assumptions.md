# 가정과 미확인 사항 (Assumptions)

논문에 명시되지 않았거나, 노트북에 LaFAN1 이 없어 확인하지 못한 것을 모두 적는다.
"확인 방법" 의 스크립트는 연구실에서 실행한다.

표기: ✅ 확인됨 · 🟡 간접 근거 있음 (최종 확인 필요) · 🔬 연구실에서 확인 필요

## 0. 1단계 연구실 검증 결과 (실제 LaFAN1)

연구실에서 `scripts/README.md` 의 검증 순서를 실행한 결과. **1단계 데이터 파이프라인 검증 통과.**

| 항목 | 스크립트 | 결과 | 판정 |
|---|---|---|---|
| 클립 수 | `inspect_dataset.py` | train **404195**, benchmark **2232** — 논문 4.1 과 일치 | ✅ C3 (train window 42 기준) |
| 정규화 통계 vs 공식 `train_stats_context.pkl` | `compute_stats.py` → `compare_stats_with_official.py` | 차원별 평균 차이 **~1e-12**, 표준편차 차이 **~1e-8** | ✅ B1, B2, B6, 정렬(B5, A3) 이 공식 코드와 같음 |
| 스켈레톤 불일치 | `check_bvh_roundtrip.py` `skel` | **0개** | ✅ A1 |
| 위치 채널 = OFFSET | `check_bvh_roundtrip.py` `pos=off` | **0** | ✅ A2 |
| 표현 → 복원 오차 | `check_bvh_roundtrip.py` `rot_err`, `fk_err`, `bvh_err` | **1e-13 이하** | ✅ 논문 3.2 표현에 정보 손실 없음 |
| heading (루트 로컬 +Y = 앞) | `check_bvh_roundtrip.py` `heading` | run/sprint/walk 파일에서 **0.47 ~ 0.88, 모두 양수** | ✅ A3 (아래 설명) |

heading 해석: 처음에 "0.9 보다 크면 OK" 라고 적었지만, 실제 값은 0.47~0.88 이다. 그래도 가정이 맞다고 본다.
- 이 값은 "마지막 context 프레임 다음 5프레임 동안의 루트 이동 방향" 과 +X 의 cos 평균이다.
  LaFAN1 의 걷기/달리기 파일에는 옆걸음, 뒷걸음, 제자리 회전이 많이 섞여 있어서 1 보다 작은 것이 자연스럽다.
- 앞 축을 잘못 골랐다면 평균이 0 근처(90° 틀림)나 음수(180° 틀림)여야 한다. 모든 파일이 양수다.
- 결정적으로, 정렬된 데이터로 낸 통계가 공식 통계와 1e-12 수준으로 같다. 공식 코드도 로컬 +Y 를 앞으로 쓰므로
  정렬 결과가 공식과 같다는 뜻이다.

연구실 결과로 보고되지 않은 것 (필요하면 나중에 확인): `check_bvh_roundtrip.py` 요약의 "모든 파일 OFFSET 동일" (A4),
`pytest -m lab`, 복원 BVH 를 Blender 로 본 결과.

## A. 데이터 / 스켈레톤

| # | 가정 | 근거 | 상태 | 확인 방법 |
|---|---|---|---|---|
| A1 | LaFAN1 22관절 이름·부모·순서는 `assets/skeleton_lafan1.yaml` 과 같다 | 공식 코드 테스트(22관절, 발 인덱스 3,4/7,8), LaFAN1 공개 정보 | ✅ 연구실: 불일치 0 | `check_bvh_roundtrip.py` 의 `skel` 열, `pytest -m lab` |
| A2 | 루트가 아닌 관절의 BVH 위치 채널 값은 OFFSET 과 같다. 그래서 모델 입력에는 루트 위치만 넣고, 나머지는 OFFSET 을 쓴다 | 논문 3.2 "local position ... is constant" | ✅ 연구실: `pos=off` 0 | `check_bvh_roundtrip.py` 의 `pos=off` 열 (≈0 이어야 함) |
| A3 | 루트(Hips)의 로컬 **+Y 축이 "앞"** 이다 (정렬할 때 이 축을 월드 +X 로 돌림) | 공식 코드 주석. 또 공식 통계 파일에서 정렬 후 루트 6D 의 2번째 열 평균이 (0.80, −0.05, −0.01) → 로컬 Y 가 거의 +X 를 향함, 루트 x 위치 평균이 +26cm (앞으로 걸어감) | ✅ 연구실: run/sprint/walk 에서 0.47~0.88 (전부 양수) + 통계가 공식과 일치. 0 절 설명 참고 | `check_bvh_roundtrip.py` 의 `heading` 열 |
| A4 | 파일마다 OFFSET 이 다를 수 있다고 보고, 데이터셋은 클립마다 그 파일의 offset 을 함께 준다 | 공식 코드도 파일별 위치값을 FK 에 씀 | 🟡 결과 미보고. 파일별 offset 을 쓰므로 같든 다르든 동작은 맞음 | `check_bvh_roundtrip.py` 요약의 "모든 파일 OFFSET 동일" |
| A5 | LaFAN1 의 발가락(LeftToe, RightToe) 로컬 회전은 사실상 상수다 | 공식 통계 파일에서 해당 6D 차원의 σ ≈ 2e-8 | ✅ (간접) 내 σ 가 공식과 ~1e-8 차이 → 내 발가락 σ 도 1e-6 보다 훨씬 작음 → B7 적용 대상 | `compute_stats.py` 가 출력하는 "σ < 1e-6 인 차원" |

## B. 표현 / 전처리 (논문 3.2, 3.6.1)

| # | 가정 | 근거 | 상태 |
|---|---|---|---|
| B1 | 6D = 회전행렬의 **앞 두 열**, 벡터 안 순서 `[R00, R01, R10, R11, R20, R21]` | 논문은 "rows or columns" 라고만 함. 공식 코드와 같은 선택 → 통계를 공식과 차원별로 비교 가능 | 결정 사항 |
| B2 | 벡터 배치 = `[관절0 6D, …, 관절21 6D, 루트 x,y,z]` (D = 135) | 논문 3.2 "flatten r_t and p_t ... concatenate", 공식 config 의 인덱스 (0~132 회전, 132~135 위치) | ✅ (공식 config 와 일치, 연구실 통계 차원별 일치) |
| B3 | BVH 오일러: 채널 순서가 곧 곱 순서. `Zrotation Yrotation Xrotation` → R = Rz·Ry·Rx, 단위 도 | BVH 표준 관례 | ✅ (손계산 테스트) |
| B4 | "마지막 context 프레임" = 0-based 인덱스 `context_len − 1` (=9) | 논문 3.6.1 | 결정 사항 |
| B5 | 정렬은 루트 XZ 만 0 으로 (높이 Y 는 유지), 회전은 위쪽(Y)축 기준만 | 논문 3.6.1 "XZ coordinates are zeroed", "faces the X+ axis" | ✅ (테스트) |
| B6 | z-score 통계: train_stats 분할(window 50, offset 20)의 정렬된 모든 클립·모든 프레임에 대한 차원별 평균, **모집단** 표준편차(ddof=0) | 논문 3.6.1, 공식 코드 `np.std` | ✅ 연구실: 공식 통계와 평균 ~1e-12, σ ~1e-8 차이 |
| B7 | σ < 1e-6 인 차원은 σ = 1 로 대체 (0 나누기 방지). **공식 코드와 다름** (공식은 그대로 나눔) | A5 의 발가락 차원 때문. 두 방식 모두 그 차원 값이 ≈0 이 되므로 학습엔 영향이 거의 없을 것으로 예상 | 결정 사항 (2단계에서 영향 확인) |
| B8 | 발 접촉 라벨: 프레임 간 \|dx\|+\|dy\|+\|dz\| < 0.2 cm 이면 접촉. 원래 월드 좌표에서 계산, 마지막 프레임은 앞 프레임 복사 | 논문에 생성 방법 없음. 공식 코드 방식 | 가정 |

## C. 분할 / 하이퍼파라미터

| # | 내용 | 근거 |
|---|---|---|
| C1 | train window = **42** (= 10 + 30 + 2) | 논문 3.6.1. 공식 context config 는 41, detail config 는 42 (`docs/context_detail_connection.md`). **2단계 결정: Context 도 42** (E1) |
| C2 | val 분할 (subject5, window 65, offset 160, start_frame 35), `min_trans = 5` | 논문에 없음. 공식 config 값 |
| C3 | 클립 수 = (F − window) // offset + 1 | 공식 코드와 같은 공식. ✅ 연구실: train 404195, benchmark 2232 로 논문과 일치 |

## D. 1단계: 노트북에서 확인한 것 / 연구실에서 확인한 것

- ✅ 회전 변환, 6D 왕복, FK, BVH 파싱(손으로 쓴 BVH), BVH 쓰기→읽기, 정렬/역정렬, 전체 파이프라인 왕복
  → 가짜 데이터로 `pytest` 48개 통과, 복원 오차 ~1e-14
- ✅ 연구실 스크립트 5개가 가짜 LaFAN1 형식 폴더에서 끝까지 실행됨 (값 자체는 가짜라 의미 없음)
- ✅ 실제 LaFAN1 에서의 수치 (A1~A3, A5, C3, 통계 비교) → 연구실에서 확인 완료 (0 절)
- 공식 코드 폴더 `C:\Users\aa010\projects\motion_inbetweening` 가 노트북에 없어서, 참고용으로 GitHub 에서
  임시 폴더에 받아 **읽기만** 했다 (실행/수정/import 하지 않음).

## E. 2단계 Context Transformer (논문 3.3, 3.5, 3.6)

코드: `src/models/`, `src/training/`, `scripts/train_context.py`, 설정 `configs/model/context.yaml`.
공식 코드는 이번에도 임시 폴더에 받아 **읽기만** 했다 (import/복사/실행 없음).

| # | 내용 | 근거 | 상태 |
|---|---|---|---|
| E1 | Context 학습 window = **42** (공식 context config 는 41) | 어텐션 key 를 context·제약·target 프레임으로 제한하므로 target 다음 프레임(41번)은 어떤 transition 출력에도 영향을 주지 않는다 → 41 과 결과가 같다. 42 로 하면 클립 수가 논문(404195)과 같고 Detail 학습(42)과 같은 데이터셋을 쓴다 | 결정 사항 |
| E2 | 입력/출력 차원은 설정에서 계산: D = J×6+3 (J = 스켈레톤 YAML 관절 수), 입력 = D + d_mask(1), 출력 = D | 논문 3.2, 3.3. 코드에 135/136/22 를 쓰지 않음 (`test_model_follows_joint_count`) | 결정 사항 |
| E3 | 어텐션 점수 스케일 1/√d_head (표준). 공식 코드는 1/√d_model. 설정 `attn_scale` 로 바꿀 수 있음 | 논문은 표준 Transformer 를 따른다고만 함 | 결정 사항 (성능 차이 나면 `d_model` 로 비교) |
| E4 | pre-LN 블록 = `x + Sublayer(LN(x))` (표준). 공식 코드는 `LN(x) + Sublayer(LN(x))` (residual 에 정규화된 값을 더함; 공식 코드 docstring 과도 다름) | 표준 pre-LN | 결정 사항 (공식과 다름) |
| E5 | 상대 위치 임베딩 r_{j−i}: 거리 값(스칼라)을 2층 MLP 에 넣어 d_head 벡터, 모든 헤드·층이 공유, 점수에 q_i·r_{j−i} 를 더함 | 논문 식 12–13, 공식 코드 (방향 j−i = key−query 를 공식 skew 트릭과 맞춤) | 공식과 같음 |
| E6 | Keyframe PE 입력 = [t − (t_ctx−1), t_tgt − t], 2층 MLP 출력을 인코더 출력에 더함 | 논문 식 11, 공식 코드 | 공식과 같음 |
| E7 | "회전 = 0" placeholder = **정규화된 공간의 0**. 루트 위치는 앵커(마지막 context, 제약, target) 사이 선형보간 (정규화 공간에서 해도 같음). target 이후 프레임은 0 | 논문 3.3, 공식 코드 | 가정 (공식과 같음) |
| E8 | 어텐션 마스크: 모든 query 가 context·제약·target 프레임만 key 로 봄 (target 이후 프레임도 안 봄) | 논문 그림 5a, 공식 코드 | 공식과 같음 |
| E9 | transition 길이는 **배치마다 하나** 를 [min_trans, max_trans] 에서 균등하게 뽑는다 (배치 안 클립은 같은 길이) | 공식 코드. 논문은 "randomly sample" 이라고만 함 | 가정 |
| E10 | 제약(midway) 프레임: int(0.1 × trans) 번 시도, 각 확률 0.5 로 transition 안 임의 프레임 추가, **전 관절 제약** (d_mask = 1). 부분 제약은 미구현 | 공식 config (`midway_targets_amount/p`, `constrained_slices [[null,null]]`) | 가정 |
| E11 | 손실 (식 21): L_rot(6D, 정규화 되돌린 값) + 0.01·L_pos(FK 전역 위치, cm) + 0.005·L_smooth(예측 전역 위치의 프레임 간 차이, [t_ctx−1, target] 구간), 모두 L1·원소 평균·transition 프레임만. 제약 프레임도 손실에 포함 | 논문 식 21 의 가중치, 공식 코드의 세부 정의 | 가정 (공식과 같음) |
| E12 | 손실 전에 transition 이외 프레임은 정답으로 덮어쓴다 (gradient 는 transition 출력으로만) | 논문 3.6.2, 공식 코드 | 공식과 같음 |
| E13 | 모델 크기: 6층, 8헤드, d_model 512, d_head 64, FFN 512, 인코더/디코더 은닉 512, dropout 0 → **1,038만 파라미터** | 공식 config (논문 수치는 이 환경에서 재확인 못 함) | 🔬 논문 4.1 구현 세부와 대조 필요 |
| E14 | 최적화: Adam, Noam 스케줄 lr = 0.0625 × min(it·8000^-1.5, it^-0.5) (최대 ≈ 7.0e-4), batch 32 | 공식 config/코드 | 가정 |
| E15 | 학습 길이 `max_iters` 500,000 | 논문에 없음, 공식은 2000 epoch(사실상 수동 중단) | 🔬 연구실에서 val 곡선 보고 조절 |
| E16 | 검증: val 분할(subject5, window 65, offset 160, start 35)을 앞에서 t_ctx+trans+2 프레임으로 잘라 trans ∈ {5,15,30} 에서 학습과 같은 손실 + 후처리 후 전역 위치 L2(cm). best 체크포인트는 trans 30 손실 기준 | 공식 코드는 L2P/L2Q/NPSS 로 고름. 공식 평가 지표는 4단계에서 구현 | 결정 사항 (임시) |
| E17 | 후처리 ψ (식 23): 공식 코드의 근사 (양 끝 선형 외삽과 예측의 차이 평균을 δ 로) | 공식 코드 | 가정. 학습에는 안 쓰고 검증/추론에만 |

### 2단계에서 이 환경(데이터 없음)으로 확인한 것

- ✅ 가짜 LaFAN1 형식 데이터로 `pytest` → **65 passed, 4 skipped** (skip = 실제 데이터 테스트).
  새 테스트 17개 (`tests/test_context_model.py`): 차원이 관절 수를 따름, 마스크/PE 입력/보간/합치기/후처리 값,
  상대 위치 어텐션 = 반복문 직접 계산, 모르는 프레임을 바꿔도 다른 프레임 출력 불변(마스크 동작),
  설정 크기 모델 forward/backward (손실 유한, 모든 파라미터 gradient), 작은 모델 과적합(손실 절반 이하),
  학습 스크립트 `--fake-data` 끝까지 실행 (체크포인트/로그 생성, 이어서 학습).
- 🔬 실제 학습, GPU 속도/VRAM, 학습된 모델의 품질 → 연구실 (`scripts/README.md` 의 "2단계: Context Transformer 학습")

## F. 4단계 평가·시각화 (교수님 미팅 피드백, 브랜치 `viz-update`)

코드: `src/evaluation/`, `src/visualization/`, `scripts/render_samples.py`, `scripts/eval_lengths.py`,
설정 `configs/eval/lengths.yaml`, `configs/viz/video.yaml`. 공식 코드는 지표 정의 확인을 위해 **읽기만** 했다.

| # | 내용 | 근거 | 상태 |
|---|---|---|---|
| F1 | **L2P**: 전역 관절 위치 (J×3) 를 z-score 한 뒤 프레임별 L2 → transition 프레임 평균 → 클립 평균. μ, σ 는 Subject 1–4, window 50, offset 20 (20214 클립) 을 **평균 중심 정렬** (루트 XZ 의 클립 평균 = 0, 마지막 context 프레임에서 +X 를 보게) 한 전역 위치의 차원별 평균·모집단 표준편차. 예측·정답은 학습용 정렬 좌표 그대로 쓴다 (같은 평행이동은 차이에서 상쇄) | 논문 4.1 은 Harvey et al. 2020 을 따른다고만 함. 공식 코드 (`benchmark.py`, `rmi.py`) 를 읽고 같은 정의로 새로 작성. 평균 중심 = 우리 정렬 결과에서 루트 XZ 평균만 뺀 것 (yaw 회전이 선형이라 순서 교환 가능) | ✅ interp/zerov 기준선 L2P 가 README 와 소수점 4자리까지 일치 (5/15/30/45) |
| F2 | **NPSS**: transition 구간 전역 쿼터니언 (J×4, 부호 정리) 의 시간축 FFT **실수부** 제곱을 파워로, 차원별 정규화 누적분포의 L1 거리 (EMD), GT 전체 파워로 가중 (가중치는 **데이터셋 전체** 합으로 정규화) 한 합 | 원 논문 (Gopalakrishnan 2019) 은 크기 (magnitude) 를 쓰지만 공식 README 수치는 실수부 기준 | ✅ 기준선 NPSS 가 README 와 소수점 4자리 일치 |
| F3 | **L2Q**: 전역 회전 쿼터니언 (J×4) 의 프레임별 L2 → transition 평균 → 클립 평균. 시간 방향 부호 뒤집힘 제거 (프레임 0 기준). 우리 `matrix_to_quat` 는 w ≥ 0 규약이라 공식 변환과 프레임 0 부호가 다를 수 있으나, GT·예측에 같은 함수를 쓰므로 L2Q·NPSS 는 같다 | 공식 코드 | ✅ 기준선 L2Q 가 README (소수점 2자리) 와 반올림 일치 |
| F3b | 후처리 있음/없음 둘 다 보고 (`model`, `model_nopost`). Context only 비교 대상은 README 의 "w/ post-processing", "WITHOUT post-processing" | README 에 두 수치가 모두 있음 | 결정 사항 |
| F4 | **발 미끄러짐** (논문에 없음): 발가락 (LeftToe, RightToe) 높이 h < H = 3 cm 인 프레임의 수평 속도 × clip(2 − 2^(h/H), 0, 1), transition 프레임·관절 평균 (cm/frame). 같은 값을 GT 로도 계산해 기준으로 보고 | Subject 5 실측: 발목 (Foot) 관절은 서 있을 때도 높이 7~8 cm (1% 분위 6.6 cm), 발가락은 1~3 cm (중앙값 2.5~2.8 cm) → 하나의 H 로 발목·발가락을 함께 다룰 수 없어 발가락만 사용. 가중치 형태는 Zhang et al. 2018 계열에서 흔히 쓰는 식 | 가정 (H 는 설정값, diffusion 모델과 비교할 때 같은 정의를 써야 함) |
| F5 | 긴 길이 평가셋: Subject 5, **window = 10 + max(lengths) + 2 = 312**, offset 40, start 0 → **2151 클립**. 모든 길이에서 같은 시작 프레임 (같은 context), target 만 뒤로 이동. 공식 README 와 비교하는 5/15/30/45 는 공식 벤치마크 (window 65, 2232 클립) 로도 따로 계산 | 공식 벤치마크 window 65 에는 trans ≤ 53 만 들어감. 길이별로 같은 샘플을 비교하려면 가장 긴 길이에 맞춘 window 가 필요 | 결정 사항 |
| F6 | 후처리 (식 23) 는 공식 코드의 근사 (E17): 시작 쪽과 끝 쪽 어긋남의 **평균** δ 를 transition 전체에 더한다. 학습 범위 밖 (예: trans 90) 에서 모델이 target 에 못 미치면 (run1_subject5 4800: 마지막 생성 프레임이 target 에서 ~2 m), δ ≈ 그 절반이 되어 **시작·끝 경계에서 각각 ~1 m 점프** 가 생긴다. 후처리를 끄면 끝 경계에서만 ~2 m 점프 | `render_samples.py` 실측 (trans 90, seed 0 샘플 5개): 후처리 켬 → 경계 점프 최대 +98.8 / +96.7 cm, 끔 → +3.2 / +197.1 cm. trans 30 에서는 ±1.5 cm 이내 | 확인됨. 영상·지표는 후처리 켬/끔 모두 제공 |
| F7 | 영상: 모두 1배속 30fps, `[BEFORE 원본 30 (회색)] [CONTEXT 10] [GENERATED trans] [TARGET 1 + 유지 29]`. BEFORE 는 모델 입력이 아니며, 모델 창과 같은 정렬 (마지막 context 프레임 기준) 로 그린다 | 피드백 [1] + 미팅 후 요청 (재생 속도를 바꾸면 경계가 자연스러운지 판단하기 어려움) | 결정 사항 |
| F8 | 모델 구조상 최대 transition 길이는 없다. 상대 위치 PE (식 12–13) 와 Keyframe PE (식 11) 가 거리 값 (스칼라) 을 MLP 에 넣는 방식이라 고정 길이 표가 없다. 학습 때 본 값은 상대 거리 ≤ 41, keyframe 거리 ≤ 31 이고, 그보다 큰 값은 MLP 외삽 (PReLU → 거의 선형) 이다. 재학습 없이 불가능한 길이는 없으며, 필요한 것은 클립 길이 ≥ ctx + trans + 2 (Subject 5 의 가장 짧은 파일 4742 프레임) 와 메모리 (어텐션 O(T²); T = 312, batch 64 에서 8 GB 안) 뿐 | 코드 (`src/models/layers.py`) | 확인됨 |
| F9 | 결과표의 "학습 범위 밖" = 학습 transition 범위 [min_trans, max_trans] = [5, 30] (학습 run 의 config.yaml) 밖. 공식 README 의 45 도 학습 범위 밖 | 피드백 [3] | 결정 사항 |
| F10 | **길이가 다른 결과끼리 비교할 때 주의**: (a) NPSS 는 transition 프레임 수만큼의 주파수 bin 에 대한 누적분포 L1 거리라서 길이가 길수록 값 자체가 커진다 → 같은 길이 안에서 방법끼리만 비교. (b) 발 미끄러짐은 덜 움직일수록 작아진다 (zero-velocity 는 항상 0). long 평가셋 1/4 표본 실측: trans 300 에서 모델의 루트 속도 1.91 cm/frame (GT 3.40), 발가락 속도 2.79 (GT 3.74) → trans 300 에서 미끄러짐이 줄어든 것은 개선이 아니라 덜 움직인 결과. 이동량과 함께 봐야 함 | 지표 정의 (F2, F4) + 실측 | 해석 주의 |

## G. 3단계 Detail Transformer (논문 3.4, 3.5, 3.6, 브랜치 `detail-transformer`)

코드: `src/models/detail_transformer.py`, `src/training/detail.py`, `src/training/losses.py` (L_c, L_foot 추가),
`scripts/train_detail.py`, 설정 `configs/model/detail.yaml`. 공식 코드는 **읽기만** 했다 (import/복사/실행 없음).

| # | 내용 | 근거 | 상태 |
|---|---|---|---|
| G1 | 구조 = Context 와 같은 층 (상대 위치 어텐션, pre-LN FFN, 6층·8헤드·512), **Keyframe PE 없음**, 출력 = 포즈 D + 발 접촉 C (= 스켈레톤 contact_joints 수, LaFAN1 4 → 139). 기존 `ContextTransformer` 와 체크포인트는 그대로 두고 새 클래스로 작성 | 논문 3.4, 3.6, 공식 config `d_out 139` | 논문과 같음 |
| G2 | 어텐션 마스크 (그림 5b): 모든 query 가 프레임 0..target 을 key 로 봄. **target 이후 프레임은 가림** | 논문 그림 5b 는 "자유롭게 본다" 고만 함. 공식 코드 `atten_mask[:, :target_idx + 1] = False` | 가정 (공식과 같음) |
| G3 | 입력 x_det = 정답 클립에서 transition 만 Context 출력, 제약 (midway) 프레임은 정답으로 되돌림 (전 관절 제약, d_mask 1). m_in 은 Context 와 같음. target 이후 프레임은 정답 (마스크로 가려짐) | 논문 3.4 | 논문과 같음 |
| G4 | Detail 입력을 만들 때 Context 출력은 **후처리 (식 23) 한 값**. Detail 출력에는 기본으로 후처리를 하지 않음 (`infer_two_stage(det_postprocess=False)`) | 논문 3.6.2 "post-processing is only applied during inference of the Context Transformer". 공식 코드: 학습·평가 모두 Context 후처리 켬, `eval_detail_model.py` 는 기본 후처리 없음 (README Detail 수치도 후처리 없음) | 가정 (공식과 같음) |
| G5 | 손실 (식 22): L_rot (6D, 역정규화) + 0.02·L_pos (FK, cm) + 0.05·L_c + 0.05·L_foot, 모두 L1·원소 평균·transition 프레임만. **스무딩 손실 없음** | 논문 3.5, 3.6.1. 공식 config 에 `sw 0.005` 가 있지만 Detail 손실 코드에는 쓰이지 않음 | 논문과 같음 |
| G6 | L_c = ĉ (sigmoid 확률) 과 정답 접촉 라벨 (B8, 0/1) 의 L1. L_foot = ĉ.detach() × 발 관절 4개 (LeftFoot, LeftToe, RightFoot, RightToe) 의 전역 속도 v_t = g_t − g_{t−1} (첫 transition 프레임은 마지막 context 프레임과의 차이) 의 L1 | 논문 식 19, 20 ("sever the gradient back-propagation on ĉ"), 공식 코드 `cal_c_loss`, `cal_f_loss` | 가정 (공식과 같음) |
| G7 | 접촉 출력: transition 프레임은 ĉ, 나머지 프레임은 정답 라벨 (손실은 transition 만이라 영향 없음) | 공식 코드 | 가정 |
| G8 | Detail 정규화 통계 = Context 통계 (`lafan1_context_stats.npz`) 재사용 | 공식 코드의 Detail 통계 (`train_stats_detail.pkl`) 는 Context 통계와 **같은 분할 (window 50, offset 20)·같은 정렬·같은 135차원 표현** 으로 계산 → 값이 같다. 우리 Context 통계는 공식 Context 통계와 1e-12 수준으로 일치 (0 절) | 가정 (근거 있음) |
| G9 | 학습률 base_lr **0.025** (Noam, warmup 8000 → 최대 ≈ 2.8e-4). Context (0.0625) 와 다름 | 논문에 없음. 공식 detail config `lr 0.025` | 가정 |
| G10 | 고정할 Context = `experiments/ctx_base/best.pth` (iteration 338000). 학습 중 eval 모드, `requires_grad=False`, `torch.no_grad` 로 실행 | 논문 3.6.1 "freeze its parameters" | 결정 사항 |
| G11 | transition 길이·제약 프레임은 Context 와 같은 방식으로 배치마다 무작위 (q 0.1, p 0.5), window 42, batch 32, Adam (0.9, 0.999) | 논문 3.6.1 | 논문과 같음 |
| G12 | 학습 길이 max_iters 500,000, best 체크포인트 = val trans 30 손실 최소 (Context 와 같은 기준, E16). val L2P 대신 손실을 쓰는 것은 일관성 때문 | 논문: "최대 200 epoch + early stopping" | 결정 사항 |
| G13 | Detail 출력은 **잔차가 아님**: transition 프레임을 Detail 출력 포즈로 그대로 덮어쓴다 (Context 출력 + Δ 가 아님). 그래서 학습 초기에는 Detail 결과가 Context 보다 훨씬 나쁘다 (300 iteration 에서 val30 위치 오차 45.6 cm vs Context 6.4 cm) | 논문 식 14 (y_det = D(·) 의 R, P). 공식 코드 `get_model_output`: `state_out[..., seq_slice, :] = model_out[..., seq_slice, rp_slice]` (읽기만 함) | 논문·공식과 같음 |
| G15 | **결과 차이 (미해결)**: 두 단계 L2P 개선이 README 보다 작다 (공식 벤치마크 trans 30: Context 만 1.0368 → 두 단계 1.0117, README 1.0354 → 0.8948). 학습 중 val30 위치 오차도 120k iteration 부터 Context 만과 거의 같은 값 (6.36 → 최종 6.20 cm). 가설: Context 가 train 분할에서 훨씬 정확해서 (`ctx_base/best.pth`, trans 5/15/30 위치 오차 train 0.61/1.55/3.75 cm, val 0.74/2.81/6.39 cm) Detail 은 평가 때보다 쉬운 입력으로 학습된다. Detail 자체도 train 손실 0.034, val30 손실 0.117 로 차이가 크다 | 실측 (train 2000 클립 무작위, val 560 클립) | **가설**. G20: 공식 Context 는 train 에서 덜 정확하다 (지지하는 근거, 인과는 미확인). 확인 방법 후보: 덜 학습된 Context 체크포인트로 Detail 학습 |
| G16 | Detail 출력은 후처리하지 않으므로 (G4) 학습 범위 밖에서 Context 가 target 에 못 미친 거리가 **끝 경계 점프** 로 다시 나타난다 (Context 후처리가 양 끝으로 나눴던 것을 Detail 이 되돌림). trans 90 run1_subject5 4800: Context +후처리 시작/끝 +98.8/+96.7 cm → 두 단계 +75.8/+263.5 cm. 학습 범위 안 (trans 30) 에서는 ±0.8 cm | `render_samples.py --stage detail` 실측 (seed 0 샘플 5개) | 확인됨. `detail_post` 로 후처리한 지표도 제공 |
| G17 | 다음 실험 = **이어서 학습** (det_base 500k → det_cont 1M iteration, 같은 Noam 스케줄 계속). 근거: det_base best 가 iteration 498000 (사실상 마지막 검증) 이고 val30 오차가 6.36 → 6.20 cm 로 아직 줄던 중. 공식 Detail 설정 `total_epoch 2000` (≈ 2500만 iteration, best 만 저장) 에 비해 우리 500k 는 약 40 epoch. 공식 `dropout 0.0` × `dropout_iterations 150000` 스케줄은 0 이라 영향 없음 (확인). 새 폴더 best.pth 는 이어간 구간 (500k–1M) 의 최고 | 공식 configs/lafan1_detail_model.json (읽기만) | 결정 사항 (G15 확인용 실험 1) |
| G18 | **G17 결과**: det_cont (1M, best = iteration 978000) 공식 벤치마크 L2P trans 5/15/30/45 = 0.1136/0.4302/0.9909/1.8429 (det_base 0.1177/0.4425/1.0117/1.8686, README 0.1049/0.3943/0.8948/1.6777). val30 손실 0.1171 → 0.1147. 개선은 있으나 README 와의 차이 (trans 30 에서 13% → 11%) 의 대부분이 남는다. 학습 길이를 두 배로 늘린 효과가 이 정도이므로 G15 의 원인은 학습 부족보다 다른 쪽 (Context 의 train/val 차이, 설정 차이) 일 가능성이 크다. long 평가셋에서 trans 90 이상은 여전히 Context 만보다 나쁘다 (300: 21.80 → 23.34) | `eval_lengths.py --detail-ckpt experiments/det_cont/best.pth` 실측 | 확인됨 (G15 는 여전히 미해결) |
| G19 | **공식 Detail 학습 코드 재대조** (G15 원인 찾기, `train/detail_model.py`, `train/utils.py`, `train/context_model.py`, `model/__init__.py` 읽기만). **같음**: 입력 = 고정 Context (+후처리, 제약 프레임 포함 마스크) 출력에서 제약 프레임만 정답으로 되돌린 상태 + m_in (zscore 에 마스크 곱하지 않음), 어텐션 key 0..target, transition 출력만 교체 (residual 아님), 접촉 = sigmoid, transition 밖 접촉은 정답, 손실 L_rot (역정규화 6D) + 0.02 L_pos + 0.05 L_c (L1) + 0.05 L_foot (발·발끝 4관절, v_t = g_t − g_{t−1}, ĉ detach), 제약 프레임 샘플링 (0.1, 0.5), 배치마다 길이 하나 [5, 30], Noam (0.025, warmup 8000), batch 32, train window 42. Detail 통계 `train_stats_detail.pkl` 의 state 는 Context 통계와 같은 데이터셋·같은 특징 (rot 6D + 루트 위치) 이라 G14 와 같은 값. delta 통계는 계산만 하고 쓰지 않음. **다름**: (1) 어텐션 스케일 1/√d_model (우리 1/√d_head, E3), (2) pre-LN residual 에 정규화된 값을 더함 (E4), (3) best = val trans 30 의 gpos+gquat+npss (후처리 없음; 우리 val30 학습 손실), (4) 학습 길이 (2000 epoch 설정). (1)(2) 는 Context 에도 같이 있는데 Context 만은 README 와 일치했으므로 Detail 에서만 크게 작용할지는 불확실 | 공식 코드 읽기 (실행·복사 안 함) | 확인됨. 입력·손실·스케줄 쪽에서는 G15 원인이 될 차이를 찾지 못함. 남은 후보: (1)(2) 구조 차이, G15 의 Context train/val 차이 |
| G20 | **공식 코드 실행 결과** (2026-11-26). 사용자 요청으로 별도 저장소 `~/projects/motion_inbetweening` (commit fa9b6dc) 와 별도 conda env `inbetween` (torch 1.8.2+cu111) 에서 실행했다. 내 저장소로는 숫자만 가져왔다. **(a)** 사전학습 모델로 README 를 재현했다. baseline, Context (후처리 ±), Detail 이 **TF32 를 끄면 README 와 4자리까지 같다**. 켜면 최대 0.0002 차이가 나는데, Ampere 에서 torch 1.8.2 는 TF32 가 기본값이다. **(b)** 공개 체크포인트의 iteration 은 Context 181,000, Detail 1,430,000 이다 (우리 ctx_base 338,000, det_cont 978,000). **(c)** G15 가설을 확인했다. 같은 클립 (train 은 G15 와 같은 `Random(0)` 2000 표본, val 은 560 전부) 과 같은 식 (gpos_l2, cm, 후처리 있음 = Detail 의 입력) 으로 trans 5/15/30 위치 오차를 쟀다. train: 공식 0.637/1.805/4.297, 우리 0.614/1.554/3.747. val: 공식 0.739/2.792/6.517, 우리 0.735/2.807/6.393. val 은 거의 같고, train 에서는 우리 Context 가 trans 15/30 에서 14%/13% 더 정확하다. val/train 비 (trans 30) 는 공식 1.52, 우리 1.71 이다. 즉 공식 Detail 은 평가 때에 더 가까운 (덜 정확한) Context 입력으로 학습됐을 가능성이 있다. 다만 공식 Detail 이 이 Context 체크포인트로 학습됐는지는 확인하지 못했다 | 원본 저장소 `ext/g15_mine.py` (내 .venv) + `ext/g15_official.py` (inbetween env: 원본 `to_start_centered_data` → `evaluate` → `fk_torch`, TF32 끔). 기록은 `ext/RUNBOOK_ko.md` | G15 를 **지지하는 근거** (인과는 미확인). 다음 확인 후보: train 오차가 공식 수준 (trans 30 ≈ 4.3 cm) 인 Context 로 Detail 학습. ctx_base 에는 중간 체크포인트가 없어서 (best, last 만) Context 재학습이 필요하다 |
| G21 | **G15 인과 확인 실험** (2026-11-26 시작). 질문: Context 가 train 에서 덜 정확하면 (공식 수준) Detail 의 개선폭이 README 쪽으로 커지는가. **설계** (결과를 보기 전에 고정): (1) `ctx_g15` = ctx_base 와 같은 설정·seed 로 300k 까지 학습한다. 새 옵션 `train.snapshot_interval=10000` 으로 중간 체크포인트 `snap_it*.pth` 30 개를 남긴다. Noam 학습률은 iteration 에만 의존하므로, 300k 에서 멈춰도 500k run 의 앞 300k 와 같은 일정이다. (2) 고르는 기준: G20 과 같은 측정 (`scripts/eval_train_val_error.py`: train 2000 표본, 후처리 있음, trans 30) 으로 잰 오차가 공식 Context 의 **4.297 cm 에 가장 가까운** 중간 체크포인트를 고른다. (3) `det_g15` = 고른 Context 를 고정하고 det_base 와 같은 설정 (500k) 으로 학습한다. (4) **판정**: 공식 벤치마크에서 Detail 이 자기 Context (+후처리) 대비 줄인 L2P 비율을 비교한다. det_base 는 trans 30 에서 1.0368 → 1.0117 (−2.4%), README 는 1.0354 → 0.8948 (−13.6%) 이다. G15 가 주원인이면 det_g15 의 개선폭이 크게 커져야 한다 (README 쪽). 차이가 없으면 G15 는 주원인이 아니다. 보조 지표: Detail 의 train/val 손실 차이 (det_base 0.034 / 0.117). **한계**: ctx_g15 는 같은 설정이지만 ctx_base 와 비트 단위로 같지는 않다 (it 1000 pos 손실 11.375 vs 10.676, GPU 비결정성). 그래서 "Context 를 다시 학습한 차이" 와 "덜 학습된 Context" 가 섞인다. 판정은 "자기 Context 대비 개선폭" 으로 하여 이 영향을 줄인다 | G20 (공식 Context train 4.297 / val 6.517 cm, 우리 3.747 / 6.393 cm) | **완료** (2026-12-21 에 결과 기록). ctx_g15 300k 는 11/26 23:15 끝, 선택 = `snap_it150000` (train30 4.325 cm). det_g15 500k 는 11/27 05:07 끝 (best.pth = 500000). 공식 벤치마크 trans 30 L2P (`outputs/eval/det_g15/`): 자기 Context + 후처리 1.0438 → Detail 1.0017 (**−4.0 %**), Detail + 후처리 0.9954 (−4.6 %). det_base −2.4 %, README −13.6 %. **판정: G15 는 주원인이 아니다** (개선폭이 README 쪽으로 크게 커지지 않음). Detail val30 손실 0.1159 (det_base 0.117). 명령: `train_context.py --run-name ctx_g15 --max-iters 300000 --set train.snapshot_interval=10000` → `eval_train_val_error.py --ckpts experiments/ctx_g15/snap_it*.pth --select-train30 4.297` → `train_detail.py --run-name det_g15 --context-ckpt $(cat outputs/g15/ctx_g15/selected_ctx.txt)`. 로그 `ctx_g15.out`, `g15_select.out`, `det_g15.out`, `g15_pipeline.out` (커밋하지 않음) |
| G14 | 정규화 통계 경로는 Context 체크포인트 폴더의 `config.yaml` 의 `stats` 를 그대로 쓴다. 데이터 설정 (context_len, forward_world_axis, 스켈레톤 파일) 이 Context 학습 때와 다르면 학습을 시작하지 않는다 | G8 과 같은 이유 | 결정 사항 |

## H. 발 전용 In-betweening 모델 (브랜치 `feat/foot-only`, 코드 `foot_only/`)

교수님 피드백: transition 구간에서 전신 대신 발만 먼저 예측해 정확도를 확인 (이후 발 → 몸통 확장 예정).
비교 기준: ctx_base (같은 구조), ctx_base + det_cont (최종 Two-stage), SLERP (`interp`).

| 번호 | 내용 | 근거 | 상태 |
|---|---|---|---|
| H1 | 출력 = transition 프레임마다 발 4관절 위치 (LeftFoot 3, LeftToe 4, RightFoot 7, RightToe 8; `contact_joints` 순서, 12) + 접촉 logit 4. 좌표 = **정렬 월드** (마지막 context 프레임에서 루트 XZ=0, +X 를 봄; 기존 `gpos_gt` 와 같음, cm) | 루트 기준 좌표는 루트 궤적이 없으면 월드 위치를 복원할 수 없음. 정렬 월드는 `CanonicalFrame` 역변환만으로 복원 (`foot_to_world`), 땅에 붙은 발 = 고정 값 | 결정 사항 (STEP 1 승인) |
| H2 | 입력 = Context Transformer 입력 (전신 135, 모르는 프레임 0, 루트 선형보간) ⊕ **아는 프레임의 발 위치 12** (정규화, 모르는 프레임 0) ⊕ m_in → 148 | 출력이 발 위치이므로 경계 프레임의 발 위치를 직접 준다 (회전 → 위치 FK 를 모델이 배울 필요를 줄임). ctx_base 와 입력이 12차원 다름 | 결정 사항 (STEP 1 승인) |
| H3 | 발 위치 z-score 통계: train_stats 분할 (Subject 1–4, window 50, offset 20, 20214 클립, 1,010,700 프레임) 의 정렬 좌표 발 위치 차원별 평균·모집단 표준편차 → `<cache_dir>/stats/foot_only_stats.npz`. 표준편차 x ≈ 70, y ≈ 21, z ≈ 38–40 cm | 입력 통계 (scripts/compute_stats.py) 와 같은 분할. Subject 5 는 쓰지 않음 | 확인됨 (STEP 2) |
| H4 | 접촉 라벨은 **원래 월드 좌표** 에서 |dx|+|dy|+|dz| < 0.2 cm/frame (기존 데이터셋 라벨 그대로). L1 속도는 Y축 회전에 따라 값이 변해서, 정렬 좌표로 다시 계산하면 임계값 근처 프레임의 0.7% 가 달라진다 (월드 좌표로 계산하면 100% 일치, window 마지막 프레임 제외). 예측 발 위치로 접촉을 판정할 때도 월드 좌표로 되돌려 계산해야 같은 정의가 된다. STEP 0 보고의 "정렬해도 결과 같음" 은 틀린 설명이었음 | `foot_only/check_data.py` [4a] 실측 | 확인됨 |
| H5 | 접촉 라벨 특성: 접촉 프레임 35%. 접촉 프레임의 발 높이 중앙값 2.9 cm 이지만 15 cm 이상이 7.7% → 대부분 obstacles (장애물 위에 선 동작, 30.7%) 와 ground (5.7%) 라서 라벨 오류가 아님. 임계값이 엄격해서 달리기에서는 발목 (Foot) 접촉이 거의 0 이고 발가락만 짧게 잡히며, 걷기에서도 속도가 임계값 근처를 오가며 라벨이 끊긴다 → 접촉 F1 해석 시 주의 | `check_data.py` [4b][4c], `outputs/foot_only/check_data/contact_*.png` | 확인됨 (라벨 정의는 공식 코드 값 유지) |
| H6 | best 체크포인트 = **val trans 30 의 자기 학습 손실 (`val30_loss` = w_pos·L_pos + w_contact·BCE) 최소**. ctx_base 와 같은 규칙 ("val trans 30 에서의 자기 손실") 이지만 손실 식이 달라 값끼리는 비교 불가. 가중치 1:1 에서는 거의 발 위치 L1 이 결정. `val30_foot_l2` 등은 log 에만 기록 | ctx_base 와 절차를 맞춤. 대안 (val30 발 위치 L1 만) 은 접촉을 전혀 반영하지 않음 | 결정 사항 (STEP 3 승인) |
| H7 | 손실 = 1.0·L_pos (발 위치 cm L1, 12 좌표 평균) + 1.0·BCE (접촉 logit 4), transition 프레임만 (제약 프레임 포함). pos_weight 없음. 근거: ctx_base 발 4관절 L1 (val, trans 5/15/30) = 0.64 / 1.93 / 4.19 cm → 학습 범위 평균 수렴 ≈ 2 cm, 상수 예측 BCE 0.64 → 수렴 근처에서 접촉 항 ≈ 10–15%. train 접촉 비율 LeftFoot 29.4%, LeftToe 42.9%, RightFoot 28.3%, RightToe 42.7% (최대 2.5:1) | 실측 (train 406,819 프레임, ctx_base best.pth) | 결정 사항 (STEP 3 승인). 1,000 스텝 실측: 접촉 항 비중 7.5% (pos 7.5 cm, BCE 0.61), 발목 접촉 F1 0 (아직 항상 "비접촉" 예측) → 본 학습 후 관절별 F1 확인, 낮으면 pos_weight 검토 → 본 학습 결과 H9 |
| H8 | 학습 비용 (RTX 3070): 23 ms/iteration, VRAM 최대 341 MB, 파라미터 10,334,933 (ctx_base 10,38만과 거의 같음, 입력·출력 층만 다름) → 500k ≈ 3.2 시간 + 검증 | `train_foot.py --run-name foot_check_1k --max-iters 1000` | 확인됨 |
| H9 | 본 학습 결과 (`experiments/foot_only/`, 2026-11-13 20:38 → 23:57, 3시간 19분, 500k 정상 종료): best = iteration **454000** (val30_loss 3.5254; 마지막 500k 는 3.6175). val (560 클립, 제약 프레임·후처리 없음) trans 5/15/30: 발 L2 0.99 / 2.70 / 6.75 cm, 발 L1 0.49 / 1.31 / 3.21 cm, 접촉 acc (출력) 0.906 / 0.894 / 0.868, 접촉 acc (예측 위치를 월드 좌표로 판정) 0.854 / 0.848 / 0.806. trans 30 접촉 F1: LeftFoot 0.703, LeftToe 0.797, RightFoot 0.689, RightToe 0.804. **발목 F1 은 1k 의 0 에서 회복했지만 50k 이후 0.68–0.70 에서 오르지 않음**, 발끝보다 ~0.1 낮음. 위치로 판정한 발끝 접촉 acc (0.74) 가 출력 (0.84) 보다 낮음 (0.2 cm/frame 기준이 엄격) | `experiments/foot_only/log.csv`, `best.pth` | 확인됨. pos_weight 재학습은 평가 (관절·동작별 F1, `docs/foot_only_eval_plan.md`) 뒤 결정 (미정) |
| H10 | 평가 결과 (`foot_only/eval_foot.py` → `outputs/eval/foot_only/`, official 2232 / long 2151 클립). 검산: GT 발 위치로 판정한 접촉 acc 1.000, GT 발 미끄러짐 0.078; ctx_post / two_stage 발 미끄러짐 (trans 30: 0.476 / 0.281, 45: 0.909 / 0.555) 이 기존 평가와 같음. **발 위치 L2 (cm, official 5/15/30/45)**: foot-only 1.00 / 2.73 / 6.91 / 14.67, two-stage 0.96 / 3.17 / 7.81 / 15.82, ctx+후처리 1.28 / 4.00 / 8.89 / 16.98, SLERP 3.78 / 14.22 / 24.40 / 32.35 → trans 5 를 빼면 foot-only 가 가장 작다. long 60 / 90: foot-only 25.1 / 50.0, two-stage 26.8 / 52.5, ctx+후처리 27.9 / 52.1, SLERP 42.6 / 62.8 → 학습 범위 밖에서는 모두 크게 틀리고 차이가 줄어든다. **발 미끄러짐 (cm/frame)**: 모든 길이에서 foot-only 가 가장 작다 (trans 30: 0.191 vs two-stage 0.281, ctx 0.476; 90: 0.569 vs 1.164, 1.445). 그래도 GT 의 2.4배 (trans 30). **접촉 F1 (official 30)**: 출력 기준 foot-only 0.768 (발목 0.70, 발끝 0.80) vs two-stage 0.740 (0.65, 0.78). 위치 판정 기준 foot-only 0.583, two-stage 0.414, ctx 0.174, SLERP 0.246 → 위치 판정 F1 이 낮은 이유는 recall (발끝 0.41): 예측 발이 접촉 구간에서 0.2 cm/frame 이하로 멈춰 있지 못함. 발목 출력 접촉은 precision 0.75–0.79, recall 0.64–0.65 (발끝 0.86–0.88 / 0.73–0.76). 같은 차이가 Detail 접촉 출력에도 있음 (발목 F1 0.63–0.67). 동작별 (trans 30, 출력 F1 발목): walk 0.72–0.73, run 0.69–0.74 → 발목 차이는 동작보다 관절 쪽. run 의 위치 판정 발끝 F1 은 0.26–0.29 로 낮음 | `outputs/eval/foot_only/{summary.csv, metrics_long.csv, metrics.png}` | 확인됨. pos_weight 는 접촉 출력 recall 만 올릴 수 있고 위치 판정 recall (발 미끄러짐) 은 바꾸지 못함 → 재학습 여부 사용자 결정 대기 |

## I. 발 → 몸 모델 (브랜치 `feat/feet-to-body`, 코드 `feet_to_body/`)

교수님 피드백의 두 번째 단계 (발 → 몸). 발 전용 모델 (H 절) 과 별도 프로젝트로 진행한다.
1차 실험 = 정답 발 조건: "transition 구간의 발을 완벽히 알 때 전신이 얼마나 좋아지는가" 의 상한을 잰다.
비교 기준: ctx_base (구조·손실·학습 설정이 같고 발 조건만 없음).

| 번호 | 내용 | 근거 | 상태 |
|---|---|---|---|
| I1 | 입력 = Context Transformer 입력 (전신 135, 모르는 프레임 0, 루트 선형보간) ⊕ **모든 프레임의 발 조건 16** ⊕ m_in → 152. 발 조건 = 발 4관절 위치 12 (정렬 월드 좌표, 발 전용 모델과 같은 z-score 통계 `foot_only_stats.npz`) + 접촉 4 (0/1 라벨). 출력 = 전신 135 | 발 전용 모델의 출력 (위치 12 + 접촉 logit 4) 과 같은 형식·좌표라서, 다음 단계에서 예측한 발 (접촉은 확률) 을 그대로 넣을 수 있다. 접촉 포함은 사용자 결정 (2026-11-15) | 결정 사항 |
| I2 | 어텐션은 **모든 프레임을 key 로 본다** (`cond.attend_all: true`, key 마스크 없음). ctx_base 는 context·제약·target 프레임만 key (논문 그림 5a) | ctx_base 에서 transition 프레임을 가리는 이유는 그 프레임에 정보가 없기 때문이다. 여기서는 transition 프레임마다 발 정보가 있고, 가리면 각 프레임이 자기 발만 보고 이웃 프레임의 발 (발 궤적) 을 못 본다. ctx_base 의 transition 프레임에는 볼 정보가 없으므로 어텐션 범위 자체는 새 정보원이 아니다: ctx_base 대비 이득의 출처는 발 정보이고, 어텐션을 연 것은 그 정보를 쓰는 통로다 (상한을 재려면 발 정보를 가장 잘 쓰게 해야 함). 단, 발 없이 어텐션만 연 ctx 모델이 ctx_base 와 같은 성능인지는 확인하지 않았다 (추정). `attend_all=false` 학습은 "이웃 프레임의 발 궤적 없이 자기 발만 알아도 되는가" 라는 다른 질문이며, 결과가 기대와 다르거나 구조 차이를 따져야 할 때 돌린다 | 결정 사항 (2026-11-15 사용자 확인: 그대로 진행) |
| I3 | 손실 = ctx_base 와 같은 식 21 (w_rot 1, w_pos 0.01, w_smooth 0.005, transition 프레임만). 발을 따르게 하는 손실·IK 는 없다. best = `val30_loss` 최소 | 발 조건의 효과만 보기 위해 나머지를 같게 둠. 손실 식이 같아서 `val{t}_loss` 를 ctx_base 로그와 바로 비교할 수 있다 | 결정 사항 |
| I4 | 학습 설정 = ctx_base 와 같음 (batch 32, Noam 0.0625 / warmup 8000, 500k, transition 5–30, 제약 프레임 0.1 / 0.5, seed 0). 학습 중 발 조건은 항상 정답 (노이즈 없음) | 공정한 비교 (사용자 결정 2026-11-15). 정답 발로만 학습하므로, 예측한 발을 넣을 때는 학습·추론 입력 분포가 달라진다 (다음 단계에서 확인할 것) | 결정 사항 |
| I5 | 학습 비용 (RTX 3070): 36 ms/iteration, VRAM 최대 350 MB, 파라미터 10,398,028 → 500k ≈ 5 시간 + 검증. 1k 확인 (`body_check_1k`): val30_loss 0.2387, val30_gpos_l2 15.9 cm (학습 초기라 의미 없음, 동작 확인용) | `train_body.py --run-name body_check_1k --max-iters 1000` | 확인됨 |
| I6 | 본 학습 결과 (`experiments/feet_to_body/`, 2026-11-15 02:41 → 07:33, 500k 정상 종료): best = iteration **164000** (val30_loss 0.0654; 마지막 500k 는 0.0673). val (560 클립, 정답 발 조건) trans 5/15/30, best 기준: 손실 0.0390 / 0.0505 / 0.0654 (ctx_base best: 0.0267 / 0.0531 / 0.0885), 전역 위치 L2 (후처리 포함) 0.86 / 2.29 / 3.85 cm (ctx_base 0.73 / 2.79 / 6.36), 출력 발 vs 준 발 2.82 / 2.16 / 1.38 cm. **짧은 구간이 늦게 배운다**: val5 의 발 차이는 164k 2.82 → 500k 1.33 cm 로 끝까지 내려가는 중이고 (val5_loss 0.039 → 0.029, 그래도 ctx_base 0.027 보다 나쁨), val30_loss 는 164k 이후 오르지 않고 정체. 그래서 "val30_loss 최소" 규칙 (I3) 이 짧은 구간이 덜 배운 시점을 best 로 골랐다 | `experiments/feet_to_body/log.csv`, ctx_base `log.csv` (같은 식) | 확인됨. 짧은 구간이 늦는 원인은 미확인 (추정: 절대 좌표 발 위치로 몸 위치를 cm 단위로 맞춰야 하는데, 짧은 구간은 context 보간만으로 이미 1 cm 안쪽이라 발 조건의 오차가 오히려 큼) |
| I7 | 평가 결과 (`feet_to_body/eval_body.py` → `outputs/eval/feet_to_body/`, best.pth, official 2232 / long 2151 클립). 검산: ctx_post / two_stage 의 L2P (trans 30: 1.0368 / 0.9909) 와 발 미끄러짐 (0.476 / 0.281) 이 기존 평가와 같음. **(1) 정답 발 조건 (상한)**: L2P trans 15 / 30 / 45 = 0.363 (후처리) / 0.650 / 1.156 (후처리) vs Two-stage 0.430 / 0.991 / 1.843 → trans 30 에서 −34%, 발 미끄러짐 0.200 vs 0.281, 출력 발 vs 정답 발 1.45 cm. 단 trans 5 는 0.140 (후처리) 로 Two-stage 0.114, Context 0.129 보다 나쁘고, 후처리 없이는 0.360 (I6 의 덜 배운 짧은 구간). **(2) 예측한 발 조건** (foot_only best 의 출력, 학습 때 본 적 없는 입력): L2P trans 5 / 15 / 30 / 45 = 0.149 / 0.449 / 0.954 / 1.881 (후처리) vs Two-stage 0.114 / 0.430 / 0.991 / 1.843 → trans 30 만 Two-stage 보다 조금 좋고 (−3.8%) 나머지는 나쁨. 준 발은 잘 따름 (출력 발 vs 준 발 1.42 cm, trans 30) 이라 오차는 거의 예측한 발의 오차 (발 L2 7.19 cm) 에서 온다. 발 미끄러짐 0.276 (후처리 없음) 은 Two-stage 0.281 과 비슷하고 발 전용 모델 자체 (0.191) 보다 나쁨. **(3) 학습 범위 밖**: 정답 발을 줘도 무너진다. trans 60 / 90 L2P 2.72 / 6.20 (후처리) vs Context 3.16 / 6.31, 출력 발 vs 준 발 10.8 / 30.4 cm (발을 따르지 못함). 예측한 발 조건은 범위 밖에서 Context 보다 나쁨 (60: 3.67, 90: 7.43). **(4) 참고 (last.pth, 500k; 최종 수치 아님)**: 정답 발 trans 5 / 15 / 30 L2P 0.122 / 0.356 / 0.659 (후처리) 로 짧은 구간이 좋아지지만 trans 45 는 후처리에서 1.60 으로 나빠짐 | `outputs/eval/feet_to_body/metrics.csv`, `outputs/eval/feet_to_body_last/` | 확인됨 |
| I8 | 2차 실험 (`experiments/feet_to_body_pred/`, 설정 `configs/feet_to_body_pred.yaml`): 학습·검증의 발 조건을 **고정한 발 전용 모델 (foot_only best, 454k) 의 예측** 으로 바꾼다 (`cond.source: foot_model`). transition 프레임만 예측 (위치 + 접촉 확률), context·target 은 정답, 제약 프레임에는 발 전용 모델의 출력이 들어간다. 그 밖의 설정·손실·seed 는 1차와 같다. 정답 발과 섞지 않는다 (100% 예측한 발) | 1차 모델은 준 발을 그대로 따라서 예측한 발의 오차가 전신으로 넘어간다 (I7). 학습 때부터 틀릴 수 있는 발을 주면 덜 믿는 법을 배울 수 있다. 사용자 결정 (2026-11-15: 발을 따로 예측하는 효과를 보이는 방향) | 결정 사항 |
| I9 | **주의: 발 전용 모델은 학습 클립에서 발을 더 잘 맞힌다.** 발 L2 (trans 5 / 15 / 30): train 6400 클립 표본 0.67 / 1.49 / 3.96 cm vs val 0.99 / 2.70 / 6.75 cm. 따라서 2차 학습 때 보는 발 오차는 평가 때의 약 60% 다 (학습·평가 입력 분포가 여전히 조금 다름). 또 `train.save_best_mean: true` 로 val 5·15·30 손실 평균이 최소인 시점을 `best_mean.pth` 로 따로 저장한다 (best.pth 규칙 = val30_loss 최소는 그대로; I6 의 짧은 구간 문제 비교용) | `foot_only.train_utils.validate` 를 train 표본과 val 에 실행 (2026-11-15) | 확인됨 / 결정 사항 |
| I10 | **2차 결과** (`experiments/feet_to_body_pred/`, 500k; best.pth = 152000, val30_loss 0.0835 / best_mean.pth = 492000, val 평균 loss 0.0576; 평가 `outputs/eval/feet_to_body_pred/`, `outputs/eval/feet_to_body_pred_mean/`). 예측한 발 조건 + 후처리 L2P (trans 5 / 15 / 30 / 45 / 60 / 90): 2차 best 0.164 / 0.470 / 0.942 / 1.858 / 3.496 / 7.378, 2차 best_mean 0.136 / 0.456 / 0.957 / 1.910 / 3.475 / 7.162, 1차 best 0.149 / 0.449 / 0.954 / 1.881 / 3.669 / 7.434, Two-stage 0.114 / 0.430 / 0.991 / 1.843 / 3.130 / 6.463, Context + 후처리 0.129 / 0.465 / 1.037 / 1.887 / 3.163 / 6.311. **예측한 발로 학습한 효과는 거의 없다** (trans 30 약 1%). trans 30 에서 출력 발은 준 발을 2.2 cm 이내로 따라가고 (후처리 없음; 1차 1.4 cm) 출력 발 오차 7.2 cm ≈ 준 발 오차 6.9 cm: 모델이 틀린 발을 고치지 못한다. Two-stage 보다 좋은 길이는 trans 30 뿐 (L2P −5%), 발 미끄러짐은 Two-stage 보다 좋지 않다 (trans 30: 0.324 vs 0.281). 2차 모델에 정답 발을 주면 trans 30 L2P 0.681 (1차 0.645) | 결과 | 전신 오차의 병목은 발 예측 정확도. 원인 후보 (확인 안 함): 발 오차가 클립마다 방향이 달라 모델이 고칠 단서가 없음, 학습 때 본 발 오차가 평가 때의 60% (I9) |
| I11 | **발 오차 민감도** (`feet_to_body/eval_foot_mix.py`, 학습 없음, `outputs/eval/feet_to_body_mix/`): 발 조건 = (1 − α) × 정답 발 + α × 예측한 발 (위치·접촉 모두, α = 0 / 0.25 / 0.5 / 0.75 / 1), 공식 2232 클립, 후처리 포함. 1차 모델 (정답 발 학습) 의 L2P — trans 30: 준 발 오차 0 / 1.7 / 3.5 / 5.2 / 6.9 cm → 0.645 / 0.678 / 0.749 / 0.844 / 0.954 (Two-stage 0.991). trans 15: 0 / 0.7 / 1.4 / 2.0 / 2.7 cm → 0.363 / 0.369 / 0.388 / 0.415 / 0.449 (Two-stage 0.430). trans 45: 0 / 3.7 / 7.3 / 11.0 / 14.7 cm → 1.156 / 1.264 / 1.440 / 1.650 / 1.881 (Two-stage 1.843). trans 5: 정답 발이어도 0.140 > Two-stage 0.114 (발이 아니라 몸 모델 쪽 한계). 2차 모델 (예측한 발 학습) 도 같은 모양 | 결과 | 발 오차가 줄면 L2P 가 거의 비례해서 준다. trans 30 에서 발 오차 6.9 → 5.2 cm (−25%) 면 Two-stage 보다 15% 좋고, trans 15 는 2.7 → 2.0 cm 이하여야 Two-stage 를 이긴다. **주의**: 섞어서 만든 오차는 지금 발 모델의 오차와 방향이 같고 크기만 작다. 더 좋은 발 모델의 오차가 이런 모양이라는 보장은 없다 |
| I12 | **발 전용 모델 v2** (`foot_v2/`, 설정 `configs/foot_v2.yaml`, `experiments/foot_v2/`): foot_only 와 모델·데이터·학습 설정이 같고 손실에 **발 속도 항**만 추가. L = L_pos + L_contact + w_vel·L_vel, L_vel = mean \|(p̂_t − p̂_{t−1}) − (p_t − p_{t−1})\| (cm/frame, t = t_ctx … target, 경계 포함), w_vel = 1.0. 기존 `foot_only/train_foot.py` 는 수정하지 않고 손실 함수·설정 읽기만 바꿔 끼워 실행 (`foot_v2/train_foot_v2.py`). val 은 기존 validate 그대로 → `val{t}_loss` = L_pos + L_contact 로 foot_only 와 바로 비교되고 best 규칙 (val30_loss 최소) 도 같다 | 결정 | 이유: foot_only 는 접촉 구간에서 발이 멈춰 있지 못함 (위치 판정 접촉 recall 발끝 0.41, H10). 논문 식 21 의 L_smooth 와 같은 생각. w_vel 은 조정해 보지 않은 값. 발 L2 가 줄어든다는 보장은 없다 (속도 항은 미끄러짐·접촉을 직접 겨냥). 접촉 라벨 정의는 그대로 |
| I13 | **발 → 몸 영상** (`feet_to_body/render_body.py`, 설정 `configs/viz/feet_to_body.yaml`, `outputs/videos/feet_to_body/<클립>/trans<길이>.mp4`): 2×2 전신 스켈레톤 = GT / Two-stage / 발 → 몸 (예측한 발, 2차 best) / 발 → 몸 (정답 발, 1차 best). 발 → 몸 출력은 후처리 포함. 회색 = GT 겹침, 초록 점 = 준 발. 클립·길이는 발 전용 영상과 같음 (walk3 / run1 / obstacles1, 30 / 90). 클립별 전신 위치 오차 (cm) Two-stage / 예측한 발 / 정답 발 — trans 30: walk3 2.8 / 3.0 / 2.2, run1 5.8 / 5.7 / 5.3, obstacles1 6.0 / 9.3 / 2.7. trans 90: walk3 31.7 / 46.3 / 44.9, run1 139.8 / 107.3 / 94.8, obstacles1 27.4 / 27.1 / 27.4 | 결과 | obstacles1 trans 30 은 발 전용 모델이 장애물 위 발을 낮게 예측한 클립 (H10) 이라 예측한 발 조건이 Two-stage 보다 나쁘고, 정답 발이면 가장 좋다. trans 90 은 정답 발을 줘도 따라가지 못한다 (I7) |
| I14 | **발 전용 모델 v2 결과** (`experiments/foot_v2/`, 500k, best.pth = iteration 424000, val30_loss 3.569 vs foot_only 3.525; 평가 `outputs/eval/foot_v2/`, `outputs/eval/feet_to_body_footv2/` (1차 몸 모델), `outputs/eval/feet_to_body_pred_footv2/` (2차 몸 모델)). 발 자체 (공식 2232 클립, foot_only → v2) — 발 L2 (cm) trans 5 / 15 / 30 / 45: 1.00 / 2.73 / 6.91 / 14.67 → 0.95 / 2.73 / 6.84 / 14.69, 발 미끄러짐: 0.102 / 0.110 / 0.191 / 0.334 → 0.095 / 0.106 / 0.178 / 0.294, 위치로 판정한 접촉 F1: 0.722 / 0.710 / 0.583 / 0.414 → 0.756 / 0.740 / 0.612 / 0.459, 접촉 출력 F1 은 그대로 (trans 30: 0.768). 학습 범위 밖 (60 / 90) 발 L2 는 조금 나빠짐 (25.1 / 50.0 → 26.3 / 53.0). v2 발을 조건으로 준 전신 (1차 몸 모델, 후처리 포함) L2P trans 5 / 15 / 30 / 45: 0.149 / 0.449 / 0.954 / 1.881 → 0.150 / 0.453 / 0.950 / 1.893, 전신 발 미끄러짐: 0.183 / 0.209 / 0.298 / 0.703 → 0.180 / 0.198 / 0.275 / 0.641 (Two-stage 0.140 / 0.179 / 0.281 / 0.555). 2차 몸 모델도 같은 경향 (trans 30 L2P 0.942 → 0.948) | 결과 | **발 속도 손실은 발 위치 정확도를 올리지 못했다** (trans 30 발 L2 −1%). 발 미끄러짐·위치 판정 접촉만 조금 좋아졌고 (−7%, F1 +0.03), 그만큼만 전신 발 미끄러짐이 줄었다 (trans 30 −8%, Two-stage 와 비슷해짐). 전신 L2P 는 그대로라 I11 의 목표 (발 오차 5 cm) 에는 다가가지 못함. 몸 모델을 v2 발로 다시 학습하지는 않았다 |


## J. 긴 transition 재학습 (MotionBricks 참고, 최종 `experiments/ctx_long_pp/`)

요청 (2026-11-20): MotionBricks 논문·코드를 읽고, **새 파일 없이** 현재 코드의 문제를 고쳐 재학습.
목표 (1) 긴 transition 에서도 정확한 예측, (2) 발 미끄러짐을 포함한 자세 무너짐이 없을 것.

참고한 것: MotionBricks (Wang et al., SIGGRAPH 2026 / TOG 45(4), arXiv 2604.24833, 코드 github.com/NVlabs/motionbricks).
공개 코드는 추론 전용 (ONNX/TensorRT) 이라 학습·손실 코드는 없다. 논문에서 가져온 생각:
(a) 학습 구간 길이를 넓게 (12–64 프레임) 학습하고, (b) 토크나이저에 "foot sliding and velocity losses" 를 쓰며,
(c) keyframe 을 0–10 개 무작위로 줘서 제약이 없는 경우도 학습한다. 가져오지 않은 것: VQ-VAE + masked token 생성 구조,
루트를 먼저 예측하는 2단계 구조, 정렬 없는 전역 좌표 표현 (모델 구조 전체를 바꾸는 일이라 "현재 코드 수정" 범위 밖).
MotionBricks 도 긴 동작은 한 번에 만들지 않고 짧은 생성을 이어 붙인다 (논문에 64 프레임보다 긴 in-betweening 실험 없음).

**진단 (ctx_base best, long 평가셋 2151 클립, `outputs/eval/ctx_base_v2_mean/`)**. 경계 점프·떨림·루트 속도는 J8 의 새 지표.

| trans | L2P 모델 / SLERP | 발 미끄러짐 (GT 0.08) | 경계 점프 (GT 0) | 떨림 (GT 0.75) | 루트 속도 (GT 3.4) |
|---|---|---|---|---|---|
| 30 | 1.04 / 2.34 | 0.48 | 1.4 | 0.82 | 3.32 |
| 90 | 6.31 / 7.46 | 1.45 | 10.5 | 1.54 | 2.91 |
| 150 | 12.48 / **12.26** | 1.29 | 25.1 | 2.29 | 2.76 |
| 300 | 21.80 / **20.23** | 0.48 | 75.2 | 1.93 | 1.90 |

찾은 문제 (코드 위치):
1. **학습 범위** (`configs/data/lafan1.yaml` max_trans 30, window 42): 30 프레임 넘는 길이는 모두 외삽 (F8). 위치 인코딩 MLP 가
   본 적 없는 거리 값을 받아 target 에 못 미치고, 150 프레임부터는 SLERP 보다 나쁘다.
2. **후처리** (`postprocess`, 식 23 = 상수 δ): 못 미친 거리를 양 경계에 반씩 나눠 순간이동 (trans 300 에서 프레임당 75 cm, F6).
3. **제약 프레임 샘플링** (`sample_transition`): 시도 횟수 = 0.1 × 길이 → 긴 transition 은 거의 항상 제약이 생긴다
   (trans 30: 제약 없는 배치 12.5%, trans 300: 0.5^30 ≈ 1e-9). 평가는 항상 제약 없음 → 길이 범위만 늘리면 학습·평가 조건이 달라진다.
4. **L_smooth** (`smooth_loss`, 식 18): 예측 속도 **크기** 를 0 쪽으로 당기는 L1 (총변동). 정답 속도와 비교하지 않아 덜 움직이는 쪽으로
   치우친다 (trans 60: 예측 1.61 vs 정답 1.77 cm/frame, trans 300 루트 속도 GT 의 56%).
5. **Context 에 발 관련 손실 없음** (논문 설계: 발은 Detail 의 일). 미끄러짐이 GT 의 6 배 (trans 30). Detail 은 학습 범위 안에서만 도움 (G15).
6. **위치 인코딩 입력 크기** (`layers.py`): 거리 (프레임) 를 그대로 MLP 에 넣는다. window 312 면 ±311 → 첫 Linear 출력이 수백이 되어
   어텐션 점수가 포화된다 (window 42 에서는 ±41).

| # | 내용 | 근거 | 상태 |
|---|---|---|---|
| J1 | 학습 transition 범위 **[5, 300]**, train·val window **312** (`--set data.max_trans=300 data.splits.train.window=312 data.splits.val.window=312`). `train_context.py --set` 이 `data.*` 키를 데이터 설정에 반영하도록 고침 (lafan1.yaml 자체는 그대로 → 다른 학습은 영향 없음). train 386,915 클립, val 541 클립 (subject5, offset 160, start 35) | 문제 1. 평가 길이 (5–300) 전체를 학습 범위 안으로. MotionBricks 도 넓은 길이 범위를 함께 학습 | 결정 사항 |
| J2 | 길이 분포 **log-uniform** (`train.trans_dist`): P(t) ∝ log((t+1)/t). [5, 300] 이면 5–30 이 45%, 30–90 이 27%, 90–300 이 29% | 균등이면 5–30 이 9% 뿐이라 짧은 길이 정확도가 떨어진다 | 결정 사항 |
| J3 | 제약 프레임: 배치의 50% 는 제약 없음 (`midway_none_p 0.5`), 시도 횟수 상한 3 (`midway_max 3`). 나머지는 기존과 같이 시도마다 확률 0.5 | 문제 3. 상한 3 = ctx_base 의 trans 30 과 같은 시도 수. MotionBricks 도 keyframe 0 개를 포함해 무작위 | 결정 사항 |
| J4 | 손실: L_smooth 끔 (`w_smooth 0`), **L_vel** (예측 속도 − 정답 속도, L1, [t_ctx−1, target] 경계 포함, `w_vel 0.02`) + **L_foot** (정답 접촉 라벨 × 발 4관절 속도 L1, 식 20 의 ĉ 자리에 정답 c, `w_foot 0.1`). 가중치는 ctx_base 출력에서 잰 크기 (trans 30: L_pos 3.26 cm, L_vel 0.70, L_foot 0.14 / GT 0.012) 로 각 항이 L_pos 항 (0.01 × 3.26) 과 같은 자리수가 되게 | 문제 4, 5. MotionBricks 의 "foot sliding and velocity losses". 정답 접촉은 학습 데이터에만 필요하고 추론에는 필요 없다 | 결정 사항 |
| J5 | 후처리 **ramp** (`postprocess(mode="ramp")`, `train.postprocess_mode`): δ_t = (1 − w_t) δ_s + w_t δ_e (w 0 → 1). 양 경계 어긋남이 각각 정확히 0, δ_s = δ_e 면 식 23 과 같다. ctx_base 에 ramp 만 적용해도 (`outputs/eval/ctx_base_v2_ramp_lock/`) 경계 점프 trans 90 / 150 / 300: 10.5 / 25.1 / 75.2 → **0.75** (= GT 떨림 수준), L2P 6.31 → 6.08 / 12.48 → 11.91 / 21.80 → 20.44. 단 trans 5 는 0.130 → 0.143 로 나빠짐 | 문제 2. 논문 식 23 은 상수 δ (공식 코드 근사 E17). 평가에는 학습 설정의 방식을 쓰고 `--post-mode` 로 바꿀 수 있음 | 결정 사항 (논문과 다름) |
| J6 | 위치 인코딩 거리 배율 **1/30 (초 단위)** (`model.pe_scale`, Keyframe PE 식 11 과 상대 위치 PE 식 12–13 모두). state_dict 는 그대로 (배율은 버퍼가 아닌 상수), 설정에 없으면 1.0 = 예전 체크포인트와 같은 동작 | 문제 6. 시험 학습 A vs B (아래 J10) 에서 모든 길이가 좋아짐 | 결정 사항 |
| J7 | best 기준 = val 7개 길이 (5, 15, 30, 60, 90, 150, 300) 손실의 평균 (`train.best_metric mean`). ctx_base 는 val30 손실 | 한 길이만 보면 다른 길이가 나빠진 체크포인트를 고를 수 있다 | 결정 사항 |
| J8 | 새 평가 지표 (`src/evaluation/metrics.py`, 논문에 없음): **경계 점프** = 두 경계 (마지막 context → 첫 transition, 마지막 transition → target) 에서 예측 속도와 정답 속도의 차이 (관절 평균 L2, cm/frame, GT = 0). **떨림** = transition 관절 가속도 크기 평균 (cm/frame², GT 와 비교). **루트 속도** = transition 루트 수평 속도 평균 (덜 움직여서 미끄러짐이 작아 보이는 경우 구별, F10). 학습 중 val 에도 발 미끄러짐 (F4 와 같은 식) 을 기록 | 목표 2 "자세 무너짐" 을 숫자로 보기 위함. MotionBricks 의 foot skate / jitter 지표와 같은 역할 | 결정 사항 |
| J9 | **발 고정 IK 후처리** (선택, 추론 때만; `src/evaluation/inference.py` `foot_lock`, `src/data/skeleton.py` `two_bone_ik`, `rotation_between`; 평가 방법 `model_lock` / `detail_lock`). 예측 발가락이 높이 < 3 cm 이고 수평 속도 < 4 cm/frame (J14 에서 8 로 바꿈) 이면 접촉 → 접촉 구간 동안 발가락 수평 위치 고정 (구간이 마지막 context / target 프레임에 닿으면 그 정답 위치, 아니면 구간 평균), 앞뒤 4 프레임 동안 비율 1 → 0. 발 전역 회전은 그대로, 발목 목표 = 발가락 목표 − (예측 발가락 − 예측 발목), 2-뼈 IK (무릎 평면 = 지금 무릎 방향) → UpLeg·Leg·Foot 로컬 회전만 바꿈 (루트·상체·뼈 길이 그대로). 임계값 근거: 정답 발가락 높이 3 cm 미만 57%, 그때 수평 속도 중앙값 0.03 / 95% 분위 3.8 cm/frame (Subject 1–4). ctx_base 에 적용: 발 미끄러짐 trans 30: 0.472 → 0.241 (Detail + 고정 0.125), trans 90: 1.42 → 1.13, L2P 변화 +0.4% | 논문 3.5.4: 예측 접촉과 IK 로 미끄러짐을 고치는 후처리를 선택적으로 할 수 있다고만 함. 학습 범위 밖처럼 모델 동작 자체가 틀리면 고정만으로는 부족 | 결정 사항 (선택 기능) |
| J9b | **발 고정 고침** (`lock_targets`): 정답 경계 프레임 (마지막 context / target) 에 고정하지 않은 접촉 구간도 transition 양 끝에서 비율 w 가 0 부터 올라가게 제한 (w_t ≤ (t − s + 1)/(blend + 1), w_t ≤ (e − t)/(blend + 1)). 고치기 전에는 transition 첫 프레임에서 시작하는 구간이 곧바로 구간 평균 위치로 옮겨져 다리가 한 프레임에 튀었다 (ctx_long 140k, trans 150, 속도 문턱 없음: 다리 관절 경계 점프 최대 44 cm/frame, 평균 경계 점프 1.72 → 고친 뒤 1.24; 기본 문턱 4 cm/frame: 0.97 → 0.81). 발 미끄러짐은 거의 같음 | 고정이 자세를 망가뜨리면 안 됨 (목표 2) | 확인됨 |
| J10 | **시험 학습** (각 40k 목표, batch 16 × accum 2, 3개 동시 약 180 ms/it; A·B 는 C 가 앞선 것을 확인하고 20k 에서 멈춤). A = J1–J3 + J7, B = A + J6, C = B + J4. val (541 클립, 후처리 mean) 20k: trans 30 gpos_l2 / 발 미끄러짐 A 10.81 / 1.90, B 9.71 / 1.53, **C 9.27 / 1.18**; trans 90: 37.35 / 1.68, 34.57 / 1.66, **34.44 / 1.35**; trans 300 gpos_l2: 132.7, 128.6, 128.8. 5k·10k·15k 에서도 같은 순서 → C 설정으로 본 학습 | `experiments/pilot_{a,b,c}/log.csv` | 확인됨 |
| J11 | **본 학습** `experiments/ctx_long/`: pilot_c 의 40k (last.pth, log.csv) 를 복사해 500k 까지 이어서 학습 (`--resume last`). 이어서부터 batch 32 × 1 (유효 배치는 같은 32, 업데이트마다 길이 1개), seed 1 (앞 40k 와 같은 길이·순서 반복 방지), 검증 후처리 ramp. 69–74 ms/it, VRAM 최대 3.4 GB. 학습 루프는 배치를 ctx + trans + 2 프레임으로 잘라 계산 (E1 과 같은 이유로 결과 동일) | scripts/README.md "2b" | 160k 에서 멈춤 (J12·J13 없는 비교 기준, J15) |
| J12 | **L_skate** (`losses.foot_skate_loss`, `loss.w_skate`): 예측 발가락 높이로 정한 가중치 w = clip(2 − 2^(h/3cm), 0, 1) (detach) × 발가락 수평 속도. 평가 지표 F4 와 같은 식이고 정답 접촉 라벨이 필요 없다 (예측 걸음 박자가 정답과 달라도 "낮은 발은 멈춰라"). 시험 (ctx_long 100k → 110k, batch 16 × 2): `ft_skate` (w_skate 0.1) val 발 미끄러짐 trans 90 / 150 / 300: 1.38 / 1.37 / 1.21 (ctx_long 110k) → **0.60 / 0.46 / 0.43**, gpos_l2 trans 30: 7.23 → 8.06 (+11%). `ft_foot05` (L_foot 가중치만 0.5) 는 0.92 / 0.76 / 0.64 로 덜 줄어듦. 진단: ft_skate 의 **후처리 전** 출력은 미끄러짐이 작지만 (trans 30: 0.37) ramp 후처리가 경계 어긋남을 transition 전체에 루트 이동으로 퍼뜨려 디딘 발을 미끄러뜨린다 (0.37 → 0.75). → J13 | 목표 2. MotionBricks 의 foot sliding loss | 결정 사항 |
| J13 | **후처리한 출력에서 학습 손실 계산** (`train.loss_on_postprocess`, `context_forward(post_mode=...)`): 학습·검증 손실을 평가와 같은 ramp 후처리 (J5) 를 거친 출력에서 계산. 후처리는 선형이라 gradient 가 그대로 흐르고, 첫·마지막 transition 프레임은 외삽값으로 고정되므로 모델은 경계를 직접 맞추는 대신 transition 의 모양을 배우며, 후처리가 퍼뜨리는 루트 이동 때문에 디딘 발이 미끄러지는 것도 L_foot / L_skate 가 본다. 기본 false (논문·공식 코드와 같음: 후처리는 추론 때만). 시험 `pp_skate` (ctx_long 140k → 150k, + L_skate 0.05, batch 16 × 2) vs 같은 시점 ctx_long 150k, val gpos_l2 / 발 미끄러짐: trans 15 3.27 / **0.327** vs 3.25 / 0.393, trans 30 7.27 / **0.593** vs 7.12 / 0.670, trans 90 30.08 / **0.999** vs 29.63 / 1.291, trans 150 **60.38 / 0.899** vs 62.23 / 1.254, trans 300 **125.3 / 0.696** vs 131.6 / 1.103 → 정확도는 ±2~5% 안, 미끄러짐 11–37% 감소. 함께 고친 것: 검증 손실도 같은 출력에서 계산 (고치기 전에는 후처리 없는 출력이라 pp 모델의 val 손실이 3 배로 보여 best.pth 가 저장되지 않았음), 손실 설정을 바꿔 이어서 학습할 때 `--reset-best` 로 best 기준을 새로 잡음 | 목표 2. "평가하는 출력을 학습한다" | 결정 사항 (논문과 다름) |
| J14 | 발 고정 기본 속도 문턱 **4 → 8 cm/frame** (`configs/eval/lengths.yaml` foot_lock, `foot_lock` 기본값). 정답 발가락은 낮을 때 (h < 3 cm) 95% 가 3.8 cm/frame 이하 → 낮은 발이 4–8 cm/frame 로 움직이면 정답에 거의 없는 끌림이라 고정, 8 보다 빠르면 낮게 휘두르는 발로 보고 두지 않는다. pp_skate 150k (J9b 적용) 후처리 출력 → 문턱 4 / 8 / 없음: 발 미끄러짐 trans 30 0.59 → 0.41 / 0.32 / 0.18, trans 90 1.03 → 0.75 / 0.38 / 0.16, trans 300 0.72 → 0.28 / 0.10 / 0.04 (GT 0.08); L2P 변화 trans 30 +2% / +6% / +11%, trans 90 +3% / +7% / +10%, trans 300 +1% / +2% / +2%; 경계 점프 trans 90 0.75 → 0.88 / 1.07 / 1.21. 문턱이 없으면 미끄러짐은 GT 수준이지만 정확도·경계 손해가 커서 8 로 정함 (`--set` 없이 lengths.yaml 에서 바꿀 수 있음). 같은 때 blend 4 → **2** 프레임: ctx_base official trans 5 L2P 후처리 0.1313 → 고정 blend 4 0.1490 (+13%) / blend 2 0.1347 (+2.6%), 발 미끄러짐 0.179 → 0.067 / 0.054; ctx_long_pp 165k long trans 90 L2P 4.717 → 4.704, 경계 점프 1.00 → 0.95, 미끄러짐 0.382 → 0.402 | 목표 2 와 목표 1 의 절충. 고정은 "틀릴 수 있는 확정" 이라 평균적인 예측보다 L2P 가 커진다 | 결정 사항 |
| J15 | **최종 학습** `experiments/ctx_long_pp/`: pp_skate 150k 에서 500k 까지 (J1–J8 + J12 w_skate 0.05 + J13, batch 32 × 1, seed 4, `--reset-best`). ctx_long 은 GPU 를 나눠 쓰면 둘 다 2 배 느려져서 160k 에서 멈춤. w_skate 0.1 시험 `pp_skate10` (150k → 160k, batch 16 × 2): long 평가셋 1/4, 후처리 / + 발 고정 (J14) L2P · 발 미끄러짐 — trans 30: ctx_long 160k 1.156 · 0.66 / 1.21 · 0.35, ctx_long_pp 165k 1.168 · 0.58 / 1.23 · 0.29, pp_skate10 1.203 · 0.57 / 1.28 · 0.32; trans 90: 4.24 · 1.25 / 4.52 · 0.54, 4.41 · 1.04 / 4.72 · 0.38, 4.54 · 0.85 / 4.79 · 0.32; trans 300: 17.19 · 1.06 / 17.50 · 0.15, 17.57 · 0.89 / 17.86 · 0.11, 17.37 · 0.70 / 17.61 · 0.09. 0.1 은 미끄러짐이 조금 더 줄지만 정확도 손해가 최대 8% 이고, 발 고정을 함께 쓰면 차이가 대부분 사라져 0.05 로 정함 | 목표 1·2 절충 | 끝남: 500k, `best.pth` = iteration 295000 (val 7개 길이 평균 손실 0.2854). 300k 이후 val 이 거의 그대로 |
| J16 | **최종 결과의 쓰는 법** [결정]: transition ≤ 30 프레임은 Two-stage (ctx_base + det_cont), ≥ 45 프레임은 ctx_long_pp + 발 고정 (`model_lock`). L2P 는 trans 45 부터, 발 미끄러짐 (둘 다 발 고정) 은 60 부터 ctx_long_pp 가 앞서고 (trans 45: 0.34 vs Two-stage + 발 고정 0.27), 30 이하는 ctx_base 쪽이 L2P 7–16% 좋다 (아래 표). ctx_long_pp 는 항상 ramp 후처리와 함께 쓴다 (후처리 없는 출력은 경계를 맞추지 않음, J13) | 한 모델로 짧은 길이까지 지키지 못함 (한계 1) | 결정 사항 |

**최종 결과 (2026-11-21, `ctx_long_pp/best.pth` = iteration 295000, `outputs/eval/ctx_long_pp/`)**.
long 평가셋 2151 클립 (모든 길이 같은 시작 프레임). 비교: ctx_base = `outputs/eval/ctx_base_v3_mean_lock/` (식 23 후처리),
ctx_base + ramp = `ctx_base_v3_ramp_lock/`, Two-stage = ctx_base + det_cont, 발 고정 = J9·J9b·J14 (높이 3 cm, 속도 8 cm/frame, blend 2).

L2P (낮을수록 좋음, 굵게 = 그 길이에서 가장 좋음):

| trans (초) | ctx_base | ctx_base + ramp | Two-stage | **ctx_long_pp** | ctx_long_pp + 발 고정 | SLERP |
|---|---|---|---|---|---|---|
| 5 (0.17) | 0.130 | 0.143 | **0.114** | 0.150 | 0.155 | 0.376 |
| 15 (0.5) | 0.469 | 0.448 | **0.433** | 0.524 | 0.532 | 1.261 |
| 30 (1) | 1.044 | 1.019 | **0.998** | 1.114 | 1.156 | 2.339 |
| 45 (1.5) | 1.903 | 1.871 | 1.858 | **1.742** | 1.865 | 3.484 |
| 60 (2) | 3.163 | 3.102 | 3.130 | **2.482** | 2.653 | 4.790 |
| 90 (3) | 6.311 | 6.076 | 6.463 | **4.222** | 4.480 | 7.457 |
| 150 (5) | 12.48 | 11.91 | 13.11 | **8.407** | 8.705 | 12.26 |
| 300 (10) | 21.80 | 20.44 | 23.34 | **17.75** | 18.00 | 20.23 |

공식 벤치마크 (2232 클립) L2P ctx_long_pp: 5 → 0.1489, 15 → 0.5197, 30 → 1.1060, 45 → 1.7271
(ctx_base 0.1289 / 0.4650 / 1.0368 / 1.8874, README Context 0.1288 / 0.4623 / 1.0354 / 1.9439). L2Q·NPSS 도 같은 경향
(long trans 300 NPSS: ctx_base 29.0, ctx_long_pp 22.7, SLERP 23.6).

자세 무너짐 지표 (long 평가셋):

| trans | 발 미끄러짐 ctx_base / Two-stage / ctx_long_pp / + 발 고정 (GT 0.08) | 경계 점프 ctx_base / ctx_long_pp / + 발 고정 (GT 0) | 떨림 ctx_base / ctx_long_pp / + 발 고정 (GT 0.75) | 루트 속도 ctx_base / ctx_long_pp (GT 3.4) |
|---|---|---|---|---|
| 30 | 0.48 / 0.28 / 0.50 / 0.27 | 1.37 / 0.75 / 0.80 | 0.82 / 0.73 / 0.82 | 3.32 / 3.31 |
| 60 | 1.26 / 0.90 / 0.76 / 0.37 | 3.49 / 0.75 / 0.86 | 0.95 / 0.56 / 0.71 | 3.04 / 3.17 |
| 90 | 1.44 / 1.16 / 0.85 / 0.33 | 10.5 / 0.75 / 0.93 | 1.54 / 0.44 / 0.61 | 2.91 / 2.99 |
| 150 | 1.29 / 1.11 / 0.85 / 0.22 | 25.1 / 0.76 / 0.98 | 2.29 / 0.31 / 0.47 | 2.76 / 2.65 |
| 300 | 0.48 / 0.57 / 0.76 / 0.10 | 75.2 / 0.75 / 1.02 | 1.93 / 0.19 / 0.31 | 1.90 / 2.18 |

- 목표 1 (긴 길이 정확도): trans 60–300 에서 L2P −19 ~ −33% (ctx_base 대비). 후처리만 ramp 로 바꾼 것 (ctx_base + ramp) 보다도
  90 / 150 / 300 에서 −31 / −29 / −13% → 재학습의 몫. ctx_base 는 150 부터 SLERP 보다 나빴지만 ctx_long_pp 는 모든 길이에서 SLERP 보다 좋다.
- 목표 2 (자세 무너짐): 경계 순간이동이 없어짐 (trans 300: 75 → 0.75 cm/frame, 발 고정 포함 1.0). 긴 길이의 떨림 폭주 (GT 의 2–3 배) 가 없어짐.
  발 미끄러짐은 발 고정까지 쓰면 trans 60–300 에서 −71 ~ −83% (0.10–0.37). trans 300 은 GT 수준에 가깝다 (0.10 vs 0.08).
  ctx_base 의 trans 300 미끄러짐 0.48 이 작아 보이는 것은 거의 움직이지 않기 때문 (루트 속도 1.90, 이동은 경계 점프로 몰림).
- 한계 1 (짧은 길이): trans ≤ 30 은 ctx_base 보다 L2P 7–16% 나쁘고 (5 / 15 / 30: +16 / +12 / +7%) (학습의 45% 만 5–30, ctx_base 는 100%), 발 미끄러짐도
  Two-stage + 발 고정 (trans 30: 0.11) 보다 크다 (0.27) → J16 처럼 길이로 나눠 쓴다.
- 한계 2 (긴 길이의 "평균 동작"): trans 150–300 의 떨림이 GT 보다 작고 (0.19–0.31 vs 0.75) 루트 속도가 GT 의 64–78%.
  결정적인 L1 회귀라 여러 미래가 가능할 때 평균 (느리고 매끈한 동작) 을 낸다. 흔들림·순간이동은 없지만 10 초 동작은 실제보다 밋밋하다.
  고치려면 생성 모델 (MotionBricks 의 VQ + masked token 등) 이나 중간 keyframe 이 필요 (모델 구조 변경, 이번 범위 밖).
- 한계 3: 발 고정 없이는 trans ≥ 30 미끄러짐이 GT 의 6–11 배. 발 고정은 L2P 를 1–7% 올린다 (J14 의 절충). 문턱을 없애면 미끄러짐은 더 줄지만 L2P 손해가 크다.
- 학습: val 이 300k 근처부터 거의 그대로 (best 295k, 500k last 의 val 평균 손실도 비슷) → 같은 설정으로 더 학습해도 큰 이득은 없을 것.

## K. 발 → 몸 연구 보강 (학회 투고 준비, 브랜치 `feat/reinforce`, 코드 `reinforce/`)

요청 (2026-12-21): 주장 "발을 먼저 예측하고 그 발을 조건으로 전신을 채우면, 학습 범위 (trans ≤ 30) 안에서
Two-stage 보다 정확하고 발 미끄러짐이 적다" 를 공식 Two-stage 와 공정하게 비교해 검증한다. 결과가 주장과 반대여도 그대로 보고한다.
K1–K9 는 **A 단계 결과를 보기 전에** 정했다 (2026-12-21). 결과는 `docs/reinforce_report.md` 에 적는다.

| 번호 | 내용 | 근거 | 상태 |
|---|---|---|---|
| K1 | **비교 방법과 체크포인트 (고정)**. `off_two_stage` = 공식 Context (it 181000, 후처리 식 23) → 공식 Detail (it 1430000, Detail 출력 후처리 없음) = README Detail 조건. `off_ctx_post` = 공식 Context + 후처리. `two_stage` = ctx_base/best (338000) → det_cont/best (978000), Detail 후처리 없음. `ctx_post` = ctx_base/best + 후처리. **`f2b_pred_post` (주장의 주 방법)** = feet_to_body_pred/best (152000) + foot_only/best (454000) 가 예측한 발, 후처리 있음 (지금까지 보고한 0.942 의 조건). `f2b_pred` = 같은 것 후처리 없음. `f2b_gt` = feet_to_body/best (164000) + 정답 발, 후처리 없음 (상한, 0.650 의 조건). `interp` = SLERP. 발만 있는 방법 (발 지표만): `foot_only` (foot_only/best), `foot_g22` (foot_g22/best, 410000) | 지금까지 주장에 쓴 숫자의 조건을 그대로 둔다. 체크포인트는 모두 각 run 의 best (val 기준) 이며 벤치마크를 보고 고르지 않는다 | 결정 |
| K2 | **길이·평가셋**. official (공식 벤치마크 2232 클립): 5, 15, 30, **40**, 45. long (Subject 5, window 312, offset 40, 2151 클립): 60, 90. 40 은 교수님 요청 (빈 구간 40 프레임) 때문에 넣었다 | F5 의 두 평가셋 그대로. window 65 는 trans ≤ 53 까지 담는다 | 결정 |
| K3 | **공식 기준선 내보내기**. 공식 clone 의 `ext/reinforce_export.py` (env inbetween, GPU, **TF32 끔**) 가 원본 `eval_on_dataset` 루프 본문을 그대로 따른다: 클립 자르기 (ctx + trans + 2) → `to_start_centered_data` → `context_model.evaluate(post_process=True)` / `detail_model.evaluate(post_process=False)` (Detail 은 원본과 같이 detail 설정의 통계를 Context 에도 씀). 클립은 내 데이터셋 순서의 [BVH 이름, 절대 시작 프레임] 목록으로 준다. 저장: 프레임 [ctx−1, tgt] 의 루트 위치 (N, t+2, 3) + 로컬 회전 행렬 (N, t+2, 22, 3, 3), float32, npz. 내 저장소는 `allow_pickle=False` 로 읽어 내 정답 창의 transition 프레임만 바꾼다. **합격 조건** (못 맞추면 멈춤): (a) 경계 프레임 (ctx−1, tgt) 이 내 정답과 같다 (루트 < 1e-3 cm, 회전 < 1e-4), (b) 내 지표 코드로 잰 `off_two_stage` / `off_ctx_post` 의 L2P·L2Q·NPSS 가 trans 5/15/30/45 에서 README 와 4 자리까지 같다 | G20 (TF32 끄면 README 4 자리 재현), CLAUDE.md 공식 코드 예외 규칙 (원본 파일 수정 금지, 숫자만 가져옴) | 결정 |
| K4 | **발 오차 분해** (A2). e_j(t) = p̂_j − p_j, 발 4 관절 [LeftFoot, LeftToe, RightFoot, RightToe], 정렬 좌표 cm, transition 프레임. (a) 전체 위치: 루트 기준 ‖XZ(r̂ − r)‖ (루트가 있는 방법만) 과 **발 중심 기준** ‖ē_xz‖, ē = 4 관절 평균 오차 (발만 있는 방법도 계산 가능 → 모든 방법 공통 기준). (b) 상대 위치: ‖XZ(e_j) − XZ(e_root)‖, ‖XZ(e_j) − ē_xz‖. (c) 높이 \|e_y\|. 축은 돌리지 않는다 (평행이동만 뺌). 발 중심 분해는 제곱 평균에서 정확히 나뉜다: mean_j ‖e_xz,j‖² = ‖ē_xz‖² + mean_j ‖e_xz,j − ē_xz‖² → 발 MSE 를 (전체 위치 / 상대 / 높이) 몫으로 보고한다. 접촉 / 비접촉 = 데이터셋 정답 라벨 (관절·프레임별, H4). transition 안 위치: k ∈ [0, t), 구간 = ⌊3k/t⌋ (앞/중간/끝) | 발 전용 모델은 루트를 내지 않으므로 루트 기준 분해를 할 수 없다. 발 중심은 같은 정보를 발만으로 정의한 대용이다 | 결정 |
| K5 | **B 단계 후보 순서 규칙** (결과 전 고정). trans 30 의 foot_only 발 MSE 몫으로 정한다. 전체 위치 몫 ≥ 50 % → "루트 궤적과 발 함께 / 루트 기준 예측" 먼저. 상대 몫 ≥ 50 % → "발 전용 Detail" 먼저. 둘 다 50 % 미만이면 큰 쪽 먼저. 접촉 프레임이 발 SSE (제곱합) 의 50 % 이상이면 "예측 접촉으로 발 고정 (J9)" 을 둘째로 올린다. "몸 모델 노이즈 학습" 은 I11 (발 오차에 거의 선형) 이라 발 오차가 그대로면 이득이 작다고 보고 마지막에 둔다. 단 A6 에서 몸 모델 쪽 결함이 확인되면 그 수정이 먼저다 (발 개선과 독립) | I11 (L2P 가 발 오차에 거의 선형), 요청의 B 단계 후보 | 결정 |
| K6 | **동작 종류** (A3). 분류 = BVH 이름 앞쪽 영문자 (`foot_only.evaluate.motion_name`, 예 `pushAndStumble1_subject5` → pushAndStumble). 클립 수를 같이 적는다 | H 절 동작별 평가와 같은 규칙 | 결정 |
| K7 | **신뢰도** (A4). 클립별 paired 차이 d_i = m_i(f2b_pred_post) − m_i(기준선), 기준선 = off_two_stage, two_stage, ctx_post, off_ctx_post. 10,000 번 클립 복원추출, 평균 차이의 percentile 95 % CI, seed 0. 지표: L2P, L2Q, 발 L2, 발 미끄러짐 (F4), 미끄러짐 비율 (K8), NPSS (뽑은 클립으로 가중합을 다시 계산). "좋다" = CI 상한 < 0. **보조**: 클립 창이 겹치고 (offset 40 < window 65) 같은 BVH 안 클립은 독립이 아니므로, BVH 파일 단위 cluster bootstrap (10,000 회) CI 도 같이 낸다. 요청대로 판정은 클립 단위로 하되, 파일 단위와 다르면 표에 표시한다. 다중 비교 보정은 하지 않는다 (표에 적음) | 요청 A4 | 결정 |
| K8 | **표준 발 미끄러짐 비율** (A5, GMD/CondMDI). 원본 정의 (`data_loaders/humanml/utils/metrics.py` `calculate_skating_ratio`, GMD 와 CondMDI 가 같은 코드, main 브랜치 2026-12-21 확인): HumanML3D (20 fps, m, 바닥 y = 0), 관절 10/11 (SMPL foot = 발볼), 인접 두 프레임 모두 높이 < 0.05, 수평 속도 > 0.5 (×fps 로 초당) 이고 5 프레임 중심 이동평균 (`uniform_filter1d`, zero padding) 도 > 0.5, 좌우 OR, 비율 = 미끄러진 프레임 쌍 / 프레임 쌍 수. 0.5 m/s × 1/20 s = 2.5 cm/프레임 (논문 문구). **LaFAN1 30 fps 적용**: 관절 LeftToe/RightToe (발볼, SMPL foot 과 같은 위치), 높이 < 5 cm, **물리 속도를 유지**해 50 cm/s = 1.667 cm/프레임, 이동평균 0.25 s → 7 프레임 (가장 가까운 홀수, 중심). 속도와 이동평균은 창 전체 (context + transition + target + 1) 에서 계산하고, 끝 프레임이 transition [s, e) 인 프레임 쌍만 센다 (F4 와 같은 프레임). 민감도 열: 원래 문구대로 2.5 cm/프레임, 창 5 프레임. F4 지표는 그대로 둔다 | GMD 코드: fps = 20.0, thresh_vel = 0.50 (주석 "20 cm/s" 는 값과 맞지 않음), thresh_height = 0.05, avg_window = 5 | 결정 |
| K9 | **짧은 구간 이상 진단 설계** (A6, 학습 없음). 코드를 읽고 세운 가설 (결과 전): 발 → 몸 학습은 window 42 전체를 쓰고 (`train_body.py`: `sample_transition` 뒤 자르지 않음) 평가는 ctx + t + 2 로 자른다. `attend_all` 이라 학습 때는 target 뒤 31 − t 프레임의 **정답 발** (몸 입력은 0, m = 0) 을 key 로 볼 수 있고, 평가 때는 1 프레임만 본다 → 불일치는 t = 5 에서 26 프레임으로 가장 크고 t = 30 에서 0. 확인 (정답 발 모델, official 2232 클립, t = 5/15/30): (i) 평가 창을 학습처럼 42 로 (target 뒤 정답 발 = 미래 정보라 진단용), (ii) 창 42, target 뒤 발 조건을 target 프레임 값으로 고정 (미래 정보 없음, 공정), (iii) 창 ctx + t + 2, target+1 프레임 발도 target 값으로 고정 (target 뒤 정보 완전 제거), 각각 후처리 ± . 그리고 (iv) transition 안 프레임별 오차 곡선 (경계 vs 중간), (v) best (164000) vs last (500000), (vi) log.csv 의 val5/val30 손실 곡선 (feet_to_body vs ctx_base). (i) 이 Context 보다 좋아지면 가설 지지 | `feet_to_body/train_body.py`, `feet_to_body/train_utils.validate` (L = ctx + t + 2), `src/training/context_inputs.build_context_input` (target 뒤 몸 입력 = 0) | 가설 → 지지 (K12) |
| K10 | **A 단계 결과: 주장 검증** (K1–K9 고정 뒤 측정, 2026-12-21). 공식 Two-stage export 는 K3 합격: 경계 오차 root ≤ 2.4e-4 cm, 회전 ≤ 3.6e-7, 공식 방법 L2P · L2Q · NPSS 가 README 와 24 값 모두 4 자리까지 같음. 주 방법 `f2b_pred_post` 는 **모든 길이에서 공식 Two-stage 보다 L2P 가 나쁨** (trans 30: 0.9421 vs 0.8948, +5.3 %, 클립 CI [+0.038, +0.057]). 학습 범위 안에서 공식보다 나은 것은 미끄러짐 비율 (K8) 의 trans 5 · 15 뿐. 내 Two-stage 대비 trans 30 · 40 의 L2P (−4.9 %, −2.2 %) 와 발 L2 는 좋고, 미끄러짐 (F4) 은 모든 길이에서 나쁨. 정답 발 상한은 trans 30 에서 0.6504 | `outputs/reinforce/tables/{tables.md, main.csv, bootstrap.csv, readme_check.csv}`, `docs/reinforce_report.md` | 결과 |
| K11 | **A 단계 결과: 발 오차 분해** (K4). trans 30 의 foot_only 발 MSE 몫: 발 중심 38 % / 상대 48 % / 높이 13 %. 정답 접촉 프레임 SSE 몫 8 % (접촉 L2 2.72 vs 비접촉 8.76 cm). 앞 / 중간 / 끝 4.15 / 9.81 / 6.75 cm. 루트 기준으로 보면 루트 수평 2.6–3.1 cm, 루트 기준 상대 6.3–6.9 cm (몸이 있는 방법). 발 중심 몫은 길이와 함께 커짐 (90: 79 %). 발 전용 발 6.91 cm 는 공식 Two-stage 의 발 7.23 cm 보다 4 % 만 정확. 몸 모델 출력 발은 7.39 cm 로 주어진 발보다 나빠짐. **K5 규칙 적용**: 상대 48 % > 중심 38 % (둘 다 50 % 미만) → 발 전용 Detail 이 먼저. 접촉 몫 8 % < 50 % → 발 고정은 올리지 않음. K12 의 몸 모델 결함이 맨 앞 | `outputs/reinforce/tables/decomp.csv`, `outputs/reinforce/perclip/*_decomp.json` | 결과 |
| K12 | **A 단계 결과: trans 5 이상 현상** (K9). K9 가설 지지. 정답 발 trans 5 L2P: 평가 창 0.3604 (후처리 0.1399), 창 42 + target 뒤 발 고정 0.1460 (0.1145). Context 는 0.1655 (0.1289). 미래 발을 지운 효과는 작음 (0.1404 → 0.1460). 평가 창에서 target+1 발을 지워도 같음 (0.3589). 원인 = **학습 창 42 vs 평가 창 ctx + t + 2 의 길이 불일치** (`attend_all`). 평가 창에서는 프레임별 오차가 2.5–2.8 cm 로 거의 일정 (Context 0.7–1.2). 이 상수 어긋남을 후처리가 지워서 가려 왔음. 주 방법도 창 42 로 0.1638 → 0.1265 (5), 0.4699 → 0.4300 (15). trans 30 은 창이 같아 변화 없음. val5 위치 오차 (후처리 없음) 는 best 164k 에서 2.64, 500k 에서 1.34 cm (best 선택 = val30 이라 이름). **이 창 채우기는 결과를 본 뒤의 방법이므로 B 단계에서 평가 규칙으로 따로 정하기 전에는 주 결과에 쓰지 않는다** | `outputs/reinforce/diag_short/{variants, profile, val_curves}.csv`, `reinforce/diag_short.py` | 결과 |
| K13 | **A 단계 결과: 동작별 · 미끄러짐 비율** (K6, K8). trans 30 에서 `f2b_pred_post` 는 10 종 모두에서 공식 Two-stage 보다 L2P 가 나쁨 (walk +0.8 % … dance +10.6 %). 정답 발 이득은 jumps · fight · run 에서 가장 큼. LaFAN1 정답의 미끄러짐 비율 (50 cm/s, 7 프레임) 은 13.5–14.3 % 이므로 다른 논문 수치와 비교할 때 GT 값을 같이 적는다. 2.5 cm/프레임 민감도에서도 주 방법과 두 Two-stage 의 순서는 trans 5–60 에서 같음 | `outputs/reinforce/tables/category.csv`, `main.csv` | 결과 |
| K14 | **B1: 발 → 몸 평가 창 규칙 `train_hold`** (2026-12-21, B 단계 첫 결정). **결과를 본 뒤 정한 규칙이다**: A6 진단에서 trans 5 / 15 / 30 의 값 (`train42_hold`) 을 이미 봤다. 발 → 몸 방법 (`f2b_pred`, `f2b_pred_post`, `f2b_gt`) 에만 적용한다. (1) 몸 모델 입력 창을 몸 run 의 학습 창 (`config.yaml` 의 `data.splits.train.window` = 42) 까지 늘린다 (평가 창 L = ctx + t + 2 < 42 일 때). 늘린 프레임의 전신 입력은 m_in = 0 이라 0 이 된다 (정답을 쓰지 않음; 코드는 마지막 프레임을 복사해 채움). (2) 발 조건은 target 뒤 프레임 (target+1 포함) 을 모두 target 프레임 값으로 고정한다 (target 뒤 정보 없음). (3) 출력은 앞 L 프레임만 잘라 쓰고, 후처리는 기존과 같이 평가 창 (target+1 정답까지) 으로 한다. L ≥ 42 (trans ≥ 30) 이면 창은 그대로이고 (2) 만 적용된다: trans 30 은 0.9421 → 0.9454 로 주장에 불리한 쪽으로 바뀐다. 다른 방법은 바뀌지 않는다: Context·Two-stage·공식은 key mask 로 target 뒤를 보지 않고, 발 전용 모델도 key mask 라 창 길이와 무관하다. 코드 기본값 = `eval` (A 단계와 같음). **B 단계부터 발 → 몸 의 주 결과는 `train_hold` 로 보고하고, A 단계 값 (`eval`) 도 함께 적는다.** 결과 폴더는 `outputs/reinforce/b1_train_hold/` (A 단계 결과는 덮어쓰지 않음). 확인: A6 의 `train42_hold` 값과 같아야 한다 (같은 계산, 부동소수 차이만) | K9, K12, `reinforce/common.py` (`body_window`) | 결정 (사후) |
| K15 | **B2: 발 전용 Detail (`foot_detail/`) 설계** (2026-12-21, 학습 결과 전에 고정). 질문: 발 전용 모델 위에 Detail 단계 (논문 3.4 와 같은 구조) 를 얹으면 trans 30 발 L2 가 6.91 → 5.2 cm 이하가 되는가. **1 단계** = `experiments/foot_only/best.pth` (454000), 고정. **2 단계** = `DetailTransformer` (`src/models/detail_transformer.py` 그대로, Keyframe PE 없음). 입력 = [전신 135 (아는 프레임만, Context 입력과 같은 방식) \| 발 조건 16 = 발 위치 12 (정규화) + 접촉 4 \| m_in 1] = 152 (발 → 몸 모델과 같은 배치, `feet_to_body.data.build_body_input`). 발 조건: 아는 프레임 = 정답, transition = 1 단계 예측 (접촉은 확률), 제약 (midway) 프레임 = 정답 (`build_detail_input` 과 같은 규칙). 출력 = 발 위치 12 (정규화 공간의 절대값, 잔차 아님: 논문 Detail 과 같음) + 접촉 로짓 4, transition 만 교체. 마스크 = `detail_key_mask` (target 까지 모든 프레임; target 뒤는 key 에서 가림 → K12 의 창 길이 문제가 없음). **손실** = foot_only 와 같음 (H7: 발 위치 L1 (cm) + 접촉 BCE, 가중치 1 / 1, transition 프레임만). 바뀌는 것이 2 단계뿐이라 차이를 그 탓으로 돌릴 수 있다. **학습** = det_base 설정 (6 층, d_model 512, batch 32, Noam base_lr 0.025 / warmup 8000, 500k, 제약 프레임 (0.1, 0.5), train window 42, trans 5–30, seed 0, fp32). best = `val30_loss` 최소 (H6 과 같음). 시험 학습 run = `fdet_smoke`, 본 학습 run = `foot_det` (승인 뒤). **평가** (본 학습 뒤): reinforce 평가에 `foot_det` (발) 과 `f2b_fdet_post` (feet_to_body_pred 몸 모델을 재학습 없이, foot_det 의 발을 조건으로, K14 창 규칙 + 후처리) 를 더하고 A 단계와 같은 표와 bootstrap 을 만든다. **판정** (공식 벤치마크 trans 30 발 L2): 5.2 cm 이하 = 목표 달성, 6.06 cm 미만 = 공식 Two-stage 와 비길 수준 (I11 보간), 6.06 cm 이상 = 실패. 주장 판정은 `f2b_fdet_post` 의 L2P vs `off_two_stage` 클립 CI (K7). **고르지 않은 안**: 2 단계 입력에 ctx_base 의 전신 예측도 넣기 (같은 아는 프레임에서 나온 정보이고 의존 모델이 늘어남), 발 속도·미끄러짐 손실 추가 (foot_v2 에서 효과가 작았음, I14) | K5, K11, H6, H7, G2, I11 | 설계 (결과 K19) |
| K16 | **B1 결과** (K14 규칙, 2026-12-21). 발 → 몸 값이 A6 `train42_hold` 와 4 자리까지 같음 (같은 계산 확인). 다른 방법 값은 A 단계와 같음. `f2b_pred_post` L2P (5 / 15 / 30 / 40 / 45 / 60 / 90) = 0.1265 / 0.4300 / 0.9454 / 1.4909 / 1.8647 / 3.5039 / 7.3813 (A 단계 0.1638 / 0.4699 / 0.9421 / …). 공식 Two-stage 대비 여전히 모든 길이에서 나쁨 (5: +20.6 %, 15: +9.0 %, 30: +5.6 %, 클립 CI 모두 0 위). 내 Two-stage 대비 trans 15 는 비김 (−0.1 %, CI [−0.0047, +0.0042]), trans 5 는 +11.4 % 나쁨, 30 · 40 은 좋음 (−4.6 %, −1.9 %). Context + 후처리 대비 trans 5 도 좋아짐 (−1.9 %). 정답 발 (후처리 없음) trans 5 = 0.1460 < Context (후처리 없음) 0.1655. 미끄러짐 비율 trans 15 는 16.15 → 18.77 % 로 나빠져 공식 (17.86) 보다 나쁨 → 공식보다 좋은 칸은 비율 trans 5 하나만 남음 | `outputs/reinforce/b1_train_hold/tables/{tables.md, bootstrap.csv}`, `docs/reinforce_report.md` B1 | 결과 |
| K17 | **B2 시험 학습** (K15 설계 그대로, 2026-12-21). `experiments/fdet_smoke`: 2000 iteration 뒤 `--resume last` 로 3000 까지 (이어서 학습 확인). 31 ms/it, VRAM 최대 535 MB, 검증 한 번 약 1 초. 1 단계 확인: val trans 30 발 L2 6.7453 cm = 발 전용 모델 학습 기록 (H9). 2 단계 val trans 30 발 L2 = 9.57 (2k) / 9.50 (3k) cm 로 아직 1 단계보다 나쁨 (warmup 8000 전; det_base 도 2k 에서 12.46 vs Context 6.36, 100k 에서 6.41). 본 학습 예상 약 4.5 시간 (500k × 31 ms + 검증). **위험**: det_base 는 500k 끝에서 자기 Context 대비 val30 위치 오차 −2.5 % (6.36 → 6.20) 만 줄였다. 같은 구조라 발 전용 Detail 의 이득도 작을 수 있다. 목표 5.2 cm 는 1 단계 대비 −23 % | `experiments/fdet_smoke/{log.csv, config.yaml}`, `experiments/det_base/log.csv` | 시험 학습 (본 학습은 K18) |
| K18 | **B2 본 학습 시작 + 평가 구현** (2026-12-22, 결과 보기 전에 고정). 본 학습 `experiments/foot_det` (K15 설정 그대로, 승인 후 2026-12-22 07:47 시작, 30 ms/it, VRAM 약 1 GB, log `foot_det.out` 커밋 안 함). **평가 구현**: `foot_detail/evaluate.py` (`load_foot_detail_run`: config.stage = foot_detail, 학습 때의 1 단계 경로·iteration 이 평가의 `ckpts.foot` 와 같아야 하고 발 정규화 통계가 같아야 함, 아니면 에러; `foot_detail_cond`: 학습 함수 `stage1_condition` → `foot_detail_forward` 그대로, 발 조건 = [정규화 발 위치 \| 접촉 확률]). `eval_all.py --body-window train_hold --foot-det` → `outputs/reinforce/b2_foot_det/` (K14 규칙을 함께 써야 하며, 아니면 에러). 다른 방법도 모두 같은 실행에서 다시 계산 (B1 과 같은 값이어야 함). 평가 창 (ctx + trans + 2) 에서 두 단계 모두 key mask 라 창 길이와 무관 (테스트). **bootstrap 쌍 추가** (`reinforce.yaml b2.bootstrap`, 같은 복원추출 표본): `f2b_fdet_post` vs [off_two_stage, two_stage, ctx_post, off_ctx_post, f2b_pred_post] (전 지표; f2b_pred_post 와의 차이 = 발 전용 Detail 의 효과), `foot_det` vs [off_two_stage, two_stage, foot_only, f2b_pred_post] (발 L2·F4·미끄러짐 비율만; foot_only 와의 차이 = 2 단계의 효과). 기존 쌍 (f2b_pred_post) 의 값은 바뀌지 않음. **구현 확인** (`fdet_smoke` 3000 iteration 체크포인트, official trans 30, CPU, outputs 에 쓰지 않음): 기존 방법의 데이터셋 평균이 B1 결과와 2e-6 이내 (foot_only 미끄러짐 비율만 1.5e-5, 한 클립 한 프레임), 기존 bootstrap 판정 24 행 모두 같음; 평가 경로와 학습 쪽 배치 준비 (`prepare_foot_batch`) 의 foot_det 발 L2 가 같음 (9.5615 cm, 시험 학습이라 값 자체는 의미 없음). `pytest` 152 passed, 4 skipped | K14, K15, K17, `foot_detail/evaluate.py`, `tests/test_foot_detail.py` | 완료 (결과 K19) |
| K19 | **B2 결과** (2026-12-22). 학습 500k 완료 (07:47–11:58), `best.pth` = 376000 (`val30_loss` 최소). val trans 30 발 L2: 2 단계 6.729 vs 같은 배치의 1 단계 6.745 cm (−0.2 %); 곡선 4k 8.11 → 20k 6.98 → 100k 6.76 → 이후 6.72–6.76 에서 멈춤 (최소 6.715 @ 418k). 학습 데이터 손실도 거의 같음 (마지막 50k 평균 위치 0.700 vs foot_only 0.717 cm, 접촉 BCE 0.136 vs 0.152) → 과적합이 아니라 학습 데이터에서도 개선이 없음. **공식 벤치마크** (K14 창 규칙, `outputs/reinforce/b2_foot_det/`): `foot_det` 발 L2 (5 / 15 / 30 / 40 / 45 / 60 / 90) = 1.000 / 2.713 / **6.894** / 11.686 / 14.650 / 25.19 / 51.00 cm (foot_only 1.001 / 2.725 / 6.907 / 11.709 / 14.668 / 25.06 / 50.04; 공식 Two-stage 0.909 / 2.991 / 7.227 / 11.933 / 14.924 / 25.71 / 51.99). trans 30 vs foot_only −0.2 % (클립 CI [−0.024, −0.003], 파일 단위 불명). F4 미끄러짐은 1 단계보다 나쁨 (trans 5–45 +11–18 %, 비율 +4–7 %, 모두 CI 0 위), 공식 Two-stage 보다는 낮음 (30: −31 %). `f2b_fdet_post` L2P = 0.1265 / 0.4304 / **0.9467** / 1.4905 / 1.8657 / 3.5155 / 7.4206 (B1 의 f2b_pred_post 0.9454 와 trans 30 +0.1 %). **판정 (K15)**: 발 L2 6.894 ≥ 6.06 cm → **실패**. 주장: `f2b_fdet_post` vs `off_two_stage` L2P trans 30 +5.8 % (클립 CI [+0.043, +0.061], 파일 단위도 나쁨) → **성립하지 않음**. 다른 방법 값은 B1 과 같고 README 확인 8/8. 해석 (검증 안 함): 2 단계 입력에는 1 단계가 쓰는 아는 프레임과 1 단계 출력뿐이라, 충분히 학습된 1 단계 위에서는 고칠 것이 거의 없다. det_base (−2.5 %), G21 (−4.0 %) 의 작은 Detail 이득과 같은 모양 | `experiments/foot_det/{log.csv, config.yaml}`, `outputs/reinforce/b2_foot_det/tables/{tables.md, bootstrap.csv}`, `docs/reinforce_report.md` B2 | 결과 |
