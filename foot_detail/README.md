# foot_detail/: 발 전용 Detail (B2, docs/assumptions.md K15)

고정된 발 전용 모델 (1 단계, `experiments/foot_only/best.pth`) 이 채운 발 위치·접촉을
Detail Transformer (논문 3.4, `src/models/detail_transformer.py` 그대로) 로 다듬는 2 단계.
목표: 공식 벤치마크 trans 30 발 L2 를 6.91 → 5.2 cm 이하로 (판정 기준은 K15).

모든 명령은 프로젝트 루트에서, `.venv` 를 켜고 `export TSI_ENV=lab` 한 뒤 실행한다. 설정은 `configs/foot_detail.yaml`.

| 파일 | 하는 일 |
|---|---|
| `model.py` | 설정 읽기, `build_foot_detail` (입력 152 → 발 위치 12 + 접촉 4) |
| `train_utils.py` | `stage1_condition` (1 단계 → 발 조건), `foot_detail_forward` (손실 = 발 전용 모델과 같음), `validate` (2 단계와 1 단계 발 L2 를 같은 배치에서) |
| `train_foot_detail.py` | 학습 스크립트 (`--run-name` 필수, 기존 결과 폴더 보호) |
| `evaluate.py` | 평가용 불러오기 (`load_foot_detail_run`: 학습 때의 1 단계와 같은지 확인) 와 `foot_detail_cond` (1 단계 → 2 단계 → 발 조건 16). reinforce 평가가 씀 (K18) |

## 실행

```bash
# 시험 학습 (2026-12-21 완료): 속도·VRAM·이어서 학습 확인
python foot_detail/train_foot_detail.py --run-name fdet_smoke --max-iters 2000
python foot_detail/train_foot_detail.py --run-name fdet_smoke --resume last --max-iters 3000
# it    3000 ep   0 lr 1.05e-04 | loss 2.0567 pos 1.863cm contact 0.1941 | 31ms/it, VRAM 최대 535MB

# 본 학습 (2026-12-22 07:47 시작, 약 4.5 시간). 학습 중에는 experiments/foot_det 에 쓰지 않는다
setsid nohup python foot_detail/train_foot_detail.py --env lab --run-name foot_det > foot_det.out 2>&1 < /dev/null &

# 평가 (학습이 끝난 뒤, reinforce/README.md B2): foot_det, f2b_fdet_post 를 다른 방법과 같은 표로
python reinforce/eval_all.py --body-window train_hold --foot-det    # → outputs/reinforce/b2_foot_det/perclip/
python reinforce/analyze.py --tag b2_foot_det                        # → outputs/reinforce/b2_foot_det/tables/
```

결과 (K19): `best.pth` = 376000, val trans 30 발 L2 6.729 vs 1 단계 6.745 cm (−0.2 %). 공식 벤치마크 6.907 → 6.894 cm 로
K15 판정 **실패** (목표 5.2 cm). 자세한 표는 `docs/reinforce_report.md` B2.

log.csv 의 `val30_foot_l2` (2 단계) 와 `val30_stage1_foot_l2` (같은 배치의 1 단계, 6.75 cm) 를 비교하면 된다.
best = `val30_loss` 최소. 학습 초반 (warmup 8000 전후) 에는 2 단계가 1 단계보다 나쁜 것이 정상이다
(det_base 도 2k 에서 자기 Context 의 2 배 오차).

## 테스트

```bash
pytest tests/test_foot_detail.py -q
# 9 passed
```
