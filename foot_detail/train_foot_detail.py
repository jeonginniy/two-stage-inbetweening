"""
[연구실] 발 전용 Detail 학습 (B2, docs/assumptions.md K15)
=========================================================

무엇을 하나
-----------
고정된 발 전용 모델 (1 단계, 기본 experiments/foot_only/best.pth) 이 채운 발 위치·접촉을
Detail Transformer (논문 3.4, src/models/detail_transformer.py 그대로) 로 다듬는 2 단계를 학습한다.
배치 하나의 흐름은 foot_detail/train_utils.py 머리말에 있다.

순서
----
1. (이미 있음) python scripts/compute_stats.py, python foot_only/compute_foot_stats.py, 발 전용 모델 학습
2. 시험 학습: python foot_detail/train_foot_detail.py --run-name fdet_smoke --max-iters 2000
             python foot_detail/train_foot_detail.py --run-name fdet_smoke --resume last --max-iters 3000   (이어서 학습 확인)
3. 본 학습 (승인 뒤): python foot_detail/train_foot_detail.py --run-name foot_det
   → experiments/foot_det/{config.yaml, log.csv, last.pth, best.pth}
   이어서: python foot_detail/train_foot_detail.py --run-name foot_det --resume last

학습 설정 (configs/foot_detail.yaml): det_base 와 같다 (batch 32, Noam 0.025 / warmup 8000, 500k,
train window 42, transition [5, 30] (배치마다 하나), 제약 프레임 (0.1, 0.5) 은 학습 때만).
손실은 발 전용 모델과 같다 (H7). best = val trans 30 의 val30_loss 최소 (H6).

log.csv (iteration, epoch, kind, name, value):
    train : loss, pos (cm), contact (BCE), lr                      (log_interval 마다, 구간 평균)
    val   : foot_detail/train_utils.validate 의 모든 값             (val_interval 마다)
            val{t}_foot_l2 (2 단계) 와 val{t}_stage1_foot_l2 (같은 배치의 1 단계) 를 바로 비교할 수 있다

결과 폴더 보호
--------------
--run-name 은 꼭 줘야 한다. 이미 config.yaml 이나 last.pth 가 있는 폴더는 --resume 없이 쓰지 않는다
(기존 실험 폴더 전부 보호). --resume 은 이 스크립트가 만든 폴더 (config.yaml 의 stage = foot_detail) 이고
1 단계 체크포인트가 같을 때만 허용한다.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
import yaml  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from foot_detail.model import build_foot_detail, load_foot_detail_config  # noqa: E402
from foot_detail.train_utils import foot_detail_forward, stage1_condition, validate  # noqa: E402
from foot_only.data import FOOT_DIM, prepare_foot_batch  # noqa: E402
from foot_only.evaluate import load_foot_run  # noqa: E402
from src.config import load_data_config, load_env_config, require_dir, resolve_device, resolve_path  # noqa: E402
from src.data.dataset import LafanDataset  # noqa: E402
from src.data.representation import FeatureLayout  # noqa: E402
from src.data.skeleton import Skeleton  # noqa: E402
from src.models.context_transformer import count_parameters  # noqa: E402
from src.models.detail_transformer import check_frozen, freeze  # noqa: E402
from src.training.context_inputs import sample_transition  # noqa: E402
from src.training.utils import (  # noqa: E402
    amp_dtype_from_str, infinite_batches, load_checkpoint, noam_lambda, save_checkpoint, set_seed,
)
from train_context import apply_overrides  # noqa: E402

STAGE = "foot_detail"       # config.yaml 에 남기는 표시 (--resume 할 폴더가 이 스크립트의 것인지 확인)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", help="configs/env/<env>.yaml (없으면 TSI_ENV)")
    ap.add_argument("--config", default=None, help="설정 yaml (기본 configs/foot_detail.yaml)")
    ap.add_argument("--run-name", required=True, help="결과 폴더 이름 → experiments/<이름>")
    ap.add_argument("--resume", default=None, help="'last' / 'best' (run 폴더 안) 또는 체크포인트 경로")
    ap.add_argument("--stage1-ckpt", default=None, help="1 단계 발 전용 모델 체크포인트 (기본: 설정의 stage1.ckpt)")
    ap.add_argument("--batch-size", type=int, default=None, help="train.batch_size")
    ap.add_argument("--max-iters", type=int, default=None, help="train.max_iters")
    ap.add_argument("--amp", default=None, help="train.amp (none | fp16 | bf16)")
    ap.add_argument("--num-workers", type=int, default=None, help="DataLoader 워커 수 (기본: env 설정)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="설정 덮어쓰기. 예) train.val_interval=1000")
    return ap.parse_args()


def check_run_dir(run_dir: Path, resume: str | None, stage1_ckpt: Path) -> None:
    """결과 폴더 보호. 새 학습이면 비어 있어야 하고, 이어서 하면 이 스크립트의 같은 1 단계 run 이어야 한다."""
    used = (run_dir / "config.yaml").exists() or (run_dir / "last.pth").exists()
    if not resume:
        if used:
            raise ValueError(f"{run_dir} 에 이미 학습 결과가 있습니다. 이어서 하려면 --resume last, 새로 하려면 다른 --run-name.")
        return
    if not (run_dir / "config.yaml").exists():
        raise FileNotFoundError(f"{run_dir}/config.yaml 이 없습니다 (이어서 할 학습이 아님).")
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        old = yaml.safe_load(f)
    if old.get("stage") != STAGE:
        raise ValueError(f"{run_dir} 는 발 전용 Detail 학습 폴더가 아닙니다 (stage = {old.get('stage')!r}).")
    if Path(old["stage1"]["ckpt"]) != stage1_ckpt:
        raise ValueError(f"1 단계 체크포인트가 다릅니다: 저장 {old['stage1']['ckpt']} ≠ 지금 {stage1_ckpt}")


def main() -> None:
    args = parse_args()
    env = load_env_config(args.env)
    data_cfg = load_data_config()
    cfg = load_foot_detail_config(args.config)
    for k, v in {"batch_size": args.batch_size, "max_iters": args.max_iters, "amp": args.amp}.items():
        if v is not None:
            cfg["train"][k] = None if v in ("none", "null") else v
    apply_overrides(cfg, args.set)
    tcfg, loss_w = cfg["train"], cfg["loss"]

    device = resolve_device(env)
    num_workers = env["num_workers"] if args.num_workers is None else args.num_workers
    set_seed(int(tcfg.get("seed", 0)))
    rng = random.Random(int(tcfg.get("seed", 0)))

    # ----- 결과 폴더 (기존 실험 보호) -----
    stage1_ckpt = resolve_path(args.stage1_ckpt or cfg["stage1"]["ckpt"])
    exp_root = env["paths"].get("experiments_dir") or resolve_path("experiments")
    run_dir = exp_root / args.run_name
    if run_dir.resolve() == stage1_ckpt.parent.resolve():
        raise ValueError("결과 폴더가 1 단계 run 폴더와 같습니다. 다른 --run-name 을 쓰세요.")
    check_run_dir(run_dir, args.resume, stage1_ckpt)
    run_dir.mkdir(parents=True, exist_ok=True)

    # ----- 1 단계 (고정) 와 정규화 통계 -----
    skel = Skeleton.from_yaml(data_cfg["skeleton"])
    layout = FeatureLayout(skel.num_joints)
    ctx, wf = data_cfg["context_len"], data_cfg["forward_world_axis"]
    stage1 = load_foot_run(stage1_ckpt, layout, device)
    freeze(stage1.model)
    ctx_norm, foot_norm = stage1.ctx_norm, stage1.foot_norm          # 1 단계와 같은 공간 (발 조건을 그대로 넣기 위해)
    if ctx_norm.dim != layout.dim or foot_norm.dim != FOOT_DIM:
        raise ValueError(f"통계 차원 (입력 {ctx_norm.dim}, 발 {foot_norm.dim}) ≠ ({layout.dim}, {FOOT_DIM})")

    # ----- 데이터 -----
    cache_dir = env["paths"]["cache_dir"]
    bvh_dir = require_dir(env["paths"]["lafan1_bvh_dir"], "LaFAN1 BVH 폴더")

    def make_ds(split: str) -> LafanDataset:
        sp = data_cfg["splits"][split]
        return LafanDataset(bvh_dir, sp["actors"], sp["window"], sp["offset"], skel, start_frame=sp["start_frame"],
                            contact_threshold=data_cfg["contact_vel_threshold"], cache_dir=cache_dir,
                            dtype=torch.float32, verbose=True)

    val_split = tcfg.get("val_split", "val")
    train_ds, val_ds = make_ds("train"), make_ds(val_split)
    window = data_cfg["splits"]["train"]["window"]
    min_trans, max_trans = data_cfg["min_trans"], data_cfg["max_trans"]
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=int(tcfg["batch_size"]), shuffle=True, drop_last=True,
                              num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=int(tcfg.get("val_batch_size", 64)), shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    if len(train_loader) == 0:
        raise ValueError(f"train 클립 수({len(train_ds)})가 batch_size({tcfg['batch_size']})보다 적습니다.")
    val_trans = [t for t in tcfg.get("val_trans", [max_trans]) if ctx + t + 2 <= data_cfg["splits"][val_split]["window"]]

    # ----- 모델·최적화 -----
    model = build_foot_detail(cfg["model"], layout).to(device)
    base_lr = float(tcfg["base_lr"])
    optimizer = torch.optim.Adam(model.parameters(), lr=base_lr, betas=tuple(tcfg.get("adam_betas", (0.9, 0.999))),
                                 weight_decay=float(tcfg.get("weight_decay", 0.0)))
    lr_factor = noam_lambda(int(tcfg["warmup_iters"]))
    amp_dtype = amp_dtype_from_str(tcfg.get("amp"), device)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    accum = int(tcfg.get("grad_accum_steps", 1))
    grad_clip = tcfg.get("grad_clip")
    max_iters = int(tcfg["max_iters"])

    iteration, epoch, best_val = 0, 0, math.inf
    if args.resume:
        ckpt_path = run_dir / f"{args.resume}.pth" if args.resume in ("last", "best") else resolve_path(args.resume)
        ckpt = load_checkpoint(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scaler is not None and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        iteration, epoch, best_val = ckpt["iteration"], ckpt["epoch"], ckpt["best_val"]
        print(f"이어서 학습: {ckpt_path} (iteration {iteration}, best {best_val:.4f})")

    resolved = {"stage": STAGE, "env": env["name"],
                "data": {k: str(v) if isinstance(v, Path) else v for k, v in data_cfg.items()},
                **{k: copy.deepcopy(v) for k, v in cfg.items() if k != "stage1"},
                "stage1": {"ckpt": str(stage1_ckpt), "iteration": int(stage1.ckpt["iteration"])},
                "stats": str(stage1.cfg["stats"]), "foot_stats": str(stage1.cfg["foot_stats"]), "fake_data": False}
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(resolved, f, allow_unicode=True, sort_keys=False)

    print(f"device={device}, amp={amp_dtype}, 입력 {model.d_in} → 출력 {model.d_out}, "
          f"파라미터 {count_parameters(model):,}")
    print(f"1 단계: {stage1_ckpt} (iteration {stage1.ckpt['iteration']}, 고정)")
    print(f"train 클립 {len(train_ds)} (window {window}), val 클립 {len(val_ds)} (trans {val_trans}), "
          f"batch {tcfg['batch_size']} × accum {accum}, max_iters {max_iters}, loss {loss_w}")
    print(f"결과 폴더: {run_dir}")

    log_path = run_dir / "log.csv"
    log_file = open(log_path, "a", newline="", encoding="utf-8")
    log = csv.writer(log_file)
    if log_path.stat().st_size == 0:
        log.writerow(["iteration", "epoch", "kind", "name", "value"])

    # ----- 학습 루프 -----
    batches = infinite_batches(train_loader)
    running: dict[str, float] = {}
    t0 = time.time()
    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    while iteration < max_iters:
        iteration += 1
        lr = base_lr * lr_factor(iteration)
        for g in optimizer.param_groups:
            g["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            epoch, batch = next(batches)
            spec = sample_transition(ctx, min_trans, max_trans, window, float(tcfg.get("midway_targets_amount", 0.0)),
                                     float(tcfg.get("midway_targets_p", 0.0)), rng)
            fb = prepare_foot_batch(batch, skel, ctx_norm, foot_norm, ctx, wf, device)
            cond, _ = stage1_condition(stage1, fb, spec, layout)                    # 1 단계 (gradient 없음)
            losses, _, _ = foot_detail_forward(model, fb, cond, spec, layout, foot_norm, loss_w, amp_dtype)
            loss = losses["loss"] / accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach()) / accum
        if not math.isfinite(running["loss"]):
            raise FloatingPointError(f"iteration {iteration}: 손실이 {running['loss']} 입니다.")
        if scaler is not None:
            scaler.unscale_(optimizer)
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        log_int = int(tcfg.get("log_interval", 100))
        if iteration % log_int == 0 or iteration == max_iters:
            n = log_int if iteration % log_int == 0 else (iteration % log_int)
            avg = {k: v / n for k, v in running.items()}
            dt = (time.time() - t0) / n
            mem = f", VRAM 최대 {torch.cuda.max_memory_allocated(device) / 2**20:.0f}MB" if device.type == "cuda" else ""
            print(f"it {iteration:7d} ep {epoch:3d} lr {lr:.2e} | loss {avg['loss']:.4f} pos {avg['pos']:.3f}cm "
                  f"contact {avg['contact']:.4f} | {dt * 1000:.0f}ms/it{mem}", flush=True)
            for k, v in avg.items():
                log.writerow([iteration, epoch, "train", k, f"{v:.6g}"])
            log.writerow([iteration, epoch, "train", "lr", f"{lr:.6g}"])
            log_file.flush()
            running, t0 = {}, time.time()

        if iteration % int(tcfg.get("val_interval", 2000)) == 0 or iteration == max_iters:
            check_frozen(stage1.model)                                              # 1 단계가 풀리지 않았는지
            res = validate(model, stage1, val_loader, val_trans, data_cfg, skel, layout, ctx_norm, foot_norm,
                           loss_w, device)
            print("  [val] " + ", ".join(f"{k} {v:.4f}" for k, v in res.items()
                                         if k.endswith(("_loss", "_foot_l2", "_contact_acc"))), flush=True)
            for k, v in res.items():
                log.writerow([iteration, epoch, "val", k, f"{v:.6g}"])
            log_file.flush()
            key = f"val{val_trans[-1]}_loss" if val_trans else None
            if key and res[key] < best_val:
                best_val = res[key]
                save_checkpoint(run_dir / "best.pth", model, optimizer, scaler, iteration, epoch, best_val, resolved)
                print(f"  best 갱신 ({key} = {best_val:.4f}) → best.pth", flush=True)
            t0 = time.time()

        if iteration % int(tcfg.get("ckpt_interval", 5000)) == 0 or iteration == max_iters:
            save_checkpoint(run_dir / "last.pth", model, optimizer, scaler, iteration, epoch, best_val, resolved)

    log_file.close()
    print(f"끝: iteration {iteration}, best val {best_val:.4f}. 결과: {run_dir}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"[오류] {e}")
