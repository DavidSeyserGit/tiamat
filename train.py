#!/usr/bin/env python3
"""
Train a BDH language model on raw byte data.

Example usage
-------------
# Basic single-GPU / CPU run:
python train.py --data input.txt --n_layer 6 --n_embd 256 --n_head 4 \
    --batch_size 32 --block_size 512 --max_iters 3000

# Load hyperparameters from a JSON config:
python train.py --config config.json

# Resume a run:
python train.py --resume out/ckpt.pt

# Multi-GPU DDP:
torchrun --standalone --nproc_per_node=2 train.py --data input.txt
"""

from __future__ import annotations

import argparse
import math
import os
import time
from contextlib import nullcontext
from typing import Optional

import torch
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

import bdh
from config import TrainConfig
from data import ByteDataModule


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a BDH byte-level LM")

    parser.add_argument("--config", type=str, default="config.yml",
                        help="Path to a YAML or JSON config file (default: config.yml)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to a checkpoint to resume")

    # Data
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--val_ratio", type=float, default=None)

    # Model
    parser.add_argument("--n_layer", type=int, default=None)
    parser.add_argument("--n_embd", type=int, default=None)
    parser.add_argument("--n_head", type=int, default=None)
    parser.add_argument("--mlp_mult", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--target_sparsity", type=float, default=None)
    parser.add_argument("--hebbian_lr", type=float, default=None)
    parser.add_argument("--gradient_checkpointing", action="store_true",
                        help="Recompute layer forward passes during backward to save VRAM")

    # Training
    parser.add_argument("--block_size", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--max_iters", type=int, default=None)
    parser.add_argument("--warmup_iters", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min_lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--grad_clip", type=float, default=None)
    parser.add_argument("--beta1", type=float, default=None)
    parser.add_argument("--beta2", type=float, default=None)

    # System / logging
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--dtype", type=str, default=None,
                        choices=["float32", "bfloat16", "float16"])
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--eval_interval", type=int, default=None)
    parser.add_argument("--eval_iters", type=int, default=None)
    parser.add_argument("--log_interval", type=int, default=None)
    parser.add_argument("--sample_interval", type=int, default=None)
    parser.add_argument("--sample_length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> TrainConfig:
    """Build a TrainConfig from defaults, YAML/JSON file, and CLI overrides."""
    cfg = TrainConfig()

    if args.config and os.path.exists(args.config):
        cfg = TrainConfig.from_file(args.config)
    elif args.config and args.config != "config.yml":
        raise FileNotFoundError(f"Config file not found: {args.config}")

    # Apply any CLI overrides.
    for field_name in cfg.to_dict().keys():
        val = getattr(args, field_name, None)
        if val is not None:
            setattr(cfg, field_name, val)

    # Resume implies loading from checkpoint directory.
    if cfg.resume and cfg.init_from != "resume":
        cfg.init_from = "resume"

    return cfg


# ---------------------------------------------------------------------------
# Learning-rate schedule
# ---------------------------------------------------------------------------

def get_lr(it: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / (cfg.warmup_iters + 1)
    if it > cfg.max_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / (cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------

def save_checkpoint(
    out_dir: str,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iter_num: int,
    best_val_loss: float,
    cfg: TrainConfig,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    raw_model = model.module if isinstance(model, DDP) else model
    checkpoint = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
        "config": cfg.to_dict(),
    }
    if is_master_process():
        print(f"Saving checkpoint to {ckpt_path}")
    torch.save(checkpoint, ckpt_path)
    cfg.to_yaml(os.path.join(out_dir, "config.yml"))


def load_checkpoint(
    ckpt_path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Tuple[int, float]:
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_model = model.module if isinstance(model, DDP) else model
    raw_model.load_state_dict(checkpoint["model"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iter_num"], checkpoint["best_val_loss"]


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------

_ddp_info = {"rank": -1, "world_size": 1, "local_rank": 0}


def setup_ddp() -> bool:
    rank = int(os.environ.get("RANK", -1))
    if rank == -1:
        return False
    init_process_group(backend="nccl")
    _ddp_info["rank"] = rank
    _ddp_info["world_size"] = int(os.environ["WORLD_SIZE"])
    _ddp_info["local_rank"] = int(os.environ["LOCAL_RANK"])
    return True


def is_master_process() -> bool:
    return _ddp_info["rank"] <= 0


def get_device(cfg: TrainConfig) -> torch.device:
    if cfg.device:
        return torch.device(cfg.device)
    if _ddp_info["rank"] != -1:
        dev = torch.device(f"cuda:{_ddp_info['local_rank']}")
        torch.cuda.set_device(dev)
        return dev
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Evaluation and sampling
# ---------------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(
    model: torch.nn.Module,
    val_loader,
    cfg: TrainConfig,
    device: torch.device,
    ctx,
) -> float:
    model.eval()
    losses = []
    loader_iter = iter(val_loader)
    for _ in range(cfg.eval_iters):
        try:
            X, Y = next(loader_iter)
        except StopIteration:
            # Loader exhausted / empty – skip evaluation.
            break
        X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)
        with ctx:
            _, loss, _ = model(X, targets=Y)
        losses.append(loss.item())
    model.train()
    if not losses:
        return float("inf")
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_sample(
    model: torch.nn.Module,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 5,
) -> str:
    model.eval()
    prompt_bytes = [b for b in prompt.encode("utf-8")]
    idx = torch.tensor([prompt_bytes], dtype=torch.long, device=device)
    raw_model = model.module if isinstance(model, DDP) else model
    out = raw_model.generate(idx, max_new_tokens, temperature, top_k)
    return bytes(out[0].to(torch.uint8).tolist()).decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def main():
    args = get_args()
    cfg = build_config(args)

    ddp = setup_ddp()
    device = get_device(cfg)
    master = is_master_process()

    torch.manual_seed(cfg.seed + max(0, _ddp_info["rank"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    os.makedirs(cfg.out_dir, exist_ok=True)

    # Mixed precision context
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg.dtype]
    use_amp = "cuda" in device.type and cfg.dtype != "float32"
    ctx = torch.amp.autocast(device_type=device.type, dtype=ptdtype) if use_amp else nullcontext()
    scaler = torch.amp.GradScaler(device=device.type, enabled=(cfg.dtype == "float16"))

    # Data
    datamodule = ByteDataModule(
        cfg.data_path,
        cfg.block_size,
        cfg.batch_size,
        num_workers=cfg.num_workers,
        val_ratio=cfg.val_ratio,
    )
    train_loader = datamodule.train_dataloader(shuffle=True)
    val_loader = datamodule.val_dataloader(shuffle=False)

    if master:
        print(f"Train bytes: {datamodule.train_bytes:,} | Val bytes: {datamodule.val_bytes:,}")

    # Model
    model_cfg = cfg.to_bdh_config()
    model = bdh.BDH(model_cfg).to(device)
    if master:
        print(f"Model parameters: {model.count_parameters():,}")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        weight_decay=cfg.weight_decay,
    )

    # Resume
    start_iter = 0
    best_val_loss = float("inf")
    if cfg.init_from == "resume" or cfg.resume:
        ckpt_path = cfg.resume or os.path.join(cfg.out_dir, "ckpt.pt")
        if os.path.exists(ckpt_path):
            start_iter, best_val_loss = load_checkpoint(ckpt_path, model, optimizer)
            start_iter += 1
            if master:
                print(f"Resumed from {ckpt_path} at iteration {start_iter}")
        else:
            if master:
                print(f"No checkpoint found at {ckpt_path}; starting from scratch")

    if cfg.compile:
        if master:
            print("Compiling model...")
        model = torch.compile(model)

    if ddp:
        model = DDP(model, device_ids=[_ddp_info["local_rank"]])

    # Infinite training iterators
    train_iter = iter(train_loader)

    t0 = time.time()
    for iter_num in range(start_iter, cfg.max_iters):
        lr = get_lr(iter_num, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        is_last = iter_num == cfg.max_iters - 1
        do_eval = master and (iter_num % cfg.eval_interval == 0 or is_last)
        do_sample = master and (iter_num % cfg.sample_interval == 0 or is_last)
        do_log = master and (iter_num % cfg.log_interval == 0 or is_last)

        if do_eval:
            val_loss = estimate_loss(model, val_loader, cfg, device, ctx)
            if master:
                print(
                    f"step {iter_num:5d} | val loss {val_loss:.4f} | "
                    f"ppl {math.exp(val_loss):.2f} | lr {lr:.2e}"
                )
            if val_loss < best_val_loss or is_last:
                best_val_loss = val_loss
                raw_model = model.module if isinstance(model, DDP) else model
                save_checkpoint(cfg.out_dir, raw_model, optimizer, iter_num, best_val_loss, cfg)

        if do_sample:
            sample = generate_sample(
                model,
                prompt="To be or ",
                device=device,
                max_new_tokens=cfg.sample_length,
                temperature=0.8,
                top_k=5,
            )
            if master:
                print(f"--- sample at step {iter_num} ---\n{sample}\n---")

        # Training step with optional gradient accumulation
        model.train()
        loss_accum = 0.0
        for micro_step in range(cfg.gradient_accumulation_steps):
            if ddp:
                model.require_backward_grad_sync = (
                    micro_step == cfg.gradient_accumulation_steps - 1
                )

            try:
                X, Y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                X, Y = next(train_iter)

            X, Y = X.to(device, non_blocking=True), Y.to(device, non_blocking=True)

            with ctx:
                _, loss, _ = model(X, targets=Y)
                loss = loss / cfg.gradient_accumulation_steps

            scaler.scale(loss).backward()
            loss_accum += loss.detach()

        if ddp:
            torch.distributed.all_reduce(loss_accum, op=torch.distributed.ReduceOp.AVG)

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if do_log:
            lossf = loss_accum.item() * cfg.gradient_accumulation_steps
            tokens_per_sec = (
                cfg.batch_size * cfg.block_size * cfg.gradient_accumulation_steps
            ) / dt
            if master:
                print(
                    f"step {iter_num:5d} | loss {lossf:.4f} | lr {lr:.2e} | "
                    f"{dt*1000:.2f} ms/step | {tokens_per_sec:.0f} tok/s"
                )

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
