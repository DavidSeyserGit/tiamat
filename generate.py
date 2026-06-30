#!/usr/bin/env python3
"""
Generate text from a trained BDH checkpoint.

Example usage
-------------
python generate.py --checkpoint out/ckpt.pt --prompt "To be or " \
    --max_new_tokens 200 --temperature 0.8 --top_k 5
"""

from __future__ import annotations

import argparse
import os

import torch

import bdh


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate bytes with BDH")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to a checkpoint produced by train.py")
    parser.add_argument("--prompt", type=str, default="To be or ")
    parser.add_argument("--max_new_tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main():
    args = get_args()

    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(args.seed)

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config_dict = checkpoint.get("config", {})
    config = bdh.BDHConfig(
        vocab_size=256,
        n_embd=config_dict.get("n_embd", 256),
        n_head=config_dict.get("n_head", 4),
        n_layer=config_dict.get("n_layer", 6),
        mlp_internal_dim_multiplier=config_dict.get("mlp_mult", 128),
        dropout=0.0,  # disable dropout for inference
        target_sparsity=config_dict.get("target_sparsity", 0.05),
        hebbian_lr=config_dict.get("hebbian_lr", 1.0),
    )

    model = bdh.BDH(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    prompt_bytes = [b for b in args.prompt.encode("utf-8")]
    idx = torch.tensor([prompt_bytes], dtype=torch.long, device=device)

    out = model.generate(
        idx,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    text = bytes(out[0].to(torch.uint8).tolist()).decode("utf-8", errors="replace")
    print(text)


if __name__ == "__main__":
    main()
