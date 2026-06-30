"""
Centralized training configuration for BDH.

Configs can be created from command-line arguments, saved to YAML/JSON, or
loaded from a previous run's checkpoint directory.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from typing import Optional

import yaml

import bdh


@dataclass
class TrainConfig:
    """All hyperparameters needed to train or resume a BDH run."""

    # Data
    data_path: str = "data.bin"
    out_dir: str = "out"
    init_from: str = "scratch"          # "scratch" or "resume"
    resume: Optional[str] = None        # explicit checkpoint path
    val_ratio: float = 0.1

    # Model
    n_layer: int = 6
    n_embd: int = 256
    n_head: int = 4
    mlp_mult: int = 128                 # mlp_internal_dim_multiplier
    dropout: float = 0.1
    target_sparsity: float = 0.05
    hebbian_lr: float = 1.0
    gradient_checkpointing: bool = False

    # Training
    block_size: int = 512
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    max_iters: int = 3000
    warmup_iters: int = 200
    lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95

    # System
    device: Optional[str] = None
    dtype: str = "bfloat16"             # "float32", "bfloat16", "float16"
    compile: bool = False
    seed: int = 1337
    num_workers: int = 4

    # Logging
    eval_interval: int = 100
    eval_iters: int = 50
    log_interval: int = 10
    sample_interval: int = 200
    sample_length: int = 100

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    def to_yaml(self, path: str) -> None:
        with open(path, "w") as f:
            yaml.safe_dump(self.to_dict(), f, default_flow_style=False, sort_keys=False)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        # Ignore keys that no longer exist in the dataclass.
        valid = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in valid})

    @classmethod
    def from_json(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_yaml(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f))

    @classmethod
    def from_file(cls, path: str) -> "TrainConfig":
        if path.endswith(".yaml") or path.endswith(".yml"):
            return cls.from_yaml(path)
        return cls.from_json(path)

    @classmethod
    def from_args(cls, args) -> "TrainConfig":
        """Build a config from an argparse Namespace."""
        return cls(**{f.name: getattr(args, f.name) for f in fields(cls)})

    def to_bdh_config(self) -> "bdh.BDHConfig":
        return bdh.BDHConfig(
            vocab_size=256,
            n_embd=self.n_embd,
            n_head=self.n_head,
            n_layer=self.n_layer,
            mlp_internal_dim_multiplier=self.mlp_mult,
            dropout=self.dropout,
            target_sparsity=self.target_sparsity,
            hebbian_lr=self.hebbian_lr,
            gradient_checkpointing=self.gradient_checkpointing,
        )
