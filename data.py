"""
Byte-level dataset and data module for BDH.

The training pipeline expects a pre-prepared ``data.bin`` file: a flat binary
file of raw UTF-8 bytes. Use ``prepare.py`` to download a corpus and create it.

Treats the input as raw bytes (vocabulary size 256). No tokenizer.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def text_to_bin(text_path: str, bin_path: str) -> None:
    """Convert a UTF-8 text file into a uint8 binary memmap."""
    with open(text_path, "rb") as f:
        raw = f.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    fp = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=arr.shape)
    fp[:] = arr[:]
    fp.flush()


def texts_to_bin(texts: Iterable[str], bin_path: str, chunk_size: int = 16 * 1024 * 1024) -> None:
    """
    Convert an iterable of text strings into a uint8 binary memmap.

    Uses a temporary file so the total size does not need to be known in
    advance and memory usage stays bounded. Useful for streaming datasets.
    """
    tmp_path = bin_path + ".tmp"
    total = 0
    with open(tmp_path, "wb") as f:
        for text in texts:
            b = text.encode("utf-8")
            f.write(b)
            total += len(b)

    fp = np.memmap(bin_path, dtype=np.uint8, mode="w+", shape=(total,))
    with open(tmp_path, "rb") as f:
        pos = 0
        while pos < total:
            chunk = f.read(chunk_size)
            fp[pos : pos + len(chunk)] = np.frombuffer(chunk, dtype=np.uint8)
            pos += len(chunk)
    fp.flush()
    os.remove(tmp_path)


class ByteDataset(Dataset):
    """
    PyTorch Dataset over a byte binary file.

    Each sample is a contiguous block of ``block_size`` bytes; the target is
    the same block shifted by one byte (next-byte prediction).
    """

    def __init__(self, bin_path: str, block_size: int, offset: int = 0, length: Optional[int] = None):
        self.block_size = block_size
        self.data = np.memmap(bin_path, dtype=np.uint8, mode="r")
        self.offset = offset
        if length is None:
            length = len(self.data) - offset
        self.length = max(0, length - block_size)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        start = self.offset + idx
        chunk = self.data[start : start + self.block_size + 1].astype(np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class ByteDataModule:
    """
    Convenience wrapper that creates train/val DataLoaders from a single
    ``data.bin`` file, splitting by byte ratio.
    """

    def __init__(
        self,
        bin_path: str,
        block_size: int,
        batch_size: int,
        num_workers: int = 4,
        val_ratio: float = 0.1,
    ):
        if not os.path.exists(bin_path):
            raise FileNotFoundError(
                f"Binary data file not found: {bin_path}\n"
                "Run `python prepare.py` first to create data.bin."
            )

        self.bin_path = bin_path
        self.block_size = block_size
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_ratio = val_ratio

        data = np.memmap(bin_path, dtype=np.uint8, mode="r")
        n = int((1.0 - val_ratio) * len(data))

        self._train_dataset = ByteDataset(bin_path, block_size, offset=0, length=n)
        self._val_dataset = ByteDataset(bin_path, block_size, offset=n)

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        return DataLoader(
            self._train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )

    def val_dataloader(self, shuffle: bool = False) -> DataLoader:
        return DataLoader(
            self._val_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=True,
        )

    @property
    def train_bytes(self) -> int:
        return len(self._train_dataset)

    @property
    def val_bytes(self) -> int:
        return len(self._val_dataset)
