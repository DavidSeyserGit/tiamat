#!/usr/bin/env python3
"""
Download a text corpus and convert it to a byte-level ``data.bin`` file.

Usage
-----
# Download tiny-shakespeare (default):
python prepare.py

# Use your own text file:
python prepare.py --input my_corpus.txt --output data.bin

# Download from a custom URL:
python prepare.py --url https://example.com/corpus.txt --output data.bin

# Load from Hugging Face Datasets:
python prepare.py --hf_dataset open-web-math/open-web-math \
    --hf_split train --hf_column text --output data.bin

# Stream a huge HF dataset (memory-efficient):
python prepare.py --hf_dataset monology/pile-uncopyrighted \
    --hf_split train --hf_column text --streaming --limit 1000000
"""

from __future__ import annotations

import argparse
import os
from typing import Iterable, Optional

import requests

from data import text_to_bin, texts_to_bin

DEFAULT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare a byte-level data.bin")

    # Mutually exclusive input sources
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--input", type=str, default=None,
                             help="Path to an existing UTF-8 text file")
    input_group.add_argument("--url", type=str, default=DEFAULT_URL,
                             help="URL to download if --input/--hf_dataset are not provided")
    input_group.add_argument("--hf_dataset", type=str, default=None,
                             help="Hugging Face dataset name or path")

    # HF-specific options
    parser.add_argument("--hf_subset", type=str, default=None,
                        help="Dataset config/subset name")
    parser.add_argument("--hf_split", type=str, default="train",
                        help="Dataset split to use")
    parser.add_argument("--hf_column", type=str, default=None,
                        help="Column(s) containing text. Comma-separated for multiple.")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace access token for gated datasets")
    parser.add_argument("--streaming", action="store_true",
                        help="Stream the HF dataset instead of downloading it all")
    parser.add_argument("--limit", type=int, default=None,
                        help="Maximum number of examples to process (HF only)")

    parser.add_argument("--output", type=str, default="data.bin",
                        help="Output binary file path")
    return parser.parse_args()


def download(url: str, output_path: str) -> None:
    print(f"Downloading {url} ...")
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    with open(output_path, "wb") as f:
        f.write(response.content)
    print(f"Saved {len(response.content):,} bytes to {output_path}")


def load_hf_texts(
    dataset_name: str,
    split: str,
    column: Optional[str],
    subset: Optional[str] = None,
    token: Optional[str] = None,
    streaming: bool = False,
    limit: Optional[int] = None,
) -> Iterable[str]:
    """Yield text strings from a Hugging Face dataset."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face datasets support requires `datasets`. "
            "Install it with: pip install datasets"
        ) from exc

    print(f"Loading HF dataset: {dataset_name} (split={split}, streaming={streaming}) ...")
    ds = load_dataset(
        dataset_name,
        subset,
        split=split,
        streaming=streaming,
        token=token,
        trust_remote_code=True,
    )

    # Auto-detect text column if not specified.
    if column is None:
        sample = next(iter(ds))
        candidates = [k for k in sample.keys() if isinstance(sample[k], str)]
        if not candidates:
            raise ValueError("Could not find a text column. Use --hf_column to specify one.")
        column = candidates[0]
        print(f"Auto-selected text column: {column}")

    columns = [c.strip() for c in column.split(",")]

    def extract(example: dict) -> str:
        parts = []
        for c in columns:
            val = example.get(c)
            if val is not None:
                parts.append(str(val))
        return "\n".join(parts) + "\n"

    for i, example in enumerate(ds):
        if limit is not None and i >= limit:
            break
        yield extract(example)
        if (i + 1) % 100000 == 0:
            print(f"  processed {i + 1:,} examples ...")


def main():
    args = get_args()

    if args.hf_dataset:
        texts = load_hf_texts(
            args.hf_dataset,
            args.hf_split,
            args.hf_column,
            subset=args.hf_subset,
            token=args.hf_token,
            streaming=args.streaming,
            limit=args.limit,
        )
        print(f"Converting HF dataset to {args.output} ...")
        texts_to_bin(texts, args.output)
    else:
        if args.input:
            text_path = args.input
        else:
            text_path = "input.txt"
            if not os.path.exists(text_path):
                download(args.url, text_path)

        print(f"Converting {text_path} to {args.output} ...")
        text_to_bin(text_path, args.output)

    size = os.path.getsize(args.output)
    print(f"Done. {args.output}: {size:,} bytes ({size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
