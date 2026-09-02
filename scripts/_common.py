"""Shared helpers for the training scripts (path setup, device, data index)."""

from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np
import torch

# Make the ``src`` package importable when running scripts directly.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from shapenet3d.data import (  # noqa: E402
    CLASS_NAMES,
    NUM_CLASSES,
    class_distribution,
    load_or_build_index,
)

DEFAULT_DATA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Data", "ShapeNetCore")
)
DEFAULT_CACHE_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "cache")
)
DEFAULT_RESULTS_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "results")
)


def get_device(preference: str = "auto") -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cache-root", default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--results-root", default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Compute device (auto picks CUDA when available).",
    )
    parser.add_argument(
        "--limit-per-class",
        type=int,
        default=None,
        help="Cap models per class (quick smoke tests).",
    )


def build_index(args):
    os.makedirs(args.cache_root, exist_ok=True)
    # Keep limited (smoke-test) and full splits in separate cache files so they
    # never overwrite each other.
    suffix = "full" if args.limit_per_class is None else f"lim{args.limit_per_class}"
    index = load_or_build_index(
        data_root=args.data_root,
        cache_path=os.path.join(args.cache_root, f"split_index_{suffix}.json"),
        require_voxels=True,
        limit_per_class=args.limit_per_class,
        seed=args.seed,
    )
    print(f"Classes: {CLASS_NAMES}")
    print(f"Train/Val/Test = {len(index.train)}/{len(index.val)}/{len(index.test)}")
    print(f"Train distribution: {class_distribution(index.subset('train'))}")
    return index
