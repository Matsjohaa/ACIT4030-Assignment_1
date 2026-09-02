"""Train the 3D CNN classifier on voxel occupancy grids.

Usage:
    python scripts/train_voxel_cnn.py --epochs 30 --resolution 32
"""

from __future__ import annotations

import argparse
import os

import torch
from torch.utils.data import DataLoader

from _common import (
    NUM_CLASSES,
    CLASS_NAMES,
    add_common_args,
    build_index,
    get_device,
    set_seed,
)

from shapenet3d.datasets import VoxelDataset
from shapenet3d.engine import fit
from shapenet3d.models import VoxelCNN


def main() -> None:
    parser = argparse.ArgumentParser(description="Voxel 3D CNN classifier")
    add_common_args(parser)
    parser.add_argument("--resolution", type=int, default=32)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Device: {device}")

    index = build_index(args)
    cache_dir = os.path.join(args.cache_root, f"voxels_{args.resolution}")

    train_ds = VoxelDataset(
        index.subset("train"), args.resolution, cache_dir, augment=True
    )
    val_ds = VoxelDataset(index.subset("val"), args.resolution, cache_dir)
    test_ds = VoxelDataset(index.subset("test"), args.resolution, cache_dir)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        pin_memory=True,
    )

    model = VoxelCNN(num_classes=NUM_CLASSES)

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        class_names=CLASS_NAMES,
        model_name="voxel_cnn",
        modality="voxels",
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_dir=os.path.join(args.results_root, "voxels"),
    )


if __name__ == "__main__":
    main()
