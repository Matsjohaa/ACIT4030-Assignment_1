"""Train the PointNet classifier on point clouds sampled from meshes.

Usage:
    python scripts/train_pointnet.py --epochs 30 --num-points 1024
"""

from __future__ import annotations

import argparse
import os

from torch.utils.data import DataLoader

from _common import (
    NUM_CLASSES,
    CLASS_NAMES,
    add_common_args,
    build_index,
    get_device,
    set_seed,
)

from shapenet3d.datasets import PointCloudDataset
from shapenet3d.engine import fit
from shapenet3d.models import PointNet
from shapenet3d.models.pointnet import feature_transform_regularizer


def main() -> None:
    parser = argparse.ArgumentParser(description="PointNet classifier")
    add_common_args(parser)
    parser.add_argument("--num-points", type=int, default=1024)
    parser.add_argument("--reg-weight", type=float, default=1e-3)
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Device: {device}")

    index = build_index(args)
    cache_dir = os.path.join(args.cache_root, f"points_{args.num_points}")

    train_ds = PointCloudDataset(
        index.subset("train"), args.num_points, cache_dir, augment=True
    )
    val_ds = PointCloudDataset(index.subset("val"), args.num_points, cache_dir)
    test_ds = PointCloudDataset(index.subset("test"), args.num_points, cache_dir)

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

    model = PointNet(num_classes=NUM_CLASSES, feature_transform=True)

    def aux_loss(m):
        return args.reg_weight * feature_transform_regularizer(m.last_feat_transform)

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        class_names=CLASS_NAMES,
        model_name="pointnet",
        modality="point_cloud",
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        aux_loss_fn=aux_loss,
        output_dir=os.path.join(args.results_root, "pointnet"),
    )


if __name__ == "__main__":
    main()
