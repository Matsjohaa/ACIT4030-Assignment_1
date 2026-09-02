"""Train the Graph Convolutional Network classifier on meshes (PyTorch3D).

Usage:
    python scripts/train_mesh_gcn.py --epochs 30 --batch-size 16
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

from shapenet3d.datasets import MeshDataset, collate_meshes
from shapenet3d.engine import fit
from shapenet3d.models import MeshGCN


def main() -> None:
    parser = argparse.ArgumentParser(description="Mesh GCN classifier (PyTorch3D)")
    add_common_args(parser)
    parser.add_argument(
        "--max-faces",
        type=int,
        default=20000,
        help="Randomly subsample faces above this count to bound memory.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    print(f"Device: {device}")

    index = build_index(args)
    cache_dir = os.path.join(args.cache_root, "meshes")

    train_ds = MeshDataset(index.subset("train"), cache_dir, max_faces=args.max_faces)
    val_ds = MeshDataset(index.subset("val"), cache_dir, max_faces=args.max_faces)
    test_ds = MeshDataset(index.subset("test"), cache_dir, max_faces=args.max_faces)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=collate_meshes, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=collate_meshes,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, num_workers=args.num_workers,
        collate_fn=collate_meshes,
    )

    model = MeshGCN(num_classes=NUM_CLASSES)

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        class_names=CLASS_NAMES,
        model_name="mesh_gcn",
        modality="mesh",
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_dir=os.path.join(args.results_root, "mesh"),
    )


if __name__ == "__main__":
    main()
