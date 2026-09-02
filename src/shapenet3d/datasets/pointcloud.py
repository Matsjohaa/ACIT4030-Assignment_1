"""Point-cloud dataset for the PointNet classifier.

Points are sampled uniformly from each mesh surface using PyTorch3D's
``sample_points_from_meshes`` and cached to disk. Runtime augmentation
(random rotation about the vertical axis + jitter) is applied on top.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..data import ModelRecord


def _normalize_points(points: torch.Tensor) -> torch.Tensor:
    center = points.mean(dim=0, keepdim=True)
    points = points - center
    scale = points.norm(dim=1).max().clamp(min=1e-6)
    return points / scale


class PointCloudDataset(Dataset):
    """Returns ``(points, label)`` with ``points`` shaped ``(num_points, 3)``."""

    def __init__(
        self,
        records: Sequence[ModelRecord],
        num_points: int = 1024,
        cache_dir: Optional[str | Path] = None,
        augment: bool = False,
    ) -> None:
        self.records: List[ModelRecord] = list(records)
        self.num_points = num_points
        self.augment = augment
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.records)

    def _cache_file(self, rec: ModelRecord) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        key = hashlib.md5(
            f"{rec.synset}_{rec.model_id}_{self.num_points}".encode()
        ).hexdigest()
        return self.cache_dir / f"pc_{key}.npy"

    def _load_points(self, rec: ModelRecord) -> np.ndarray:
        cache_file = self._cache_file(rec)
        if cache_file is not None and cache_file.is_file():
            return np.load(cache_file)

        from pytorch3d.io import load_obj
        from pytorch3d.ops import sample_points_from_meshes
        from pytorch3d.structures import Meshes

        verts, faces, _ = load_obj(rec.obj_path, load_textures=False)
        meshes = Meshes(verts=[verts], faces=[faces.verts_idx])
        points = sample_points_from_meshes(meshes, num_samples=self.num_points)
        points = points[0]  # (num_points, 3)
        points = _normalize_points(points)
        arr = points.cpu().numpy().astype(np.float32)

        if cache_file is not None:
            np.save(cache_file, arr)
        return arr

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        points = self._load_points(rec).copy()

        if self.augment:
            # Random rotation about the vertical (y) axis.
            theta = np.random.uniform(0, 2 * np.pi)
            cos, sin = np.cos(theta), np.sin(theta)
            rot = np.array(
                [[cos, 0, sin], [0, 1, 0], [-sin, 0, cos]], dtype=np.float32
            )
            points = points @ rot.T
            # Small per-point jitter.
            points += np.random.normal(0, 0.01, size=points.shape).astype(
                np.float32
            )

        tensor = torch.from_numpy(points).float()  # (num_points, 3)
        return tensor, rec.label
