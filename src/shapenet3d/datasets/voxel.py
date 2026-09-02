"""Voxel occupancy-grid dataset for the 3D CNN classifier."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from ..binvox import downsample_occupancy, read_binvox
from ..data import ModelRecord


class VoxelDataset(Dataset):
    """Returns ``(voxel_grid, label)`` where ``voxel_grid`` is ``(1, R, R, R)``.

    The raw ShapeNet binvox grids are typically 128^3; they are downsampled to
    ``resolution`` (default 32) once and cached to disk as compressed ``.npy``
    files so subsequent epochs are cheap.
    """

    def __init__(
        self,
        records: Sequence[ModelRecord],
        resolution: int = 32,
        cache_dir: Optional[str | Path] = None,
        augment: bool = False,
    ) -> None:
        self.records: List[ModelRecord] = list(records)
        self.resolution = resolution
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
            f"{rec.synset}_{rec.model_id}_{self.resolution}".encode()
        ).hexdigest()
        return self.cache_dir / f"vox_{key}.npy"

    def _load_grid(self, rec: ModelRecord) -> np.ndarray:
        cache_file = self._cache_file(rec)
        if cache_file is not None and cache_file.is_file():
            return np.load(cache_file)

        raw = read_binvox(rec.voxel_path)
        grid = downsample_occupancy(raw, self.resolution)

        if cache_file is not None:
            np.save(cache_file, grid)
        return grid

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        grid = self._load_grid(rec)  # (R, R, R) float32 occupancy

        if self.augment:
            # Random 90-degree rotations + flips around the vertical (y) axis.
            k = np.random.randint(0, 4)
            grid = np.rot90(grid, k=k, axes=(0, 2)).copy()
            if np.random.rand() < 0.5:
                grid = grid[::-1].copy()

        tensor = torch.from_numpy(grid).unsqueeze(0).float()  # (1, R, R, R)
        return tensor, rec.label
