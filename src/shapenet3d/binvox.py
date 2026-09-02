"""Minimal reader for the `binvox` voxel file format.

ShapeNetCore ships each model with `.binvox` files: a compact run-length
encoded binary voxel occupancy grid. This reader parses the ASCII header and
the RLE payload and returns a dense boolean occupancy array in ``x, y, z``
order. Only reading is implemented (that is all the classifier needs).

Format reference: http://www.patrickmin.com/binvox/binvox.html
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np


def _read_header(fp) -> Tuple[Tuple[int, int, int], Tuple[float, float, float], float]:
    line = fp.readline().strip()
    if not line.startswith(b"#binvox"):
        raise IOError("Not a binvox file (bad magic line)")
    dims = translate = None
    scale = 1.0
    while True:
        line = fp.readline().strip()
        if line.startswith(b"data"):
            break
        parts = line.split()
        key = parts[0]
        if key == b"dim":
            dims = tuple(int(x) for x in parts[1:4])
        elif key == b"translate":
            translate = tuple(float(x) for x in parts[1:4])
        elif key == b"scale":
            scale = float(parts[1])
    if dims is None:
        raise IOError("binvox header missing 'dim'")
    if translate is None:
        translate = (0.0, 0.0, 0.0)
    return dims, translate, scale


def read_binvox(path: str | Path) -> np.ndarray:
    """Read a binvox file into a dense boolean array of shape ``dims`` (x,y,z)."""
    with open(path, "rb") as fp:
        dims, _translate, _scale = _read_header(fp)
        raw = np.frombuffer(fp.read(), dtype=np.uint8)

    values = raw[0::2]
    counts = raw[1::2]
    occupancy = np.repeat(values, counts)

    total = int(np.prod(dims))
    if occupancy.size != total:
        # Some encoders pad; clip or pad defensively to the expected size.
        if occupancy.size > total:
            occupancy = occupancy[:total]
        else:
            occupancy = np.pad(occupancy, (0, total - occupancy.size))

    # binvox stores data in x-major, then z, then y order (axis order 'xzy').
    data = occupancy.reshape((dims[0], dims[2], dims[1]))
    data = np.transpose(data, (0, 2, 1))  # -> (x, y, z)
    return data.astype(bool)


def downsample_occupancy(grid: np.ndarray, target: int) -> np.ndarray:
    """Downsample a cubic occupancy grid to ``target`` per side via max-pooling.

    A block is considered occupied if *any* voxel inside it is occupied, which
    preserves thin structures better than averaging.
    """
    dim = grid.shape[0]
    if dim == target:
        return grid.astype(np.float32)
    if dim % target != 0:
        # Crop to the nearest multiple so reshape-based pooling works cleanly.
        new_dim = (dim // target) * target
        grid = grid[:new_dim, :new_dim, :new_dim]
        dim = new_dim
    factor = dim // target
    reshaped = grid.reshape(
        target, factor, target, factor, target, factor
    )
    pooled = reshaped.max(axis=(1, 3, 5))
    return pooled.astype(np.float32)
