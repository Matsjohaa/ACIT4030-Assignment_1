"""ShapeNetCore 3D shape classification package.

Three classifiers over the same 5-class ShapeNetCore subset:
    * Voxel 3D CNN     -> voxel occupancy grids (.binvox)
    * Mesh GCN         -> triangle meshes (.obj) via PyTorch3D GraphConv
    * PointNet         -> point clouds sampled from mesh surfaces
"""

from .data import (
    SYNSET_TO_NAME,
    ModelIndex,
    ModelRecord,
    build_index,
    split_records,
)

__all__ = [
    "SYNSET_TO_NAME",
    "ModelIndex",
    "ModelRecord",
    "build_index",
    "split_records",
]
