"""Datasets for the three 3D classifiers.

Each dataset consumes the same list of :class:`~shapenet3d.data.ModelRecord`
objects but exposes a different modality:

    * :class:`VoxelDataset`      -> occupancy grids   (3D CNN)
    * :class:`MeshDataset`       -> triangle meshes   (Mesh GCN)
    * :class:`PointCloudDataset` -> sampled points    (PointNet)
"""

from .voxel import VoxelDataset
from .mesh import MeshDataset, collate_meshes
from .pointcloud import PointCloudDataset

__all__ = [
    "VoxelDataset",
    "MeshDataset",
    "collate_meshes",
    "PointCloudDataset",
]
