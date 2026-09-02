"""3D classifier model architectures (one module per input modality)."""

from .voxel_cnn import VoxelCNN
from .mesh_gcn import MeshGCN
from .pointnet import PointNet

__all__ = ["VoxelCNN", "MeshGCN", "PointNet"]
