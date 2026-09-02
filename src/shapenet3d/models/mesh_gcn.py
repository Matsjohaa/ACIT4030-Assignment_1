"""Classifier 2 of 3 -- Graph Convolutional Network over meshes (PyTorch3D).

Input:  a batched ``pytorch3d.structures.Meshes``
Output: class logits ``(B, num_classes)``

The mesh is treated as a graph: vertices are nodes and mesh edges are the
graph connectivity. We stack several :class:`pytorch3d.ops.GraphConv` layers
(message passing over 1-ring neighbours), then read out a global descriptor per
mesh with combined mean + max pooling before an MLP classifier.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _segment_pool(
    feats: torch.Tensor, batch_idx: torch.Tensor, num_graphs: int
) -> torch.Tensor:
    """Concatenated mean+max pooling of node features per graph.

    Args:
        feats: ``(V, C)`` packed node features.
        batch_idx: ``(V,)`` graph index for each node.
        num_graphs: number of graphs (meshes) in the batch.
    Returns:
        ``(num_graphs, 2 * C)`` pooled descriptors.
    """
    channels = feats.shape[1]
    index = batch_idx.unsqueeze(1).expand(-1, channels)

    # Mean pooling via out-of-place scatter-add normalised by node counts.
    sums = feats.new_zeros((num_graphs, channels)).scatter_add(0, index, feats)
    counts = feats.new_zeros((num_graphs, 1)).scatter_add(
        0,
        batch_idx.unsqueeze(1),
        torch.ones_like(batch_idx, dtype=feats.dtype).unsqueeze(1),
    )
    mean = sums / counts.clamp(min=1.0)

    # Max pooling via out-of-place scatter_reduce. Every mesh has at least one
    # vertex, so ``include_self=False`` never leaves an empty (zero) group.
    maxes = feats.new_zeros((num_graphs, channels)).scatter_reduce(
        0, index, feats, reduce="amax", include_self=False
    )

    return torch.cat([mean, maxes], dim=1)


class MeshGCN(nn.Module):
    def __init__(
        self,
        num_classes: int,
        hidden_dims=(64, 128, 256),
        dropout: float = 0.3,
        use_normals: bool = True,
    ):
        super().__init__()
        from pytorch3d.ops import GraphConv

        self.use_normals = use_normals
        in_dim = 6 if use_normals else 3

        self.convs = nn.ModuleList()
        prev = in_dim
        for h in hidden_dims:
            self.convs.append(GraphConv(prev, h))
            prev = h
        self.bns = nn.ModuleList([nn.BatchNorm1d(h) for h in hidden_dims])

        pooled_dim = 2 * hidden_dims[-1]
        self.classifier = nn.Sequential(
            nn.Linear(pooled_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, meshes) -> torch.Tensor:
        verts = meshes.verts_packed()             # (V, 3)
        edges = meshes.edges_packed()             # (E, 2)
        batch_idx = meshes.verts_packed_to_mesh_idx()  # (V,)
        num_graphs = len(meshes)

        if self.use_normals:
            normals = meshes.verts_normals_packed()  # (V, 3)
            feats = torch.cat([verts, normals], dim=1)
        else:
            feats = verts

        for conv, bn in zip(self.convs, self.bns):
            feats = conv(feats, edges)
            feats = bn(feats)
            feats = F.relu(feats, inplace=True)

        pooled = _segment_pool(feats, batch_idx, num_graphs)
        return self.classifier(pooled)
