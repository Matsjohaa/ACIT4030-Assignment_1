"""Classifier 3 of 3 -- PointNet over point clouds.

Input:  point cloud   (B, N, 3)
Output: class logits   (B, num_classes)

Faithful implementation of the classification branch of PointNet
(Qi et al., 2017): input/feature alignment T-Nets, shared per-point MLPs, a
symmetric max-pooling aggregation and a fully-connected classifier head. The
feature-transform orthogonality regulariser is exposed via
:func:`feature_transform_regularizer`.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TNet(nn.Module):
    """Learns a ``k x k`` affine alignment matrix from a point set."""

    def __init__(self, k: int):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv1d(k, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Linear(256, k * k),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, k, N)
        b = x.shape[0]
        x = self.conv(x)
        x = torch.max(x, dim=2)[0]
        x = self.fc(x)
        identity = torch.eye(self.k, device=x.device).flatten().unsqueeze(0)
        x = x + identity
        return x.view(-1, self.k, self.k)


class PointNet(nn.Module):
    def __init__(
        self,
        num_classes: int,
        feature_transform: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.feature_transform = feature_transform

        self.input_tnet = TNet(k=3)
        self.mlp1 = nn.Sequential(
            nn.Conv1d(3, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
        )
        self.feat_tnet = TNet(k=64) if feature_transform else None
        self.mlp2 = nn.Sequential(
            nn.Conv1d(64, 64, 1), nn.BatchNorm1d(64), nn.ReLU(inplace=True),
            nn.Conv1d(64, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.Conv1d(128, 1024, 1), nn.BatchNorm1d(1024), nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Linear(1024, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )
        # Populated on each forward pass for the optional regulariser.
        self.last_feat_transform: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, N, 3)
        x = x.transpose(2, 1)  # (B, 3, N)

        t_in = self.input_tnet(x)
        x = torch.bmm(t_in, x)

        x = self.mlp1(x)  # (B, 64, N)

        if self.feat_tnet is not None:
            t_feat = self.feat_tnet(x)
            x = torch.bmm(t_feat, x)
            self.last_feat_transform = t_feat
        else:
            self.last_feat_transform = None

        x = self.mlp2(x)              # (B, 1024, N)
        x = torch.max(x, dim=2)[0]    # (B, 1024) symmetric aggregation
        return self.classifier(x)


def feature_transform_regularizer(matrix: torch.Tensor) -> torch.Tensor:
    """Encourage the feature transform to stay close to orthogonal."""
    if matrix is None:
        return torch.tensor(0.0)
    k = matrix.shape[1]
    identity = torch.eye(k, device=matrix.device).unsqueeze(0)
    prod = torch.bmm(matrix, matrix.transpose(2, 1))
    return torch.mean(torch.norm(prod - identity, dim=(1, 2)))
