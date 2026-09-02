"""Classifier 1 of 3 -- 3D Convolutional Neural Network over voxel grids.

Input:  occupancy grid  (B, 1, R, R, R)
Output: class logits    (B, num_classes)

A compact VoxNet-style architecture: three 3D convolution blocks with batch
normalization and max-pooling, followed by a small MLP head.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VoxelCNN(nn.Module):
    def __init__(self, num_classes: int, in_channels: int = 1, dropout: float = 0.3):
        super().__init__()

        def block(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(cin, cout, kernel_size=3, padding=1),
                nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True),
                nn.Conv3d(cout, cout, kernel_size=3, padding=1),
                nn.BatchNorm3d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(kernel_size=2),
            )

        self.features = nn.Sequential(
            block(in_channels, 32),  # R   -> R/2
            block(32, 64),           # R/2 -> R/4
            block(64, 128),          # R/4 -> R/8
        )
        # Global pooling makes the head independent of the input resolution.
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)
