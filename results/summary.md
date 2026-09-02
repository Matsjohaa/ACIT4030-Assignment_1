# 3D Shape Classifier Comparison

| Model | Test Acc | Val Acc | Params | Train time (s) |
|-------|---------:|--------:|-------:|---------------:|
| 3D CNN (voxels) | 92.29% | 95.21% | 876,453 | 170.5 |
| Mesh GCN (PyTorch3D) | 91.78% | 93.15% | 217,093 | 232.5 |
| PointNet (point cloud) | 93.49% | 94.01% | 3,471,054 | 133.2 |

## Per-class test accuracy (%)

| Model | bathtub | cellphone | clock | display | laptop |
|-------|---:|---:|---:|---:|---:|
| 3D CNN (voxels) | 97.7 | 94.4 | 81.6 | 90.9 | 97.1 |
| Mesh GCN (PyTorch3D) | 98.4 | 92.0 | 81.6 | 91.5 | 94.2 |
| PointNet (point cloud) | 98.4 | 96.0 | 82.7 | 92.7 | 97.1 |
