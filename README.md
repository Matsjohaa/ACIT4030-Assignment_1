# 3D Shape Classification on ShapeNetCore

Three classifiers for a 5-class ShapeNetCore subset (bathtub, cellphone,
clock, display, laptop), each using a different 3D representation of
the *same* shapes so their results are directly comparable:

| Classifier   | Input representation              | Key library |
|--------------|-----------------------------------|-------------|
| **3D CNN**   | Voxel occupancy grids (`.binvox`) | PyTorch |
| **Mesh GCN** | Triangle meshes (`.obj`)          | PyTorch3D `GraphConv` |
| **PointNet** | Point clouds sampled from meshes  | PyTorch3D `sample_points_from_meshes` |

All three share the same train/val/test split and training recipe.
Report and results are in [`results/`](results/).

## Setup

The project uses [go-task](https://taskfile.dev) (`task`) and a local
[micromamba](https://mamba.readthedocs.io) env carrying the CUDA build
of PyTorch + PyTorch3D. A `task` binary is vendored in [`bin/`](bin/) —
either call it as `./bin/task ...` or add `bin/` to your `PATH`.

```bash
task setup      # download micromamba, create the CUDA env (~4 GB, one-time)
task check      # print torch / CUDA / pytorch3d versions
```

## Run

```bash
task                  # list all tasks
task smoke            # fast end-to-end check on a tiny subset

task train-voxel      # 3D CNN on voxels
task train-mesh       # Mesh GCN
task train-pointnet   # PointNet
task train-all        # all three, sequentially

task compare          # comparison table + plots to results/
task all              # train-all then compare
```

Override hyper-parameters on the command line:

```bash
task train-pointnet EPOCHS=50
task train-voxel -- --resolution 48   # args after -- go to the script
```

## Clean

```bash
task clean       # remove cache/ and results/
task clean-all   # also remove the micromamba env
```
