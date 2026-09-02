# 3D Shape Classification on ShapeNetCore (PyTorch3D)

Three separate classifiers for a **5-class ShapeNetCore subset**, each using a
different 3D representation of the *same* shapes so their results are directly
comparable.

| Classifier | Input representation | Key library |
|------------|----------------------|-------------|
| **3D CNN**   | Voxel occupancy grids (`.binvox`) | PyTorch |
| **Mesh GCN** | Triangle meshes (`.obj`)          | **PyTorch3D** `GraphConv` |
| **PointNet** | Point clouds sampled from meshes  | PyTorch3D `sample_points_from_meshes` |

Classes (ShapeNet synset id → name): `02808440` bathtub, `02992529` cellphone,
`03046257` clock, `03211117` display, `03642806` laptop.

## Project layout

```
src/shapenet3d/
  data.py                 # dataset indexing, class map, stratified split
  binvox.py               # .binvox voxel reader + downsampling
  datasets/
    voxel.py              # VoxelDataset      -> (1, R, R, R) grids
    mesh.py               # MeshDataset       -> batched PyTorch3D Meshes
    pointcloud.py         # PointCloudDataset -> (N, 3) point clouds
  models/
    voxel_cnn.py          # VoxNet-style 3D CNN
    mesh_gcn.py           # PyTorch3D GraphConv network
    pointnet.py           # PointNet with T-Nets
  engine.py               # shared train/eval loop + metrics
scripts/
  train_voxel_cnn.py
  train_mesh_gcn.py
  train_pointnet.py
  compare.py              # side-by-side comparison table / plot
```

Processed inputs are cached under `cache/` and metrics under `results/`
(both git-ignored). The `results/` folder is organised as:

```
results/
  comparison.png            # overall accuracy (test vs. best-val)
  per_class_accuracy.png    # grouped per-class test accuracy
  confusion_matrices.png    # one confusion matrix per model
  training_curves.png       # val accuracy + train/val loss over epochs
  summary.csv / summary.md  # comparison tables
  voxels/                   # 3D CNN:   result.json + best.pt
  mesh/                     # Mesh GCN: result.json + best.pt
  pointnet/                 # PointNet: result.json + best.pt
```

Comparison artifacts live in the `results/` root; each method keeps its own
metrics and checkpoint in its subfolder.

## Setup

The project is driven by [go-task](https://taskfile.dev) (`task`) and a local
[micromamba](https://mamba.readthedocs.io) environment that carries the CUDA
build of **PyTorch** + **PyTorch3D** (prebuilt conda-forge binaries, so nothing
is compiled locally). PyTorch3D requires **Python 3.9–3.12**.

One-time environment provisioning (downloads micromamba + creates the env under
`./.mamba`, ~4 GB):

```bash
task setup      # download micromamba, create the CUDA env
task check      # print torch / CUDA / pytorch3d versions
```

> **Don't have `task`?** A local copy is vendored in `./bin` (installed via
> https://taskfile.dev/install.sh). Either call it directly as `./bin/task ...`
> or add the folder to your PATH: `export PATH="$PWD/bin:$PATH"`.

Verified stack: `torch 2.13.0` (CUDA), `pytorch3d 0.7.9`, Python 3.11 on an
NVIDIA RTX 3070.


## Usage

Everything runs through tasks (each executes inside the env):

```bash
task              # list all tasks
task smoke        # fast end-to-end check of all three pipelines (tiny subset)

task train-voxel      # 3D CNN on voxels
task train-mesh       # Mesh GCN (PyTorch3D)
task train-pointnet   # PointNet on point clouds
task train-all        # all three, sequentially

task compare      # print comparison table + write results/comparison.png
task all          # train-all then compare
```

Override hyper-parameters on the command line:

```bash
task train-pointnet EPOCHS=50
task train-voxel -- --resolution 48        # args after -- go to the script
```

Housekeeping:

```bash
task clean        # remove cache/ and results/
task clean-all    # also remove the micromamba env
```

### Manual install (without `task`)

```bash
# 1) PyTorch matching your CUDA (example: CUDA 12.1)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy matplotlib

# 2) PyTorch3D  (see the official INSTALL guide for prebuilt wheels)
pip install "git+https://github.com/facebookresearch/pytorch3d.git"

# 3) Train + compare
python scripts/train_voxel_cnn.py --epochs 30 --resolution 32
python scripts/train_mesh_gcn.py  --epochs 30 --batch-size 16
python scripts/train_pointnet.py  --epochs 30 --num-points 1024
python scripts/compare.py --plot
```

Quick smoke test on a tiny subset (a few models per class):

```bash
python scripts/train_pointnet.py --limit-per-class 20 --epochs 2 --num-workers 0
```


## Notes on the three approaches

- **3D CNN (voxels).** The 128³ binvox grids are max-pooled down to 32³ once and
  cached. A compact VoxNet-style network (3 conv blocks + global pooling) keeps
  the memory footprint small enough for an 8 GB GPU.
- **Mesh GCN (PyTorch3D).** Each mesh is a graph (vertices = nodes, mesh edges =
  connectivity). Stacked `pytorch3d.ops.GraphConv` layers do 1-ring message
  passing on vertex position + normal features; a global mean+max readout feeds
  an MLP classifier. Meshes are normalized to the unit sphere and cached.
- **PointNet (point clouds).** 1024 points are uniformly sampled from each mesh
  surface (cached). The network uses input/feature T-Nets, shared per-point
  MLPs and symmetric max-pooling, exactly as in the original PointNet.
