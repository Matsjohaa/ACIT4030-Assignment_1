"""Triangle-mesh dataset for the PyTorch3D Graph Convolutional classifier."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from ..data import ModelRecord


def _normalize_vertices(verts: torch.Tensor) -> torch.Tensor:
    """Center at origin and scale to fit inside the unit sphere."""
    center = verts.mean(dim=0, keepdim=True)
    verts = verts - center
    scale = verts.norm(dim=1).max().clamp(min=1e-6)
    return verts / scale


class MeshDataset(Dataset):
    """Returns ``(verts, faces, label)`` tensors for one mesh.

    Meshes are loaded with :func:`pytorch3d.io.load_obj` (textures disabled for
    speed), normalized to the unit sphere and cached as ``.pt`` tensors. The
    per-mesh tensors are assembled into a batched ``Meshes`` object by
    :func:`collate_meshes`.
    """

    def __init__(
        self,
        records: Sequence[ModelRecord],
        cache_dir: Optional[str | Path] = None,
        max_faces: Optional[int] = None,
    ) -> None:
        self.records: List[ModelRecord] = list(records)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.max_faces = max_faces
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.records)

    def _cache_file(self, rec: ModelRecord) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        key = hashlib.md5(f"{rec.synset}_{rec.model_id}".encode()).hexdigest()
        return self.cache_dir / f"mesh_{key}.pt"

    def _load_mesh(self, rec: ModelRecord) -> Tuple[torch.Tensor, torch.Tensor]:
        cache_file = self._cache_file(rec)
        if cache_file is not None and cache_file.is_file():
            blob = torch.load(cache_file)
            return blob["verts"], blob["faces"]

        # Imported lazily so the rest of the package works without PyTorch3D.
        from pytorch3d.io import load_obj

        verts, faces, _ = load_obj(
            rec.obj_path,
            load_textures=False,
        )
        faces = faces.verts_idx
        verts = _normalize_vertices(verts)

        if self.max_faces is not None and faces.shape[0] > self.max_faces:
            perm = torch.randperm(faces.shape[0])[: self.max_faces]
            faces = faces[perm]

        if cache_file is not None:
            torch.save({"verts": verts, "faces": faces}, cache_file)
        return verts, faces

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        verts, faces = self._load_mesh(rec)
        return verts, faces, rec.label


def collate_meshes(batch):
    """Collate ``(verts, faces, label)`` items into a batched PyTorch3D Meshes.

    Returns ``(meshes, labels)``.
    """
    from pytorch3d.structures import Meshes

    verts_list = [b[0] for b in batch]
    faces_list = [b[1] for b in batch]
    labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
    meshes = Meshes(verts=verts_list, faces=faces_list)
    return meshes, labels
