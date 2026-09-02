"""Dataset indexing, class mapping and stratified train/val/test splitting.

The three classifiers all consume the *same* underlying list of models so that
their accuracies are directly comparable. This module walks the ShapeNetCore
folder once, records the path to each modality (mesh / voxels) and produces a
reproducible split.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ShapeNetCore synset (WordNet) ids present in this subset -> human readable name.
SYNSET_TO_NAME: Dict[str, str] = {
    "02808440": "bathtub",
    "02992529": "cellphone",
    "03046257": "clock",
    "03211117": "display",
    "03642806": "laptop",
}

# Deterministic class index ordering (sorted by synset id).
CLASS_SYNSETS: List[str] = sorted(SYNSET_TO_NAME.keys())
CLASS_NAMES: List[str] = [SYNSET_TO_NAME[s] for s in CLASS_SYNSETS]
SYNSET_TO_LABEL: Dict[str, int] = {s: i for i, s in enumerate(CLASS_SYNSETS)}
NUM_CLASSES: int = len(CLASS_SYNSETS)


@dataclass(frozen=True)
class ModelRecord:
    """A single 3D model with paths to each available modality."""

    model_id: str
    synset: str
    label: int
    obj_path: str
    voxel_path: Optional[str]

    @property
    def name(self) -> str:
        return SYNSET_TO_NAME[self.synset]


@dataclass
class ModelIndex:
    """Container for the full list of models plus split assignments."""

    records: List[ModelRecord]
    train: List[int]
    val: List[int]
    test: List[int]

    def subset(self, split: str) -> List[ModelRecord]:
        idxs = {"train": self.train, "val": self.val, "test": self.test}[split]
        return [self.records[i] for i in idxs]


def _find_model_files(model_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    """Return (obj_path, voxel_path) for a model folder, or Nones if missing."""
    models_dir = model_dir / "models"
    obj_path = models_dir / "model_normalized.obj"
    # Prefer the solid voxelization; fall back to the surface one.
    voxel_solid = models_dir / "model_normalized.solid.binvox"
    voxel_surface = models_dir / "model_normalized.surface.binvox"

    obj = obj_path if obj_path.is_file() else None
    if voxel_solid.is_file():
        voxel = voxel_solid
    elif voxel_surface.is_file():
        voxel = voxel_surface
    else:
        voxel = None
    return obj, voxel


def build_index(
    data_root: str | Path,
    require_voxels: bool = True,
    limit_per_class: Optional[int] = None,
) -> List[ModelRecord]:
    """Scan the ShapeNetCore subset and build a flat list of models.

    Args:
        data_root: path to ``Data/ShapeNetCore``.
        require_voxels: only keep models that have both a mesh and voxels so the
            three classifiers train on an identical set of shapes.
        limit_per_class: optionally cap the number of models per class (useful
            for quick smoke tests).
    """
    data_root = Path(data_root)
    records: List[ModelRecord] = []

    for synset in CLASS_SYNSETS:
        synset_dir = data_root / synset
        if not synset_dir.is_dir():
            continue
        kept = 0
        for model_dir in sorted(synset_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            obj, voxel = _find_model_files(model_dir)
            if obj is None:
                continue
            if require_voxels and voxel is None:
                continue
            records.append(
                ModelRecord(
                    model_id=model_dir.name,
                    synset=synset,
                    label=SYNSET_TO_LABEL[synset],
                    obj_path=str(obj),
                    voxel_path=str(voxel) if voxel is not None else None,
                )
            )
            kept += 1
            if limit_per_class is not None and kept >= limit_per_class:
                break

    return records


def split_records(
    records: Sequence[ModelRecord],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> ModelIndex:
    """Stratified reproducible split by class label."""
    rng = random.Random(seed)
    by_label: Dict[int, List[int]] = {}
    for i, rec in enumerate(records):
        by_label.setdefault(rec.label, []).append(i)

    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for label in sorted(by_label):
        idxs = by_label[label][:]
        rng.shuffle(idxs)
        n = len(idxs)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test_idx.extend(idxs[:n_test])
        val_idx.extend(idxs[n_test : n_test + n_val])
        train_idx.extend(idxs[n_test + n_val :])

    rng.shuffle(train_idx)
    return ModelIndex(
        records=list(records),
        train=train_idx,
        val=val_idx,
        test=test_idx,
    )


def load_or_build_index(
    data_root: str | Path,
    cache_path: str | Path,
    require_voxels: bool = True,
    limit_per_class: Optional[int] = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    rebuild: bool = False,
) -> ModelIndex:
    """Build the split once and cache it to JSON for reproducibility/speed."""
    cache_path = Path(cache_path)
    if cache_path.is_file() and not rebuild:
        with cache_path.open() as f:
            blob = json.load(f)
        records = [ModelRecord(**r) for r in blob["records"]]
        return ModelIndex(
            records=records,
            train=blob["train"],
            val=blob["val"],
            test=blob["test"],
        )

    records = build_index(
        data_root, require_voxels=require_voxels, limit_per_class=limit_per_class
    )
    index = split_records(
        records, val_frac=val_frac, test_frac=test_frac, seed=seed
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("w") as f:
        json.dump(
            {
                "records": [asdict(r) for r in index.records],
                "train": index.train,
                "val": index.val,
                "test": index.test,
            },
            f,
        )
    return index


def class_distribution(records: Sequence[ModelRecord]) -> Dict[str, int]:
    counts: Dict[str, int] = {name: 0 for name in CLASS_NAMES}
    for rec in records:
        counts[rec.name] += 1
    return counts
