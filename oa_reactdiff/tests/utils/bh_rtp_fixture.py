"""Shared fixtures/helpers for the bh-pilot core implementation tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_tiny_bh_rtp_v1(
    root: Path,
    *,
    layout: str = "flat",
    with_sha256: bool = True,
    reactions_per_split: int = 2,
) -> Dict[str, Any]:
    """Create a tiny synthetic ``bh_rtp.v1`` fixture directory inside pytest tmp_path.

    Not real bh-pilot data -- only exercises serialisation/shape/split logic.
    Each reaction has 4 atoms (H, C, N, Pd) for 3 fragments; the R and P coordinates
    are Kabsch-aligned rotations/translations of the TS frame and zero-COM.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    atomic_numbers = np.array([1, 6, 7, 46], dtype=np.int16)  # H, C, N, Pd
    n_atoms = len(atomic_numbers)
    rows: List[Dict[str, Any]] = []
    split_arrays: Dict[str, Dict[str, np.ndarray]] = {}

    def _zero_com(p: np.ndarray) -> np.ndarray:
        return p - p.mean(axis=0, keepdims=True)

    def _kabsch_rotate(p: np.ndarray, rng_local) -> np.ndarray:
        q = rng_local.normal(size=(3, 3))
        u, _, vt = np.linalg.svd(q)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rot = u @ vt
        return _zero_com(p @ rot.T + rng_local.normal(size=3) * 0.1)

    splits = ("train", "val", "test")
    ts_classes = ["OA-TS", "DEP-TS-MTBD", "DEP-TS-tBuO", "RE-TS", "BHE-TS"]
    charges = [-1, 0, 1]
    for s_idx, split in enumerate(splits):
        K = reactions_per_split
        M = K * n_atoms
        pos_ts = np.stack([_zero_com(rng.normal(size=(n_atoms, 3)) * 1.7) for _ in range(K)]).reshape(M, 3)
        pos_r = np.concatenate(
            [_kabsch_rotate(pos_ts[k * n_atoms : (k + 1) * n_atoms], rng) for k in range(K)]
        )
        pos_p = np.concatenate(
            [_kabsch_rotate(pos_ts[k * n_atoms : (k + 1) * n_atoms], rng) for k in range(K)]
        )
        ptr = np.arange(0, M + 1, n_atoms, dtype=np.int64)
        num_atoms = np.full(K, n_atoms, dtype=np.int32)
        z_all = np.tile(atomic_numbers, K).astype(np.int16)
        split_arrays[split] = {
            "ptr": ptr,
            "num_atoms": num_atoms,
            "atomic_numbers": z_all,
            "pos_r": pos_r.astype(np.float32),
            "pos_ts": pos_ts.astype(np.float32),
            "pos_p": pos_p.astype(np.float32),
            "total_charge": np.array([charges[(s_idx + k) % 3] for k in range(K)], dtype=np.int8),
            "multiplicity": np.ones(K, dtype=np.int8),
            "single_fragment": np.zeros(K, dtype=np.int8),
        }
        for k in range(K):
            rid = f"{split}_{k}"
            rows.append(
                {
                    "reaction_id": rid,
                    "split": split,
                    "ts_class": ts_classes[(s_idx * K + k) % len(ts_classes)],
                    "ts_class_id": (s_idx * K + k) % len(ts_classes),
                    "n_atoms": n_atoms,
                    "total_charge": int(charges[(s_idx + k) % 3]),
                    "graph_id": f"g_{rid}",
                    "ligand_id": f"lig_{split}_{k}",
                    "reactive_atom_indexes": [0, 1],
                    "component_mask": [0, 0, 0, 1],
                    "dative_edges_json": json.dumps([[7, 46]]),
                    "endpoint_tier": "double_ended",
                    "is_double_ended_complete": True,
                    "reactive_mask": [True, True, False, False],
                }
            )

    # Write split npz files per requested layout.
    npz_paths: Dict[str, Path] = {}
    for split, arrays in split_arrays.items():
        if layout == "splits_dir":
            target = root / "splits" / f"{split}_coords.npz"
        elif layout == "split_npz":
            target = root / "splits" / f"{split}.npz"
        else:
            target = root / f"{split}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, **arrays)
        npz_paths[split] = target

    # Manifest table: JSONL fixture accepted by loader helper (avoids pyarrow dependency
    # in minimal test envs); also write reactions.parquet if pandas/pyarrow exist.
    manifest_table = root / "reactions.jsonl"
    with open(manifest_table, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    manifest: Dict[str, Any] = {
        "schema_version": "bh_rtp.v1",
        "num_reactions": len(rows),
        "split_counts": {s: reactions_per_split for s in splits},
        "reaction_ids": {s: [r["reaction_id"] for r in rows if r["split"] == s] for s in splits},
        "quality_gates": {"ligand_leakage": 0},
        "files": {},
    }
    if with_sha256:
        for split, path in npz_paths.items():
            rel = str(path.relative_to(root)).replace("\\", "/")
            manifest["files"][rel] = {"sha256": _sha256(path)}
        manifest["files"]["reactions.jsonl"] = {"sha256": _sha256(manifest_table)}
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"root": root, "manifest": manifest, "npz_paths": npz_paths, "table": manifest_table}
