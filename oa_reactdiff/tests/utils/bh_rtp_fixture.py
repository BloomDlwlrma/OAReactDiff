"""Shared fixtures/helpers for the bh-pilot core implementation tests.

``write_tiny_bh_rtp_v1`` writes a tiny synthetic ``bh_rtp.v1`` directory that mirrors
the real builder output schema (manifest.json keys, ``splits/{split}_coords.npz``
arrays ``ptr/atomic_numbers/r_pos/ts_pos/p_pos/component_mask/reactive_mask/...`` and
the ``reactions.parquet`` columns).  It is NOT real bh-pilot data -- only exercises
serialisation / shape / split logic for unit tests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Real builder canonical ts_class -> id mapping (note: not the order of the names).
BH_TS_CLASS_TO_ID: Dict[str, int] = {
    "OA-TS": 0,
    "RE-TS": 1,
    "DEP-TS-MTBD": 2,
    "DEP-TS-tBuO": 3,
    "BHE-TS": 4,
}
BH_TS_CLASSES = ["OA-TS", "RE-TS", "DEP-TS-MTBD", "DEP-TS-tBuO", "BHE-TS"]
BH_SYMBOLS = ["H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"]
BH_ATOMIC_NUMBERS = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 46, 53]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_tiny_bh_rtp_v1(
    root: Path,
    *,
    layout: str = "splits_dir",
    with_sha256: bool = True,
    reactions_per_split: int = 2,
    include_test: bool = True,
    endpoint_sources: Optional[Dict[str, List[Tuple[str, str]]]] = None,
    include_incomplete_train_row: bool = False,
    add_is_clean_column: bool = False,
) -> Dict[str, Any]:
    """Create a tiny synthetic ``bh_rtp.v1`` fixture directory inside pytest tmp_path.

    Mirrors the real builder schema:
      * ``splits/{split}_coords.npz`` with arrays ``ptr, atomic_numbers, r_pos,
        ts_pos, p_pos, component_mask (i1), reactive_mask (u1),
        atom_formal_charge_r, atom_formal_charge_p`` (no ``num_atoms`` / ``total_charge``
        in the npz -- ``num_atoms`` is derived from ``ptr``; charge lives in parquet);
      * ``reactions.jsonl`` (loader also accepts ``reactions.parquet`` / ``.csv``)
        with the builder columns;
      * ``manifest.json`` with ``schema``, ``element_vocabulary``, ``ts_classes``,
        ``ts_class_to_id``, ``condition_nf``, ``endpoint_tier``, ``counts``,
        ``splits`` (``reaction_counts``, ``ligand_counts``, ``cross_split_ligand_overlap``,
        ``total_cross_split_overlap``, ``files``) and ``files`` sha256 map.

    Clean-only policy hooks:
      * ``endpoint_sources`` maps a split name to a list of ``(r, p)`` endpoint-source
        tuples, one per reaction (default ``("pushoff", "restrained_fallback")``).
        Weak rows use ``"restrained_weak"`` / ``"failed"`` and are excluded by the
        default clean-only loader.
      * ``include_incomplete_train_row`` appends one extra train parquet row with
        ``coord_split_idx=-1``, ``is_double_ended_complete=False`` and
        ``endpoint_source_p="failed"`` that is NOT present in the npz (matching the
        20:21 final builder state).
      * ``add_is_clean_column`` adds an explicit boolean ``is_clean`` column to every
        row (as the later builder/React-OT contract will do).

    Each reaction has 4 atoms: H, C, N, Pd (indices 0..3).  ``reactive_mask`` marks
    atoms 0..1, ``component_mask`` labels atom 3 as component 1, and ``dative_edges``
    are the atom-index pair ``[[2, 3]]`` (N -> Pd).
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    atomic_numbers = np.array([1, 6, 7, 46], dtype=np.int16)  # H, C, N, Pd
    n_atoms = len(atomic_numbers)
    reactive_mask_one = np.array([1, 1, 0, 0], dtype=np.uint8)
    component_mask_one = np.array([0, 0, 0, 1], dtype=np.int8)
    formal_charge_one = np.array([0, 0, 0, 2], dtype=np.int8)
    rows: List[Dict[str, Any]] = []
    split_arrays: Dict[str, Dict[str, np.ndarray]] = {}
    CLEAN_SOURCES = {"pushoff", "restrained_fallback"}

    def _zero_com(p: np.ndarray) -> np.ndarray:
        return p - p.mean(axis=0, keepdims=True)

    def _kabsch_rotate(p: np.ndarray, rng_local) -> np.ndarray:
        q = rng_local.normal(size=(3, 3))
        u, _, vt = np.linalg.svd(q)
        if np.linalg.det(u @ vt) < 0:
            u[:, -1] *= -1
        rot = u @ vt
        return _zero_com(p @ rot.T + rng_local.normal(size=3) * 0.1)

    splits = ["train", "val"] + (["test"] if include_test else [])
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
        z_all = np.tile(atomic_numbers, K).astype(np.int16)
        reactive_all = np.tile(reactive_mask_one, K).astype(np.uint8)
        component_all = np.tile(component_mask_one, K).astype(np.int8)
        fcharge_all = np.tile(formal_charge_one, K).astype(np.int8)
        split_arrays[split] = {
            "ptr": ptr,
            "atomic_numbers": z_all,
            "r_pos": pos_r.astype(np.float32),
            "ts_pos": pos_ts.astype(np.float32),
            "p_pos": pos_p.astype(np.float32),
            "component_mask": component_all,
            "reactive_mask": reactive_all,
            "atom_formal_charge_r": fcharge_all,
            "atom_formal_charge_p": fcharge_all,
        }
        src_list = (endpoint_sources or {}).get(split)
        for k in range(K):
            ts_class = BH_TS_CLASSES[(s_idx * K + k) % len(BH_TS_CLASSES)]
            rid = f"bh_g{1000 + s_idx * K + k:05d}_{ts_class}_000"
            total_charge = int(charges[(s_idx + k) % 3])
            if src_list is not None:
                src_r, src_p = src_list[k % len(src_list)]
            else:
                src_r, src_p = "pushoff", "restrained_fallback"
            row = {
                "reaction_id": rid,
                "source_graph_id": 1000 + s_idx * K + k,
                "ligand_id": 100 + s_idx * K + k,
                "ligand_class": ["mono_P", "bis_P", "NHC", "mono_P_hetero"][
                    (s_idx * K + k) % 4
                ],
                "split": split,
                "ts_class": ts_class,
                "ts_class_id": BH_TS_CLASS_TO_ID[ts_class],
                "n_atoms": n_atoms,
                "total_charge": total_charge,
                "multiplicity": 1,
                "is_single_fragment_r": False,
                "is_single_fragment_p": False,
                "endpoint_tier": "xtb_relaxed_from_xtb_ts",
                "is_double_ended_complete": True,
                "r_provenance": "xtb_pushoff_relax",
                "ts_provenance": "bh_pilot_ts_seed",
                "p_provenance": "xtb_pushoff_relax",
                "ts_imag_freq_cm1": None,
                "r_energy_ha": -100.0,
                "ts_energy_ha": -99.9,
                "p_energy_ha": -100.1,
                "energy_r_minus_ts_ev": -2.7,
                "energy_p_minus_ts_ev": -5.4,
                "active_bond_pairs_json": json.dumps([[1, 2]]),
                # atom-index pairs (N index 2 -> Pd index 3)
                "dative_edges_json": json.dumps([[2, 3]]),
                "covalent_edges_r_json": json.dumps([[0, 1]]),
                "covalent_edges_p_json": json.dumps([[0, 1]]),
                "r_p_kabsch_rmsd": 0.5,
                "ts_r_kabsch_rmsd": 0.3,
                "ts_p_kabsch_rmsd": 0.4,
                "coord_split_idx": k,
                "source_sha256": "0" * 64,
                "endpoint_source_r": src_r,
                "endpoint_source_p": src_p,
                "component_mask_counts_json": json.dumps({"core": 3, "external": 1}),
                "reactive_atom_count": 2,
            }
            if add_is_clean_column:
                row["is_clean"] = bool(
                    row["is_double_ended_complete"]
                    and src_r in CLEAN_SOURCES
                    and src_p in CLEAN_SOURCES
                )
            rows.append(row)

    if include_incomplete_train_row:
        # One train parquet row not present in the npz: coord_split_idx=-1, failed P.
        incomplete = {
            "reaction_id": "bh_g99999_BHE-TS_999",
            "source_graph_id": 99999,
            "ligand_id": 199,
            "ligand_class": "mono_P",
            "split": "train",
            "ts_class": "BHE-TS",
            "ts_class_id": BH_TS_CLASS_TO_ID["BHE-TS"],
            "n_atoms": n_atoms,
            "total_charge": 0,
            "multiplicity": 1,
            "is_single_fragment_r": False,
            "is_single_fragment_p": False,
            "endpoint_tier": "incomplete",
            "is_double_ended_complete": False,
            "r_provenance": "xtb_pushoff_relax",
            "ts_provenance": "bh_pilot_ts_seed",
            "p_provenance": "xtb_failed",
            "ts_imag_freq_cm1": None,
            "r_energy_ha": -100.0,
            "ts_energy_ha": -99.9,
            "p_energy_ha": None,
            "energy_r_minus_ts_ev": -2.7,
            "energy_p_minus_ts_ev": None,
            "active_bond_pairs_json": json.dumps([[1, 2]]),
            "dative_edges_json": json.dumps([[2, 3]]),
            "covalent_edges_r_json": json.dumps([[0, 1]]),
            "covalent_edges_p_json": json.dumps([]),
            "r_p_kabsch_rmsd": None,
            "ts_r_kabsch_rmsd": None,
            "ts_p_kabsch_rmsd": None,
            "coord_split_idx": -1,
            "source_sha256": "0" * 64,
            "endpoint_source_r": "pushoff",
            "endpoint_source_p": "failed",
            "component_mask_counts_json": json.dumps({"core": 3, "external": 1}),
            "reactive_atom_count": 2,
        }
        if add_is_clean_column:
            incomplete["is_clean"] = False
        rows.append(incomplete)

    # Write split npz files per requested layout (real builder uses splits_dir).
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

    # Manifest table: JSONL fixture accepted by the loader helper (avoids a pyarrow
    # dependency in minimal test envs); the real builder writes reactions.parquet.
    manifest_table = root / "reactions.jsonl"
    with open(manifest_table, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    # Builder semantics: splits.reaction_counts counts COMPLETE rows (addressable,
    # coord_split_idx >= 0); counts.total_rows counts all parquet rows.
    reaction_counts = {s: reactions_per_split for s in ("train", "val", "test")}
    if not include_test:
        reaction_counts["test"] = 0
    n_complete = sum(1 for r in rows if r.get("coord_split_idx", 0) >= 0)
    n_incomplete = len(rows) - n_complete
    ligand_counts = {s: reactions_per_split for s in ("train", "val")}
    if include_test:
        ligand_counts["test"] = reactions_per_split
    manifest: Dict[str, Any] = {
        "schema": "bh_rtp.v1",
        "generated_by": "tests/fixture",
        "element_vocabulary": {
            "symbols": list(BH_SYMBOLS),
            "atomic_numbers": list(BH_ATOMIC_NUMBERS),
            "atom_mapping": {str(z): idx for idx, z in enumerate(BH_ATOMIC_NUMBERS)},
        },
        "ts_classes": list(BH_TS_CLASSES),
        "ts_class_to_id": dict(BH_TS_CLASS_TO_ID),
        "condition_nf": 6,
        "endpoint_tier": "xtb_relaxed_from_xtb_ts",
        "counts": {
            "total_rows": len(rows),
            "complete_rows": n_complete,
            "incomplete_rows": n_incomplete,
        },
        "splits": {
            "policy": "inherited ligand-grouped bh-pilot split (upstream 116/19/11 ligands)",
            "reaction_counts": reaction_counts,
            "ligand_counts": ligand_counts,
            "cross_split_ligand_overlap": {"train_and_val": 0, "train_and_test": 0, "val_and_test": 0},
            "total_cross_split_overlap": 0,
            "files": [
                str(p.relative_to(root)).replace("\\", "/") for p in npz_paths.values()
            ],
        },
        "files": {},
    }
    if with_sha256:
        for path in npz_paths.values():
            rel = str(path.relative_to(root)).replace("\\", "/")
            manifest["files"][rel] = {"sha256": _sha256(path), "bytes": path.stat().st_size}
        manifest["files"]["reactions.jsonl"] = {
            "sha256": _sha256(manifest_table),
            "bytes": manifest_table.stat().st_size,
        }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"root": root, "manifest": manifest, "npz_paths": npz_paths, "table": manifest_table}
