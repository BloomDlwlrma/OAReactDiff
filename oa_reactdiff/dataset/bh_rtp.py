"""Shared ``bh_rtp.v1`` paired (R, TS, P) reaction dataset for OAReactDiff.

On-disk layout (produced externally by the ``bh_rtp.v1`` builder; binaries gitignored)::

    <data_dir>/
      manifest.json            # schema/version, split counts, per-file sha256, provenance
      reactions.parquet        # one row per reaction (see REQUIRED_COLUMNS)
      train.npz  val.npz  test.npz    # OR  splits/{train,val,test}_coords.npz

Each split ``.npz`` is Ragged-CSR float32 with keys:

* ``ptr`` ``int64 (K + 1)``           CSR atom offsets
* ``num_atoms`` ``int32 (K,)``        N_k = ptr[k+1] - ptr[k] (identical for R/TS/P)
* ``atomic_numbers`` ``int16 (M,)``   atomic number Z in the 12-element bh vocabulary
* ``pos_r``, ``pos_ts``, ``pos_p``    ``float32 (M, 3)`` zero-COM, 1:1 atom-mapped,
                                      Kabsch-aligned coordinates
* ``total_charge`` ``int8 (K,)``      net molecular charge (-> ``condition``)
* ``multiplicity`` ``int8 (K,)``
* ``single_fragment`` ``int8 (K,)``

The loader supports two split-file naming conventions at the config boundary
(:func:`resolve_split_npz_paths`) and keeps the locked zero-leakage ``116/19/11``
ligand-grouped split unchanged: it never reshuffles or re-splits rows.  It refuses
to load any file whose sha256 does not match ``manifest.json``.

The loader is intentionally lightweight at import time (numpy only) so it can be
imported before PyTorch/PyG are available.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from oa_reactdiff.dataset.elements import (
    BH_ATOM_MAPPING,
    BH_ATOMIC_NUMBERS,
    DEFAULT_CHARGE_MODE,
    encode_element_features,
    validate_charge_mode,
)

# Split names locked by the bh-pilot convention.
BH_SPLITS: Tuple[str, ...] = ("train", "val", "test")
# Expected ligand-grouped split counts (116/19/11 ligands) and 250 held-out test TS seeds.
EXPECTED_SPLIT_TS_COUNTS: Dict[str, int] = {"train": 1642, "val": 301, "test": 250}
EXPECTED_LIGAND_SPLIT_COUNTS: Dict[str, int] = {"train": 116, "val": 19, "test": 11}

# Optional / recommended manifest + reactions.parquet columns (from the bh_rtp.v1 proposal).
# Missing optional manifest columns are handled with explicit defaults; the positional
# chemistry columns below are validated when present.
REQUIRED_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "reaction_id",
    "split",
    "ts_class",
    "n_atoms",
    "total_charge",
)
OPTIONAL_MANIFEST_COLUMNS: Tuple[str, ...] = (
    "ts_class_id",
    "graph_id",
    "paired_graph_id",
    "ligand_id",
    "ligand_class",
    "dative_edges_json",
    "reactive_atom_indexes",
    "reactive_atom_detail_json",
    "pairing_tier",
    "endpoint_tier",
    "is_double_ended_complete",
    "component_mask",
    "endpoint_provenance_r",
    "endpoint_provenance_p",
    "kabsch_rmsd_r_ts",
    "kabsch_rmsd_p_ts",
    "smiles_r",
    "smiles_ts",
    "smiles_p",
    "leaving_group",
    "base_species",
    "zero_arrows_verified",
    "opt_conv_tier",
    "ts_status",
    "dataset_gate",
)

# Canonical TS class vocabulary (5 bh-pilot elementary steps).
BH_TS_CLASSES: Tuple[str, ...] = (
    "OA-TS",
    "DEP-TS-MTBD",
    "DEP-TS-tBuO",
    "RE-TS",
    "BHE-TS",
)
_BH_DEFAULT_TS_CLASS_MAP: Dict[str, int] = {
    name: idx for idx, name in enumerate(BH_TS_CLASSES)
}

# Endpoint-tier ordering: index 0 = highest-quality / most complete double-ended pair.
BH_ENDPOINT_TIERS: Tuple[str, ...] = (
    "double_ended",
    "single_ended",
    "ts_only",
)
_BH_DEFAULT_ENDPOINT_TIER_MAP: Dict[str, int] = {
    name: idx for idx, name in enumerate(BH_ENDPOINT_TIERS)
}


class BHRtpSchemaError(ValueError):
    """Raised when a bh_rtp.v1 manifest/split file violates the schema or sha256."""


def resolve_split_npz_paths(
    data_dir: str | os.PathLike,
    split: str,
    split_layout: str = "auto",
) -> Path:
    """Resolve the ``.npz`` path for ``split`` under ``data_dir``.

    Supported layouts:

    * ``"flat"``: ``<data_dir>/{split}.npz``
    * ``"splits_dir"``: ``<data_dir>/splits/{split}_coords.npz``
    * ``"split_npz"``: ``<data_dir>/splits/{split}.npz``
    * ``"auto"`` (default): picks the first existing candidate in the order
      flat / splits/{split}_coords.npz / splits/{split}.npz.

    Raises ``FileNotFoundError`` if no candidate exists.
    """
    root = Path(data_dir)
    if split_layout == "auto":
        candidates = [
            root / f"{split}.npz",
            root / "splits" / f"{split}_coords.npz",
            root / "splits" / f"{split}.npz",
            root / f"{split}_coords.npz",
        ]
    elif split_layout == "flat":
        candidates = [root / f"{split}.npz"]
    elif split_layout == "splits_dir":
        candidates = [root / "splits" / f"{split}_coords.npz"]
    elif split_layout == "split_npz":
        candidates = [root / "splits" / f"{split}.npz"]
    else:
        raise ValueError(
            f"Unknown split_layout {split_layout!r}; expected auto/flat/splits_dir/split_npz"
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No {split} split .npz found under {root}; tried {[str(c) for c in candidates]}"
    )


def sha256_file(path: str | os.PathLike, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_checksums(manifest: Dict[str, Any]) -> Dict[str, str]:
    """Collect filename -> sha256 from manifest.json (supports several shapes)."""
    checksums: Dict[str, str] = {}
    candidates = [manifest.get("sha256"), manifest.get("files"), manifest.get("checksums")]
    for block in candidates:
        if isinstance(block, dict):
            for key, value in block.items():
                if isinstance(value, str) and len(value) == 64:
                    checksums[str(key)] = value.lower()
                elif isinstance(value, dict):
                    digest = value.get("sha256") or value.get("sha256sum")
                    if isinstance(digest, str) and len(digest) == 64:
                        checksums[str(key)] = digest.lower()
    return checksums


def _lookup_checksum(checksums: Dict[str, str], path: Path, root: Path) -> Optional[str]:
    keys = [
        path.name,
        str(path.relative_to(root)).replace(os.sep, "/"),
        f"splits/{path.name}",
        "reactions.parquet" if path.name == "reactions.parquet" else path.name,
    ]
    for key in keys:
        if key in checksums:
            return checksums[key]
    return None


def _load_manifest(data_dir: str | os.PathLike) -> Dict[str, Any]:
    manifest_path = Path(data_dir) / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"bh_rtp.v1 manifest.json not found at {manifest_path}")
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise BHRtpSchemaError("manifest.json must be a JSON object")
    schema = manifest.get("schema_version") or manifest.get("schema")
    if schema is not None and not str(schema).startswith("bh_rtp.v1"):
        raise BHRtpSchemaError(
            f"Unsupported bh_rtp schema_version {schema!r}; expected 'bh_rtp.v1'"
        )
    return manifest


def _check_sha256(path: Path, manifest: Dict[str, Any], root: Path) -> None:
    checksums = _manifest_checksums(manifest)
    expected = _lookup_checksum(checksums, path, root)
    if expected is None:
        entry = _manifest_file_entry(manifest, path, root)
        if entry is not None:
            expected = entry.get("sha256")
    if expected is None:
        return  # manifest carries no checksum for this file (e.g. unit fixtures)
    actual = sha256_file(path)
    if actual.lower() != str(expected).lower():
        raise BHRtpSchemaError(
            f"sha256 mismatch for {path}: manifest={expected} actual={actual}"
        )


def _manifest_file_entry(manifest: Dict[str, Any], path: Path, root: Path) -> Optional[Dict[str, Any]]:
    files = manifest.get("files")
    if not isinstance(files, dict):
        return None
    for key in (path.name, str(path.relative_to(root)).replace(os.sep, "/")):
        value = files.get(key)
        if isinstance(value, dict):
            return value
    return None


def _read_manifest_table(data_dir: Path) -> List[Dict[str, Any]]:
    """Read reactions manifest table (parquet by default, CSV/JSONL accepted for fixtures)."""
    parquet_path = data_dir / "reactions.parquet"
    csv_path = data_dir / "reactions.csv"
    jsonl_path = data_dir / "reactions.jsonl"
    if parquet_path.is_file():
        try:
            import pandas as pd

            df = pd.read_parquet(parquet_path)
        except ImportError as exc:  # pragma: no cover - depends on host env
            raise BHRtpSchemaError(
                "pandas/pyarrow is required to read reactions.parquet"
            ) from exc
        return df.to_dict(orient="records")
    if jsonl_path.is_file():
        with open(jsonl_path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    if csv_path.is_file():
        import csv

        with open(csv_path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise FileNotFoundError(
        f"None of reactions.parquet / reactions.jsonl / reactions.csv found in {data_dir}"
    )


def _json_cell(value: Any) -> Any:
    """Parse JSON-encoded manifest cells (parquet may give str, list, dict or None)."""
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if isinstance(value, (list, dict, tuple)):
        return value
    if isinstance(value, (bytes, bytearray)):
        value = value.decode("utf-8")
    if isinstance(value, str):
        text = value.strip()
        if text == "":
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return value
    return value


def _parse_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y"):
        return True
    if text in ("false", "0", "no", "n", "", "none", "nan"):
        return False
    return default


def _parse_int_list(value: Any) -> List[int]:
    parsed = _json_cell(value)
    if parsed is None:
        return []
    if isinstance(parsed, (int, np.integer)):
        return [int(parsed)]
    if isinstance(parsed, (list, tuple, np.ndarray)):
        return [int(x) for x in parsed]
    if isinstance(parsed, str):
        text = parsed.strip().strip("[]")
        if not text:
            return []
        try:
            return [int(float(x)) for x in text.replace(";", ",").split(",") if x.strip()]
        except ValueError:
            return []
    return []


@dataclass
class BhReactionRecord:
    """Parsed per-reaction metadata exposed alongside the collated tensors."""

    reaction_id: str
    split: str
    ts_class: str
    ts_class_id: int
    n_atoms: int
    total_charge: int
    multiplicity: int = 1
    single_fragment: int = 0
    endpoint_tier: str = "double_ended"
    is_double_ended_complete: bool = True
    dative_edges: List[Any] = field(default_factory=list)
    reactive_mask: List[bool] = field(default_factory=list)
    component_mask: List[int] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


class ProcessedBHReaction:
    """``bh_rtp.v1`` dataset adapter (Sampler-compatible: ``__len__``/``__getitem__``).

    ``__getitem__(idx)`` returns a dict with per-fragment ``pos_{f}``, ``one_hot_{f}``,
    ``charge_{f}``, ``size_{f}``, ``mask_{f}`` and ``condition`` ``(1, 1)`` tensors
    (identical layout to ``BaseDataset`` subclasses so ``BaseDataset.collate_fn``
    works unchanged), plus per-reaction metadata:

    * ``ts_class_id`` ``int`` (0..4)
    * ``reactive_mask`` ``bool (3N,)`` (``True`` for reaction-core atoms, repeated on
      each fragment)
    * ``component_mask`` ``int (3N,)`` (0 for atoms in the primary reactive complex,
      1.. for spectator / counter-ion fragments, repeated on each fragment)
    * ``dative_edges_json`` ``str`` (JSON-encoded atomic-number-pair list)
    * ``endpoint_tier`` ``int`` (index into ``BH_ENDPOINT_TIERS``)
    * ``is_double_ended_complete`` ``bool``
    * ``reaction_id`` (kept on the record; not collated)
    """

    def __init__(
        self,
        data_dir: str | os.PathLike,
        split: str = "train",
        split_layout: str = "auto",
        charge_mode: str = DEFAULT_CHARGE_MODE,
        atom_mapping: Optional[Dict[int, int]] = None,
        center: bool = True,
        strict_sha256: bool = True,
        strict_schema: bool = True,
        device: Any = "cpu",
        ts_class_map: Optional[Dict[str, int]] = None,
        endpoint_tier_map: Optional[Dict[str, int]] = None,
        selected_indices: Optional[Sequence[int]] = None,
        return_metadata: bool = True,
        **kwargs,
    ) -> None:
        import torch  # local import keeps numpy-only helpers importable

        if split not in BH_SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {BH_SPLITS}")
        self.data_dir = Path(data_dir)
        self.split = split
        self.split_layout = split_layout
        self.charge_mode = validate_charge_mode(charge_mode)
        self.atom_mapping = dict(atom_mapping) if atom_mapping is not None else dict(BH_ATOM_MAPPING)
        self.center = center
        self.device = torch.device(device)
        self.return_metadata = return_metadata
        self.ts_class_map = ts_class_map or _BH_DEFAULT_TS_CLASS_MAP
        self.endpoint_tier_map = endpoint_tier_map or _BH_DEFAULT_ENDPOINT_TIER_MAP
        self.n_fragments = 3

        self.manifest = _load_manifest(self.data_dir)
        self._validate_manifest_split_counts()
        if strict_sha256:
            manifest_path = self.data_dir / "manifest.json"
            checksums = _manifest_checksums(self.manifest)
            if _lookup_checksum(checksums, manifest_path, self.data_dir) is not None:
                _check_sha256(manifest_path, self.manifest, self.data_dir)

        self.npz_path = resolve_split_npz_paths(self.data_dir, split, split_layout)
        if strict_sha256:
            _check_sha256(self.npz_path, self.manifest, self.data_dir)
        parquet_candidates = [
            self.data_dir / "reactions.parquet",
            self.data_dir / "reactions.jsonl",
            self.data_dir / "reactions.csv",
        ]
        if strict_sha256:
            for candidate in parquet_candidates:
                if candidate.is_file() and _lookup_checksum(
                    _manifest_checksums(self.manifest), candidate, self.data_dir
                ) is not None:
                    _check_sha256(candidate, self.manifest, self.data_dir)

        self.arrays = self._load_split_npz(self.npz_path, strict_schema)
        self.n_samples = int(self.arrays["num_atoms"].shape[0])
        self._rows = self._load_rows_for_split(self.n_samples, strict_schema)

        if selected_indices is not None:
            self._selection = [int(i) for i in selected_indices]
        else:
            self._selection = list(range(self.n_samples))

        # Eagerly build per-sample torch tensors (same storage pattern as BaseDataset).
        self._build_tensors()

    # ------------------------------------------------------------------ validation
    def _validate_manifest_split_counts(self) -> None:
        """Refuse a manifest that reports empty splits or non-zero ligand leakage.

        The loader never reshuffles or re-partitions: zero-leakage ``116/19/11``
        ligand splits are produced by the ``bh_rtp.v1`` builder and verified here
        against the manifest's own quality gates.
        """
        declared = self.manifest.get("split_counts")
        if isinstance(declared, dict):
            for split in BH_SPLITS:
                if split in declared and int(declared[split]) <= 0:
                    raise BHRtpSchemaError(f"Empty declared split {split}")
        quality = self.manifest.get("quality_gates") or {}
        if isinstance(quality, dict):
            leakage = quality.get("ligand_leakage")
            if isinstance(leakage, int) and leakage != 0:
                raise BHRtpSchemaError(
                    f"Manifest reports non-zero ligand leakage: {leakage}"
                )

    @staticmethod
    def _load_split_npz(path: Path, strict_schema: bool) -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: np.asarray(f[k]) for k in f.files}
        required = ("ptr", "num_atoms", "atomic_numbers", "pos_r", "pos_ts", "pos_p")
        missing = [k for k in required if k not in arrays]
        if missing:
            raise BHRtpSchemaError(f"{path} is missing required arrays: {missing}")
        ptr = arrays["ptr"]
        num_atoms = arrays["num_atoms"]
        if ptr.shape != (num_atoms.shape[0] + 1,):
            raise BHRtpSchemaError(
                f"ptr shape {ptr.shape} inconsistent with num_atoms {num_atoms.shape}"
            )
        if int(ptr[0]) != 0 or int(ptr[-1]) != int(num_atoms.sum()):
            raise BHRtpSchemaError("ptr must start at 0 and end at sum(num_atoms)")
        for key in ("pos_r", "pos_ts", "pos_p"):
            if arrays[key].shape != (int(ptr[-1]), 3):
                raise BHRtpSchemaError(
                    f"{key} shape {arrays[key].shape} != ({int(ptr[-1])}, 3)"
                )
        if arrays["atomic_numbers"].shape != (int(ptr[-1]),):
            raise BHRtpSchemaError("atomic_numbers shape mismatch")
        unknown = sorted(
            set(int(z) for z in np.unique(arrays["atomic_numbers"]))
            - set(int(z) for z in BH_ATOMIC_NUMBERS)
        )
        if unknown:
            raise BHRtpSchemaError(f"Unknown atomic numbers in {path}: {unknown}")
        return arrays

    def _load_rows_for_split(self, n_samples: int, strict_schema: bool) -> List[Dict[str, Any]]:
        table = _read_manifest_table(self.data_dir)
        if isinstance(self.manifest.get("num_reactions"), int):
            declared = int(self.manifest["num_reactions"])
            if declared != len(table):
                raise BHRtpSchemaError(
                    f"manifest num_reactions={declared} != reactions table rows={len(table)}"
                )
        rows = [row for row in table if str(row.get("split", "")) == self.split]
        if len(rows) != n_samples:
            raise BHRtpSchemaError(
                f"reactions table has {len(rows)} rows for split {self.split!r} "
                f"but {self.npz_path} has {n_samples} reactions (order must match "
                "manifest.json reaction_ids)"
            )
        # Preserve the exact manifest order (no reshuffle): if manifest carries an
        # explicit reaction_ids list for this split, verify agreement.
        declared_ids = self.manifest.get("reaction_ids")
        if isinstance(declared_ids, dict) and isinstance(declared_ids.get(self.split), list):
            expected_ids = [str(x) for x in declared_ids[self.split]]
            actual_ids = [str(row.get("reaction_id")) for row in rows]
            if expected_ids != actual_ids:
                raise BHRtpSchemaError(
                    "reactions.parquet row order does not match manifest.json reaction_ids "
                    f"for split {self.split!r}"
                )
        return rows

    # ------------------------------------------------------------------ tensors
    def _build_tensors(self) -> None:
        import torch

        arrays = self.arrays
        ptr = arrays["ptr"].astype(np.int64)
        atomic_numbers = arrays["atomic_numbers"].astype(np.int64)
        pos_by_fragment = {
            0: arrays["pos_r"].astype(np.float32),
            1: arrays["pos_ts"].astype(np.float32),
            2: arrays["pos_p"].astype(np.float32),
        }
        self.data: Dict[str, Any] = {
            f"{name}_{frag}": [] for frag in range(3) for name in ("size", "pos", "one_hot", "charge", "mask")
        }
        self.data["condition"] = []
        self.records: List[BhReactionRecord] = []

        for local_idx, sample_idx in enumerate(self._selection):
            row = self._rows[sample_idx]
            start, end = int(ptr[sample_idx]), int(ptr[sample_idx + 1])
            n = end - start
            if n <= 0:
                raise BHRtpSchemaError(f"Reaction {row.get('reaction_id')} has zero atoms")
            z = atomic_numbers[start:end]
            features = encode_element_features(
                z, charge_mode=self.charge_mode, atom_mapping=self.atom_mapping, dtype=torch.float32
            ).to(self.device)
            one_hot = features[:, :-1].long()
            charge = features[:, -1:].to(self.device)

            total_charge = int(row.get("total_charge", arrays["total_charge"][sample_idx]))
            condition = torch.tensor([[float(total_charge)]], dtype=torch.float32, device=self.device)

            reactive_mask = self._row_reactive_mask(row, n)
            component_mask = self._row_component_mask(row, n)
            ts_class = str(row.get("ts_class", BH_TS_CLASSES[0]))
            ts_class_id = self._row_ts_class_id(row, ts_class)
            endpoint_tier = str(row.get("endpoint_tier", "double_ended"))
            endpoint_tier_id = self._row_endpoint_tier_id(row, endpoint_tier)
            dative_edges = self._row_dative_edges(row)
            is_double_ended = self._row_is_double_ended(row, endpoint_tier)

            for frag in range(3):
                pos_np = pos_by_fragment[frag][start:end].astype(np.float32, copy=True)
                pos = torch.from_numpy(pos_np).to(self.device)
                if self.center:
                    pos = pos - pos.mean(dim=0, keepdim=True)
                self.data[f"size_{frag}"].append(
                    torch.tensor(n, dtype=torch.int64, device=self.device)
                )
                self.data[f"pos_{frag}"].append(pos)
                self.data[f"one_hot_{frag}"].append(one_hot.clone())
                self.data[f"charge_{frag}"].append(charge.clone())
                self.data[f"mask_{frag}"].append(
                    torch.zeros(n, dtype=torch.int64, device=self.device)
                )
            self.data["condition"].append(condition)

            if self.return_metadata:
                self.data.setdefault("ts_class_id", []).append(
                    torch.tensor(ts_class_id, dtype=torch.long, device=self.device)
                )
                self.data.setdefault("reactive_mask", []).append(
                    torch.tensor(reactive_mask * 3, dtype=torch.bool, device=self.device)
                )
                self.data.setdefault("component_mask", []).append(
                    torch.tensor(component_mask * 3, dtype=torch.int64, device=self.device)
                )
                self.data.setdefault("dative_edges_json", []).append(
                    json.dumps(dative_edges, separators=(",", ":"))
                )
                self.data.setdefault("endpoint_tier", []).append(
                    torch.tensor(endpoint_tier_id, dtype=torch.long, device=self.device)
                )
                self.data.setdefault("is_double_ended_complete", []).append(
                    torch.tensor(bool(is_double_ended), dtype=torch.bool, device=self.device)
                )

            self.records.append(
                BhReactionRecord(
                    reaction_id=str(row.get("reaction_id", sample_idx)),
                    split=self.split,
                    ts_class=ts_class,
                    ts_class_id=ts_class_id,
                    n_atoms=n,
                    total_charge=total_charge,
                    multiplicity=int(row.get("multiplicity", 1) or 1),
                    single_fragment=int(row.get("single_fragment", 0) or 0),
                    endpoint_tier=endpoint_tier,
                    is_double_ended_complete=bool(is_double_ended),
                    dative_edges=dative_edges,
                    reactive_mask=reactive_mask,
                    component_mask=component_mask,
                    extra={
                        "ligand_id": row.get("ligand_id"),
                        "graph_id": row.get("graph_id"),
                        "ts_class": ts_class,
                    },
                )
            )

    def _row_reactive_mask(self, row: Dict[str, Any], n: int) -> List[bool]:
        mask = [False] * n
        for idx in _parse_int_list(row.get("reactive_atom_indexes")):
            if 0 <= idx < n:
                mask[idx] = True
            else:
                raise BHRtpSchemaError(
                    f"reactive_atom_indexes entry {idx} out of range for n_atoms={n}"
                )
        return mask

    def _row_component_mask(self, row: Dict[str, Any], n: int) -> List[int]:
        parsed = _json_cell(row.get("component_mask"))
        if isinstance(parsed, (list, tuple)) and len(parsed) == n:
            return [int(x) for x in parsed]
        return [0] * n

    def _row_ts_class_id(self, row: Dict[str, Any], ts_class: str) -> int:
        value = row.get("ts_class_id")
        if value is not None and not (isinstance(value, float) and np.isnan(value)):
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
        return int(self.ts_class_map.get(ts_class, 0))

    def _row_endpoint_tier_id(self, row: Dict[str, Any], endpoint_tier: str) -> int:
        if endpoint_tier in self.endpoint_tier_map:
            return int(self.endpoint_tier_map[endpoint_tier])
        return 0

    def _row_dative_edges(self, row: Dict[str, Any]) -> List[Any]:
        parsed = _json_cell(row.get("dative_edges_json"))
        if parsed is None:
            return []
        if isinstance(parsed, list):
            return parsed
        return [parsed]

    def _row_is_double_ended(self, row: Dict[str, Any], endpoint_tier: str) -> bool:
        if "is_double_ended_complete" in row:
            return _parse_bool(row.get("is_double_ended_complete"), default=False)
        return endpoint_tier == "double_ended"

    # ------------------------------------------------------------------ Dataset API
    def __len__(self) -> int:
        return len(self._selection)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Selection is applied eagerly in _build_tensors, so the data lists are
        # already indexed 0..len(selection)-1.
        return {k: v[idx] for k, v in self.data.items()}

    @staticmethod
    def collate_fn(batch):
        """Collate per-sample dicts into ``(representations, conditions)``.

        Mirrors ``BaseDataset.collate_fn`` (so ``DDPMModule.compute_loss`` consumes it
        unchanged).  Per-atom metadata (``reactive_mask``, ``component_mask``) is
        concatenated across the batch like other per-atom fields; per-reaction
        metadata is returned by :meth:`collate_with_metadata`.
        """
        from oa_reactdiff.dataset.base_dataset import BaseDataset

        representations, conditions = BaseDataset.collate_fn(batch)
        if isinstance(conditions, dict):
            conditions = conditions["condition"]
        return representations, conditions

    @staticmethod
    def collate_with_metadata(batch):
        """Collate including a batched ``metadata`` dict for evaluation."""
        import torch

        representations, conditions = ProcessedBHReaction.collate_fn(batch)
        metadata: Dict[str, Any] = {}
        if "ts_class_id" in batch[0]:
            device = batch[0]["ts_class_id"].device
            metadata["ts_class_id"] = torch.stack(
                [x["ts_class_id"].to(device) for x in batch], dim=0
            ).long()
            metadata["endpoint_tier"] = torch.stack(
                [x["endpoint_tier"].to(device) for x in batch], dim=0
            ).long()
            metadata["is_double_ended_complete"] = torch.stack(
                [x["is_double_ended_complete"].to(device) for x in batch], dim=0
            ).bool()
            metadata["dative_edges_json"] = [x["dative_edges_json"] for x in batch]
            # Per-atom metadata concatenated across the batch, matching the
            # `representations` concatenation order (fragment-major).  Each sample's
            # metadata has length 3N (R, TS, P copies of the same N-atom mask).
            metadata["reactive_mask_fragments"] = [
                _concat_fragment_metadata(batch, "reactive_mask", frag) for frag in range(3)
            ]
        return representations, conditions, metadata


def _concat_fragment_metadata(batch: List[Dict[str, Any]], key: str, frag: int) -> Any:
    """Concatenate the ``frag``-th fragment slice of per-sample ``3N`` metadata."""
    import torch

    parts = []
    for sample in batch:
        total = int(sample[key].numel())
        n = total // 3
        parts.append(sample[key][frag * n : (frag + 1) * n])
    return torch.cat(parts, dim=0)


__all__ = [
    "BH_SPLITS",
    "BH_TS_CLASSES",
    "BH_ENDPOINT_TIERS",
    "EXPECTED_SPLIT_TS_COUNTS",
    "EXPECTED_LIGAND_SPLIT_COUNTS",
    "BHRtpSchemaError",
    "BhReactionRecord",
    "ProcessedBHReaction",
    "resolve_split_npz_paths",
    "sha256_file",
]
