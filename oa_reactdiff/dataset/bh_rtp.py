"""Shared ``bh_rtp.v1`` paired (R, TS, P) reaction dataset for OAReactDiff.

On-disk layout (produced by the real ``bh_rtp.v1`` builder; binaries gitignored)::

    <data_dir>/
      manifest.json            # schema, ts_class_to_id, splits, files->{path: {sha256, bytes}}
      reactions.parquet        # one row per reaction (36+ columns)
      splits/{train,val,test}_coords.npz   # Ragged CSR float32 coordinates

Builder split ``.npz`` arrays (observed on the real 10-seed pilot output):

* ``ptr`` ``int64 (K + 1)``           CSR atom offsets (num_atoms = diff(ptr))
* ``atomic_numbers`` ``int16 (M,)``   atomic number Z in the 12-element BH vocabulary
* ``r_pos``, ``ts_pos``, ``p_pos``    ``float32 (M, 3)`` zero-COM, 1:1 atom-mapped,
                                      Kabsch-aligned coordinates
* ``component_mask`` ``int8 (M,)``    component label per atom (0 = core complex)
* ``reactive_mask`` ``uint8 (M,)``    1 for reaction-core atoms
* ``atom_formal_charge_r``, ``atom_formal_charge_p`` ``int8 (M,)`` (optional)

The legacy proposal names (``num_atoms``, ``pos_r``/``pos_ts``/``pos_p``, ``total_charge``
etc. in the npz) are still accepted so earlier unit fixtures keep working.

``reactions.parquet`` (real builder) columns include: ``reaction_id, split,
ts_class, ts_class_id, n_atoms, total_charge, multiplicity, endpoint_tier,
is_double_ended_complete, dative_edges_json`` (atom-index pairs, e.g.
``[[36, 37], [37, 38]]``), ``reactive_atom_count``, ``component_mask_counts_json``
(JSON dict of counts, NOT a per-atom mask -- the per-atom masks are read from the
npz ``reactive_mask`` / ``component_mask`` arrays).

The loader preserves the manifest split order (never reshuffles or re-splits) and
validates sha256 against ``manifest["files"]``.  A split with zero reactions may be
absent from disk; constructing that split raises ``BHRtpSplitMissingError`` (a
subclass of ``FileNotFoundError``) unless ``allow_missing_split=True``, in which
case an empty dataset is returned.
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

# Canonical TS class vocabulary (5 bh-pilot elementary steps) and the builder's
# canonical ``ts_class_to_id`` mapping (NOT the order of BH_TS_CLASSES).
BH_TS_CLASSES: Tuple[str, ...] = (
    "OA-TS",
    "DEP-TS-MTBD",
    "DEP-TS-tBuO",
    "RE-TS",
    "BHE-TS",
)
BH_TS_CLASS_TO_ID: Dict[str, int] = {
    "OA-TS": 0,
    "RE-TS": 1,
    "DEP-TS-MTBD": 2,
    "DEP-TS-tBuO": 3,
    "BHE-TS": 4,
}
_BH_DEFAULT_TS_CLASS_MAP: Dict[str, int] = dict(BH_TS_CLASS_TO_ID)

# Endpoint-tier registry: index 0 = complete double-ended pair.  ``xtb_relaxed_from_xtb_ts``
# is the real builder's tier for same-PES xTB push-off relaxed endpoints.
BH_ENDPOINT_TIERS: Tuple[str, ...] = (
    "xtb_relaxed_from_xtb_ts",
    "double_ended",
    "single_ended",
    "ts_only",
)
_BH_DEFAULT_ENDPOINT_TIER_MAP: Dict[str, int] = {
    name: idx for idx, name in enumerate(BH_ENDPOINT_TIERS)
}

# npz array name aliases: canonical builder name <- legacy alias.
_NPZ_COORD_ALIASES: Dict[str, Tuple[str, ...]] = {
    "r_pos": ("r_pos", "pos_r"),
    "ts_pos": ("ts_pos", "pos_ts"),
    "p_pos": ("p_pos", "pos_p"),
}


class BHRtpSchemaError(ValueError):
    """Raised when a bh_rtp.v1 manifest/split file violates the schema or sha256."""


class BHRtpSplitMissingError(FileNotFoundError):
    """Raised when a split has no on-disk file (e.g. an empty/not-yet-built split)."""


def resolve_split_npz_paths(
    data_dir: str | os.PathLike,
    split: str,
    split_layout: str = "auto",
) -> Path:
    """Resolve the ``.npz`` path for ``split`` under ``data_dir``.

    Supported layouts:

    * ``"flat"``: ``<data_dir>/{split}.npz``
    * ``"splits_dir"``: ``<data_dir>/splits/{split}_coords.npz`` (real builder)
    * ``"split_npz"``: ``<data_dir>/splits/{split}.npz``
    * ``"auto"`` (default): picks the first existing candidate in the order
      splits/{split}_coords.npz / flat / splits/{split}.npz.

    Raises ``BHRtpSplitMissingError`` (subclass of ``FileNotFoundError``) if none exists.
    """
    root = Path(data_dir)
    if split_layout == "auto":
        candidates = [
            root / "splits" / f"{split}_coords.npz",
            root / f"{split}.npz",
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
    raise BHRtpSplitMissingError(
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
    try:
        rel = str(path.relative_to(root)).replace(os.sep, "/")
    except ValueError:
        rel = path.name
    keys = [path.name, rel, f"splits/{path.name}", path.stem]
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
    for key in (path.name, str(path.relative_to(root)).replace(os.sep, "/"), path.stem):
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


def _parse_edge_list(value: Any) -> List[Any]:
    """Parse a JSON edge list (e.g. ``dative_edges_json`` atom-index pairs)."""
    parsed = _json_cell(value)
    if parsed is None:
        return []
    if isinstance(parsed, (list, tuple)):
        return list(parsed)
    return [parsed]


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
    endpoint_tier: str = "xtb_relaxed_from_xtb_ts"
    is_double_ended_complete: bool = True
    dative_edges: List[Any] = field(default_factory=list)
    reactive_mask: List[bool] = field(default_factory=list)
    component_mask: List[int] = field(default_factory=list)
    active_bond_pairs: List[Any] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


class ProcessedBHReaction:
    """``bh_rtp.v1`` dataset adapter (Sampler-compatible: ``__len__``/``__getitem__``).

    ``__getitem__(idx)`` returns a dict with per-fragment ``pos_{f}``, ``one_hot_{f}``,
    ``charge_{f}``, ``size_{f}``, ``mask_{f}`` and ``condition`` ``(1, 1)`` tensors
    (identical layout to ``BaseDataset`` subclasses so ``BaseDataset.collate_fn``
    works unchanged), plus per-reaction metadata:

    * ``ts_class_id`` ``int`` (canonical 0..4: OA-TS=0, RE-TS=1, DEP-TS-MTBD=2,
      DEP-TS-tBuO=3, BHE-TS=4)
    * ``reactive_mask`` ``bool (3N,)`` (from the npz ``reactive_mask``, repeated on each
      fragment)
    * ``component_mask`` ``int64 (3N,)`` (from the npz ``component_mask``, repeated on
      each fragment; 0 = core complex)
    * ``dative_edges_json`` ``str`` (JSON-encoded atom-index pair list from
      ``reactions.parquet`` ``dative_edges_json``)
    * ``endpoint_tier`` ``int`` (index into ``BH_ENDPOINT_TIERS``)
    * ``endpoint_tier_name`` ``str`` (verbatim manifest value)
    * ``is_double_ended_complete`` ``bool``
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
        allow_missing_split: bool = False,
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
        self.n_fragments = 3
        self.missing_split = False
        self.endpoint_tier_map = dict(endpoint_tier_map) if endpoint_tier_map is not None else dict(_BH_DEFAULT_ENDPOINT_TIER_MAP)

        self.manifest = _load_manifest(self.data_dir)
        # Manifest's ts_class_to_id (real builder) takes precedence over the default.
        manifest_ts_map = self._manifest_ts_class_map()
        self.ts_class_map = dict(ts_class_map) if ts_class_map is not None else (
            manifest_ts_map or _BH_DEFAULT_TS_CLASS_MAP
        )
        self._validate_manifest_split_counts()
        # Verify the reactions-table checksum *before* parsing it so a corrupted
        # parquet raises BHRtpSchemaError rather than a pyarrow/pandas error.
        if strict_sha256:
            for candidate in [
                self.data_dir / "reactions.parquet",
                self.data_dir / "reactions.jsonl",
                self.data_dir / "reactions.csv",
            ]:
                if candidate.is_file():
                    _check_sha256(candidate, self.manifest, self.data_dir)
                    break
        self.table = _read_manifest_table(self.data_dir)

        self._rows = [row for row in self.table if str(row.get("split", "")) == self.split]
        self._validate_manifest_counts_against_rows()
        try:
            self.npz_path = resolve_split_npz_paths(self.data_dir, split, split_layout)
        except BHRtpSplitMissingError:
            n_declared = self._declared_split_count(self.split)
            expected_rows = n_declared if n_declared is not None else len(self._rows)
            if len(self._rows) == 0 and expected_rows == 0 and allow_missing_split:
                # Empty / not-yet-built split: return an empty dataset.
                self.missing_split = True
                self.npz_path = None
                self.arrays = {}
                self.n_samples = 0
                self._selection = []
                self.data = {
                    **{
                        f"{name}_{frag}": []
                        for frag in range(3)
                        for name in ("size", "pos", "one_hot", "charge", "mask")
                    },
                    "condition": [],
                }
                if self.return_metadata:
                    for k in (
                        "ts_class_id",
                        "reactive_mask",
                        "component_mask",
                        "dative_edges_json",
                        "endpoint_tier",
                        "endpoint_tier_name",
                        "is_double_ended_complete",
                    ):
                        self.data[k] = []
                self.records = []
                return
            raise

        if strict_sha256:
            _check_sha256(self.npz_path, self.manifest, self.data_dir)
        self.arrays = self._load_split_npz(self.npz_path, strict_schema)
        self.n_samples = int(self.arrays["num_atoms"].shape[0])
        if len(self._rows) != self.n_samples:
            raise BHRtpSchemaError(
                f"reactions table has {len(self._rows)} rows for split {self.split!r} "
                f"but {self.npz_path} has {self.n_samples} reactions (order must match)"
            )
        if selected_indices is not None:
            self._selection = [int(i) for i in selected_indices]
        else:
            self._selection = list(range(self.n_samples))
        self._build_tensors()

    # ------------------------------------------------------------------ manifest helpers
    def _manifest_ts_class_map(self) -> Optional[Dict[str, int]]:
        mapping = self.manifest.get("ts_class_to_id")
        if isinstance(mapping, dict) and mapping:
            return {str(k): int(v) for k, v in mapping.items()}
        return None

    def _declared_split_count(self, split: str) -> Optional[int]:
        splits = self.manifest.get("splits") or {}
        if isinstance(splits, dict):
            rc = splits.get("reaction_counts")
            if isinstance(rc, dict) and split in rc:
                return int(rc[split])
        return None

    def _validate_manifest_split_counts(self) -> None:
        """Refuse a manifest that reports non-zero cross-split ligand leakage."""
        splits = self.manifest.get("splits") or {}
        if isinstance(splits, dict):
            overlap = splits.get("cross_split_ligand_overlap")
            if isinstance(overlap, dict):
                for pair, value in overlap.items():
                    if isinstance(value, (int, np.integer)) and int(value) != 0:
                        raise BHRtpSchemaError(
                            f"Manifest reports non-zero cross-split ligand overlap "
                            f"({pair}={value})"
                        )
            total_overlap = splits.get("total_cross_split_overlap")
            if isinstance(total_overlap, (int, np.integer)) and int(total_overlap) != 0:
                raise BHRtpSchemaError(
                    f"Manifest reports non-zero total cross-split overlap: {total_overlap}"
                )
        quality = self.manifest.get("quality_gates") or {}
        if isinstance(quality, dict):
            leakage = quality.get("ligand_leakage")
            if isinstance(leakage, int) and leakage != 0:
                raise BHRtpSchemaError(
                    f"Manifest reports non-zero ligand leakage: {leakage}"
                )

    def _validate_manifest_counts_against_rows(self) -> None:
        splits = self.manifest.get("splits") or {}
        rc = splits.get("reaction_counts") if isinstance(splits, dict) else None
        if isinstance(rc, dict):
            for split, value in rc.items():
                n_rows = sum(1 for row in self.table if str(row.get("split", "")) == split)
                if int(value) != n_rows:
                    raise BHRtpSchemaError(
                        f"manifest splits.reaction_counts[{split}]={value} != rows "
                        f"in reactions table ({n_rows})"
                    )
        counts = self.manifest.get("counts") or {}
        if isinstance(counts, dict) and isinstance(counts.get("total_rows"), int):
            if int(counts["total_rows"]) != len(self.table):
                raise BHRtpSchemaError(
                    f"manifest counts.total_rows={counts['total_rows']} != "
                    f"reactions table rows={len(self.table)}"
                )

    # ------------------------------------------------------------------ npz validation
    @staticmethod
    def _load_split_npz(path: Path, strict_schema: bool) -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as f:
            arrays = {k: np.asarray(f[k]) for k in f.files}
        # Normalize coordinate alias names to canonical builder names.
        for canonical, aliases in _NPZ_COORD_ALIASES.items():
            if canonical not in arrays:
                for alias in aliases:
                    if alias in arrays:
                        arrays[canonical] = arrays[alias]
                        break
        if "ptr" not in arrays:
            raise BHRtpSchemaError(f"{path} is missing required array 'ptr'")
        ptr = arrays["ptr"]
        if ptr.ndim != 1 or ptr.size < 1:
            raise BHRtpSchemaError(f"{path}: ptr must be a 1-D array with >= 1 element")
        if "num_atoms" not in arrays:
            arrays["num_atoms"] = np.diff(ptr).astype(np.int32)
        num_atoms = arrays["num_atoms"]
        if ptr.shape != (num_atoms.shape[0] + 1,):
            raise BHRtpSchemaError(
                f"ptr shape {ptr.shape} inconsistent with num_atoms {num_atoms.shape}"
            )
        if int(ptr[0]) != 0 or int(ptr[-1]) != int(num_atoms.sum()):
            raise BHRtpSchemaError("ptr must start at 0 and end at sum(num_atoms)")
        n_total = int(ptr[-1])
        for key in ("r_pos", "ts_pos", "p_pos"):
            if key not in arrays:
                raise BHRtpSchemaError(f"{path} is missing required coordinate array {key!r}")
            if arrays[key].shape != (n_total, 3):
                raise BHRtpSchemaError(
                    f"{key} shape {arrays[key].shape} != ({n_total}, 3)"
                )
        if arrays.get("atomic_numbers") is None or arrays["atomic_numbers"].shape != (n_total,):
            raise BHRtpSchemaError("atomic_numbers shape mismatch")
        unknown = sorted(
            set(int(z) for z in np.unique(arrays["atomic_numbers"]))
            - set(int(z) for z in BH_ATOMIC_NUMBERS)
        )
        if unknown:
            raise BHRtpSchemaError(f"Unknown atomic numbers in {path}: {unknown}")
        for key in ("reactive_mask", "component_mask"):
            if key in arrays and arrays[key].shape != (n_total,):
                raise BHRtpSchemaError(f"{key} shape {arrays[key].shape} != ({n_total},)")
        return arrays

    # ------------------------------------------------------------------ tensors
    def _build_tensors(self) -> None:
        import torch

        arrays = self.arrays
        ptr = arrays["ptr"].astype(np.int64)
        atomic_numbers = arrays["atomic_numbers"].astype(np.int64)
        pos_by_fragment = {
            0: arrays["r_pos"].astype(np.float32),
            1: arrays["ts_pos"].astype(np.float32),
            2: arrays["p_pos"].astype(np.float32),
        }
        npz_reactive = arrays.get("reactive_mask")
        if npz_reactive is not None:
            npz_reactive = npz_reactive.astype(bool)
        npz_component = arrays.get("component_mask")
        if npz_component is not None:
            npz_component = npz_component.astype(np.int64)
        npz_total_charge = arrays.get("total_charge")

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

            total_charge = self._row_total_charge(row, npz_total_charge, sample_idx)
            condition = torch.tensor([[float(total_charge)]], dtype=torch.float32, device=self.device)

            reactive_mask = self._row_reactive_mask(row, n, npz_reactive, start, end)
            component_mask = self._row_component_mask(row, n, npz_component, start, end)
            ts_class = str(row.get("ts_class", BH_TS_CLASSES[0]))
            ts_class_id = self._row_ts_class_id(row, ts_class)
            endpoint_tier = str(row.get("endpoint_tier", "xtb_relaxed_from_xtb_ts"))
            endpoint_tier_id = self._row_endpoint_tier_id(endpoint_tier)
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
                self.data.setdefault("endpoint_tier_name", []).append(endpoint_tier)
                self.data.setdefault("is_double_ended_complete", []).append(
                    torch.tensor(bool(is_double_ended), dtype=torch.bool, device=self.device)
                )

            active_bond_pairs = _parse_edge_list(row.get("active_bond_pairs_json"))
            self.records.append(
                BhReactionRecord(
                    reaction_id=str(row.get("reaction_id", sample_idx)),
                    split=self.split,
                    ts_class=ts_class,
                    ts_class_id=ts_class_id,
                    n_atoms=n,
                    total_charge=total_charge,
                    multiplicity=int(row.get("multiplicity", 1) or 1),
                    single_fragment=int(
                        row.get(
                            "single_fragment",
                            int(_parse_bool(row.get("is_single_fragment_r"), False))
                            and int(_parse_bool(row.get("is_single_fragment_p"), False)),
                        )
                    ),
                    endpoint_tier=endpoint_tier,
                    is_double_ended_complete=bool(is_double_ended),
                    dative_edges=dative_edges,
                    reactive_mask=reactive_mask,
                    component_mask=component_mask,
                    active_bond_pairs=active_bond_pairs,
                    extra={
                        "ligand_id": row.get("ligand_id"),
                        "ligand_class": row.get("ligand_class"),
                        "graph_id": row.get("source_graph_id", row.get("graph_id")),
                        "ts_class": ts_class,
                        "active_bond_pairs": active_bond_pairs,
                        "component_mask_counts": _json_cell(row.get("component_mask_counts_json")),
                    },
                )
            )

    def _row_total_charge(self, row: Dict[str, Any], npz_total_charge, sample_idx: int) -> int:
        if "total_charge" in row and row.get("total_charge") is not None:
            return int(row["total_charge"])
        if npz_total_charge is not None:
            return int(npz_total_charge[sample_idx])
        return 0

    def _row_reactive_mask(
        self, row: Dict[str, Any], n: int, npz_reactive, start: int, end: int
    ) -> List[bool]:
        """Reactive mask from npz ``reactive_mask`` (preferred) or row indices."""
        if npz_reactive is not None:
            mask = npz_reactive[start:end].astype(bool).tolist()
            if len(mask) == n:
                return mask
        mask = [False] * n
        for idx in _parse_int_list(row.get("reactive_atom_indexes")):
            if 0 <= idx < n:
                mask[idx] = True
            else:
                raise BHRtpSchemaError(
                    f"reactive_atom_indexes entry {idx} out of range for n_atoms={n}"
                )
        return mask

    def _row_component_mask(
        self, row: Dict[str, Any], n: int, npz_component, start: int, end: int
    ) -> List[int]:
        """Component labels from npz ``component_mask`` (preferred) or row list."""
        if npz_component is not None:
            labels = npz_component[start:end].astype(np.int64).tolist()
            if len(labels) == n:
                return labels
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

    def _row_endpoint_tier_id(self, endpoint_tier: str) -> int:
        if endpoint_tier in self.endpoint_tier_map:
            return int(self.endpoint_tier_map[endpoint_tier])
        return 0

    def _row_dative_edges(self, row: Dict[str, Any]) -> List[Any]:
        """Parse ``dative_edges_json`` (atom-index pairs as in the real builder)."""
        return _parse_edge_list(row.get("dative_edges_json"))

    def _row_is_double_ended(self, row: Dict[str, Any], endpoint_tier: str) -> bool:
        if "is_double_ended_complete" in row:
            return _parse_bool(row.get("is_double_ended_complete"), default=False)
        # xtb_relaxed_from_xtb_ts and double_ended are complete tiers by default.
        return endpoint_tier in ("xtb_relaxed_from_xtb_ts", "double_ended")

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
            metadata["endpoint_tier_name"] = [x["endpoint_tier_name"] for x in batch]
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
            metadata["component_mask_fragments"] = [
                _concat_fragment_metadata(batch, "component_mask", frag) for frag in range(3)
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
    "BH_TS_CLASS_TO_ID",
    "BH_ENDPOINT_TIERS",
    "EXPECTED_SPLIT_TS_COUNTS",
    "EXPECTED_LIGAND_SPLIT_COUNTS",
    "BHRtpSchemaError",
    "BHRtpSplitMissingError",
    "BhReactionRecord",
    "ProcessedBHReaction",
    "resolve_split_npz_paths",
    "sha256_file",
]
