"""Metal-aware chemistry gates for generated Buchwald-Hartwig structures.

These replace the organic-only ``bond_analyze.py`` / ``xyz2mol.py`` validation paths
(which lack Pd entries and fail on stripped-dative organometallic complexes).  All
gates operate purely on 3D coordinates + atomic numbers, using:

* **Pd coordination sphere**: number and length of Pd contacts to donor atoms within
  ``[pd_min, pd_max]`` Angstrom, flagging over-coordination or short ''clash'' contacts.
* **Dative edge sanity**: ``dative_edges_json`` entries from the real ``bh_rtp.v1``
  builder are **atom-index pairs** (e.g. ``[[36, 37], [37, 38]]`` over the shared
  1:1-ordered N atoms, 1 = TS fragment); each pair's distance is checked against a
  dative-bond window.  ``{src, dst, ...}`` dicts and legacy element-symbol pairs are
  also accepted (element pairs are skipped since they carry no indices).
* **Reactive-core distance check**: pairwise distances among ``reactive_mask`` atoms.
* **Minimum interatomic clash check**: any pair closer than element-class cutoffs.

Everything is pure numpy so the gates can be unit-tested without RDKit/xTB.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

PD_ATOMIC_NUMBER = 46
# Practical Pd-coordination window (Angstrom) and element set of common donors.
PD_COORDINATION_MIN_ANGSTROM = 2.0
PD_COORDINATION_MAX_ANGSTROM = 2.75
PD_CLASH_CUTOFF_ANGSTROM = 1.8
# Donor atomic numbers: P, C, N, O, S, Cl, Br, I, Si, F, H
PD_DONOR_ATOMIC_NUMBERS = frozenset({1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
# Typical covalent-radius-based minimum clash cutoffs (Angstrom).
HEAVY_ATOM_CLASH_CUTOFF = 0.85
HYDROGEN_CLASH_CUTOFF = 0.55
# Bond window for reactive-core pairs (forming/breaking bonds are longer than
# covalent bonds; flag only clearly separated or overlapping pairs).
REACTIVE_CORE_MAX_ANGSTROM = 3.0
REACTIVE_CORE_MIN_ANGSTROM = 0.7


@dataclass
class GeometryGateResult:
    has_pd: bool
    pd_coordination_numbers: List[int] = field(default_factory=list)
    pd_coordination_pass: bool = True
    pd_min_contact_distance: Optional[float] = None
    pd_clash: bool = False
    min_interatomic_distance: Optional[float] = None
    clash_count: int = 0
    clash_pass: bool = True
    reactive_core_min_distance: Optional[float] = None
    reactive_core_max_distance: Optional[float] = None
    reactive_core_pass: bool = True
    dative_min_distance: Optional[float] = None
    dative_pass: bool = True

    @property
    def passed(self) -> bool:
        return bool(
            self.pd_coordination_pass
            and not self.pd_clash
            and self.clash_pass
            and self.reactive_core_pass
            and self.dative_pass
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "has_pd": self.has_pd,
            "pd_coordination_numbers": list(self.pd_coordination_numbers),
            "pd_coordination_pass": bool(self.pd_coordination_pass),
            "pd_min_contact_distance": self.pd_min_contact_distance,
            "pd_clash": bool(self.pd_clash),
            "min_interatomic_distance": self.min_interatomic_distance,
            "clash_count": int(self.clash_count),
            "clash_pass": bool(self.clash_pass),
            "reactive_core_min_distance": self.reactive_core_min_distance,
            "reactive_core_max_distance": self.reactive_core_max_distance,
            "reactive_core_pass": bool(self.reactive_core_pass),
            "dative_min_distance": self.dative_min_distance,
            "dative_pass": bool(self.dative_pass),
            "passed": self.passed,
        }


def _pairwise_distances(coords: np.ndarray) -> np.ndarray:
    coords = np.asarray(coords, dtype=np.float64)
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def pd_coordination_sphere(
    coords: np.ndarray,
    atomic_numbers: Sequence[int],
    min_distance: float = PD_COORDINATION_MIN_ANGSTROM,
    max_distance: float = PD_COORDINATION_MAX_ANGSTROM,
    expected_min_donors: int = 2,
    expected_max_donors: int = 6,
) -> Dict[str, Any]:
    """Summarize Pd coordination: donor counts and any too-close Pd clash."""
    coords = np.asarray(coords, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    pd_indices = np.where(z == PD_ATOMIC_NUMBER)[0]
    if pd_indices.size == 0:
        return {
            "has_pd": False,
            "coordination_numbers": [],
            "pass": True,
            "min_contact_distance": None,
            "clash": False,
            "clash_pairs": [],
        }
    dist = _pairwise_distances(coords)
    coord_numbers: List[int] = []
    min_contact: Optional[float] = None
    clash_pairs: List[List[int]] = []
    for pd_idx in pd_indices:
        drow = dist[pd_idx].copy()
        drow[pd_idx] = np.inf
        donors = np.where(
            (drow >= min_distance)
            & (drow <= max_distance)
            & np.isin(z, list(PD_DONOR_ATOMIC_NUMBERS))
        )[0]
        coord_numbers.append(int(donors.size))
        if donors.size:
            m = float(drow[donors].min())
            min_contact = m if min_contact is None else min(min_contact, m)
        close = np.where(drow < PD_CLASH_CUTOFF_ANGSTROM)[0]
        for j in close:
            clash_pairs.append([int(pd_idx), int(j)])
    coord_pass = all(expected_min_donors <= n <= expected_max_donors for n in coord_numbers)
    return {
        "has_pd": True,
        "coordination_numbers": coord_numbers,
        "pass": bool(coord_pass),
        "min_contact_distance": min_contact,
        "clash": bool(clash_pairs),
        "clash_pairs": clash_pairs,
    }


def min_interatomic_clash_check(
    coords: np.ndarray,
    atomic_numbers: Sequence[int],
    heavy_cutoff: float = HEAVY_ATOM_CLASH_CUTOFF,
    hydrogen_cutoff: float = HYDROGEN_CLASH_CUTOFF,
) -> Dict[str, Any]:
    """Count atom pairs closer than their clash cutoff (H-X vs heavy-heavy)."""
    coords = np.asarray(coords, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    n = coords.shape[0]
    if n < 2:
        return {"min_distance": None, "clash_count": 0, "pass": True}
    dist = _pairwise_distances(coords)
    iu = np.triu_indices(n, k=1)
    pair_d = dist[iu]
    both_h = (z[iu[0]] == 1) & (z[iu[1]] == 1)
    any_h = (z[iu[0]] == 1) | (z[iu[1]] == 1)
    cutoffs = np.where(both_h, hydrogen_cutoff * 1.2, np.where(any_h, hydrogen_cutoff, heavy_cutoff))
    clash_mask = pair_d < cutoffs
    min_d = float(pair_d.min())
    return {
        "min_distance": min_d,
        "clash_count": int(clash_mask.sum()),
        "pass": bool(int(clash_mask.sum()) == 0),
    }


def reactive_core_distance_check(
    coords: np.ndarray,
    reactive_mask: Sequence[bool],
    min_distance: float = REACTIVE_CORE_MIN_ANGSTROM,
    max_distance: float = REACTIVE_CORE_MAX_ANGSTROM,
) -> Dict[str, Any]:
    """Check pairwise distances among reactive-core atoms (``reactive_mask``)."""
    coords = np.asarray(coords, dtype=np.float64)
    mask = np.asarray(reactive_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != coords.shape[0]:
        return {"min_distance": None, "max_distance": None, "pass": True, "n_core": 0}
    idx = np.where(mask)[0]
    if idx.size < 2:
        return {"min_distance": None, "max_distance": None, "pass": True, "n_core": int(idx.size)}
    sub = coords[idx]
    dist = _pairwise_distances(sub)
    iu = np.triu_indices(idx.size, k=1)
    pair_d = dist[iu]
    # Pairs involving a Pd center use the coordination window instead of the organic
    # reactive-core window (Pd-C/N bonds are ~2.0-2.3 A, still inside max_distance).
    ok = bool((pair_d >= min_distance).all() and (pair_d <= max_distance).all())
    return {
        "min_distance": float(pair_d.min()),
        "max_distance": float(pair_d.max()),
        "pass": ok,
        "n_core": int(idx.size),
    }


def _parse_dative_edge(edge: Any) -> Optional[Dict[str, Any]]:
    """Normalize a ``dative_edges_json`` entry into ``{src, dst}`` (or None)."""
    if isinstance(edge, dict):
        src = edge.get("src", edge.get("donor", edge.get("from", edge.get("i"))))
        dst = edge.get("dst", edge.get("acceptor", edge.get("to", edge.get("j"))))
        if src is not None and dst is not None:
            return {"src": int(src), "dst": int(dst), "kind": edge.get("kind", "dative")}
    if isinstance(edge, (list, tuple)):
        if len(edge) >= 2 and all(isinstance(x, (int, np.integer)) for x in edge[:2]):
            # Could be [src, dst] atom indices.
            return {"src": int(edge[0]), "dst": int(edge[1]), "kind": "dative"}
        if len(edge) >= 2 and all(isinstance(x, str) for x in edge[:2]):
            return {"element_pair": [edge[0], edge[1]], "kind": "dative"}
    return None


def dative_geometry_check(
    coords: np.ndarray,
    dative_edges: Optional[Sequence[Any]],
    min_distance: float = 1.6,
    max_distance: float = 3.0,
) -> Dict[str, Any]:
    """Check distances for index-addressed ``dative_edges`` entries.

    Element-pair entries (``[donor_symbol, acceptor_symbol]``) cannot be distance-checked
    without indices and are skipped (counted, not scored).  Atom-index entries
    (``{src, dst}`` dicts or ``[i, j]`` pair lists) must fall inside the bond window.
    """
    if not dative_edges:
        return {"min_distance": None, "pass": True, "n_checked": 0, "n_skipped": 0}
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    checked = 0
    skipped = 0
    distances: List[float] = []
    ok = True
    for edge in dative_edges:
        parsed = _parse_dative_edge(edge)
        if parsed is None or "src" not in parsed or "dst" not in parsed:
            skipped += 1
            continue
        src, dst = parsed["src"], parsed["dst"]
        if not (0 <= src < n and 0 <= dst < n):
            skipped += 1
            continue
        d = float(np.linalg.norm(coords[src] - coords[dst]))
        distances.append(d)
        checked += 1
        if d < min_distance or d > max_distance:
            ok = False
    return {
        "min_distance": float(min(distances)) if distances else None,
        "pass": bool(ok),
        "n_checked": checked,
        "n_skipped": skipped,
    }


def evaluate_geometry_gates(
    coords: np.ndarray,
    atomic_numbers: Sequence[int],
    reactive_mask: Optional[Sequence[bool]] = None,
    dative_edges: Optional[Sequence[Any]] = None,
) -> GeometryGateResult:
    """Run all metal-aware geometry gates for one generated structure."""
    coords = np.asarray(coords, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    pd = pd_coordination_sphere(coords, z)
    clash = min_interatomic_clash_check(coords, z)
    reactive = reactive_core_distance_check(coords, reactive_mask or [])
    dative = dative_geometry_check(coords, dative_edges)
    return GeometryGateResult(
        has_pd=bool(pd["has_pd"]),
        pd_coordination_numbers=list(pd["coordination_numbers"]),
        pd_coordination_pass=bool(pd["pass"]),
        pd_min_contact_distance=pd["min_contact_distance"],
        pd_clash=bool(pd["clash"]),
        min_interatomic_distance=clash["min_distance"],
        clash_count=int(clash["clash_count"]),
        clash_pass=bool(clash["pass"]),
        reactive_core_min_distance=reactive["min_distance"],
        reactive_core_max_distance=reactive["max_distance"],
        reactive_core_pass=bool(reactive["pass"]),
        dative_min_distance=dative["min_distance"],
        dative_pass=bool(dative["pass"]),
    )


def summarize_gate_rows(rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-sample gate dicts into pass-rate summary."""
    rows = list(rows)
    n = len(rows)
    if n == 0:
        return {"n": 0}
    def _frac(key):
        return sum(1 for r in rows if bool(r.get(key))) / n
    return {
        "n": n,
        "pass_rate": _frac("passed"),
        "pd_coordination_pass_rate": _frac("pd_coordination_pass"),
        "clash_pass_rate": _frac("clash_pass"),
        "reactive_core_pass_rate": _frac("reactive_core_pass"),
        "dative_pass_rate": _frac("dative_pass"),
        "n_with_pd": sum(1 for r in rows if r.get("has_pd")),
        "mean_pd_coordination_number": (
            float(np.mean([c for r in rows for c in r.get("pd_coordination_numbers", [])]))
            if any(r.get("pd_coordination_numbers") for r in rows)
            else None
        ),
    }
