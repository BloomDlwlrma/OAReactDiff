"""Metal-aware chemistry gates for generated Buchwald-Hartwig structures.

These replace the organic-only ``bond_analyze.py`` / ``xyz2mol.py`` validation paths
(which lack Pd entries and fail on stripped-dative organometallic complexes).  All
gates operate purely on 3D coordinates + atomic numbers.

Calibration against the 10 real ``bh_rtp.v1`` pilot reference TS geometries (same-PES
xTB relaxed from the bh-pilot steered-MD TS seeds):

* ``active_bond_pairs`` distances: 1.27-2.18 A (set gets the pass/fail reactive-bond
  window ``[0.8, 2.8]`` A; forming/breaking bonds are longer than covalent bonds).
* Pd coordination number (donors P/N/O/S/F/Cl/Br/I/Si/C within 1.7-2.8 A, H excluded
  as a donor since the agostic Pd-H contact is 1.76-2.55 A): 4-6 on the 10 pilot
  references, with real bisphosphine complexes up to CN 8 reported in the audit.
  Accepted range is therefore ``>= 2`` and ``<= 8`` and documented as a heuristic.
* Pd-H agostic contacts down to 1.76 A are real: H is excluded from the Pd clash set,
  which flags only heavy-atom overlaps ``< 1.8`` A.
* ``reactive_mask`` spans the whole Pd reaction sphere (pairwise distances 3.9-6.9 A
  on the references), so its pairwise spread is reported as a *descriptor* and is
  never a pass/fail condition.

Everything is pure numpy so the gates can be unit-tested without RDKit/xTB.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

PD_ATOMIC_NUMBER = 46
# Pd-coordination window (Angstrom) and donor element set (H excluded as a donor).
# Real pilot references have reactive Pd-C/Pd-N bonds at 1.87-1.96 A, Pd-P at 2.3 A,
# halide contacts at 2.2-2.6 A and Pd-O at 2.7 A -> window [1.7, 2.8] A.
PD_COORDINATION_MIN_ANGSTROM = 1.7
PD_COORDINATION_MAX_ANGSTROM = 2.8
PD_CLASH_CUTOFF_ANGSTROM = 1.8
# Heavy donor atomic numbers: P, C, N, O, S, F, Cl, Br, I, Si.
# H (Z=1) is intentionally excluded: real agostic Pd-H contacts sit at 1.76-2.55 A.
PD_DONOR_ATOMIC_NUMBERS = frozenset({6, 7, 8, 9, 14, 15, 16, 17, 35, 53})
# Heuristic accepted donor-count range (calibrated on the 10 pilot references and
# the audit's reported real bisphosphine CN 7-8 complexes).
PD_COORDINATION_MIN_DONORS = 2
PD_COORDINATION_MAX_DONORS = 8
# Typical covalent-radius-based minimum clash cutoffs (Angstrom).
HEAVY_ATOM_CLASH_CUTOFF = 0.85
HYDROGEN_CLASH_CUTOFF = 0.55
# Active-bond window for the reactive bond pairs (measured real TS 1.27-2.18 A).
REACTIVE_BOND_MIN_ANGSTROM = 0.8
REACTIVE_BOND_MAX_ANGSTROM = 2.8
# Deprecated alias kept for backward compatibility of the reported descriptor.
REACTIVE_CORE_MIN_ANGSTROM = 0.7
REACTIVE_CORE_MAX_ANGSTROM = 3.0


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
    # Descriptor of the reactive_mask pairwise spread (not pass/fail).
    reactive_mask_min_distance: Optional[float] = None
    reactive_mask_max_distance: Optional[float] = None
    # Reactive bond-pair check (active_bond_pairs; pass/fail only when available).
    reactive_bond_min_distance: Optional[float] = None
    reactive_bond_max_distance: Optional[float] = None
    reactive_bond_pass: bool = True
    reactive_bond_checked: int = 0
    dative_min_distance: Optional[float] = None
    dative_pass: bool = True

    # Backward-compatible aliases for the renamed reactive-bond fields.
    @property
    def reactive_core_min_distance(self) -> Optional[float]:
        return self.reactive_bond_min_distance

    @property
    def reactive_core_max_distance(self) -> Optional[float]:
        return self.reactive_bond_max_distance

    @property
    def reactive_core_pass(self) -> bool:
        return self.reactive_bond_pass

    @property
    def passed(self) -> bool:
        return bool(
            self.pd_coordination_pass
            and not self.pd_clash
            and self.clash_pass
            and self.reactive_bond_pass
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
            "reactive_mask_min_distance": self.reactive_mask_min_distance,
            "reactive_mask_max_distance": self.reactive_mask_max_distance,
            "reactive_bond_min_distance": self.reactive_bond_min_distance,
            "reactive_bond_max_distance": self.reactive_bond_max_distance,
            "reactive_bond_pass": bool(self.reactive_bond_pass),
            "reactive_bond_checked": int(self.reactive_bond_checked),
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
    expected_min_donors: int = PD_COORDINATION_MIN_DONORS,
    expected_max_donors: int = PD_COORDINATION_MAX_DONORS,
) -> Dict[str, Any]:
    """Summarize Pd coordination: donor counts (P/N/O/S/F/Cl/Br/I/Si/C; H excluded).

    Also reports heavy-atom Pd clashes (< ``PD_CLASH_CUTOFF_ANGSTROM``).  The
    coordination count is a heuristic descriptor calibrated on the 10 pilot
    references (CN 3-6) and real bisphosphine complexes (CN up to 8).
    """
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
        # Clash excludes H: agostic Pd-H contacts (down to 1.76 A) are real.
        close = np.where(drow < PD_CLASH_CUTOFF_ANGSTROM)[0]
        for j in close:
            if int(z[j]) == 1:
                continue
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


def reactive_mask_spread_descriptor(
    coords: np.ndarray,
    reactive_mask: Optional[Sequence[bool]],
) -> Dict[str, Any]:
    """Reported-only descriptor: pairwise distance range among ``reactive_mask`` atoms.

    Never pass/fail: the real ``reactive_mask`` is the whole Pd reaction sphere and
    spans 3.9-6.9 A on the 10 pilot references.
    """
    coords = np.asarray(coords, dtype=np.float64)
    if reactive_mask is None:
        return {"min_distance": None, "max_distance": None, "n_core": 0}
    mask = np.asarray(reactive_mask, dtype=bool)
    if mask.ndim != 1 or mask.shape[0] != coords.shape[0]:
        return {"min_distance": None, "max_distance": None, "n_core": 0}
    idx = np.where(mask)[0]
    if idx.size < 2:
        return {"min_distance": None, "max_distance": None, "n_core": int(idx.size)}
    sub = coords[idx]
    dist = _pairwise_distances(sub)
    iu = np.triu_indices(idx.size, k=1)
    pair_d = dist[iu]
    return {
        "min_distance": float(pair_d.min()),
        "max_distance": float(pair_d.max()),
        "n_core": int(idx.size),
    }


def reactive_bond_distance_check(
    coords: np.ndarray,
    active_bond_pairs: Optional[Sequence[Sequence[int]]],
    min_distance: float = REACTIVE_BOND_MIN_ANGSTROM,
    max_distance: float = REACTIVE_BOND_MAX_ANGSTROM,
) -> Dict[str, Any]:
    """Check the distances of the forming/breaking ``active_bond_pairs``.

    Real pilot TS references: 1.27-2.18 A.  If ``active_bond_pairs`` is absent or
    empty the check is a non-failing no-op (``checked == 0``).
    """
    if active_bond_pairs is None or len(active_bond_pairs) == 0:
        return {"min_distance": None, "max_distance": None, "pass": True, "checked": 0}
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    distances: List[float] = []
    ok = True
    skipped = 0
    for pair in active_bond_pairs:
        parsed = _parse_edge_pair(pair)
        if parsed is None:
            skipped += 1
            continue
        a, b = parsed
        if not (0 <= a < n and 0 <= b < n):
            skipped += 1
            continue
        d = float(np.linalg.norm(coords[a] - coords[b]))
        distances.append(d)
        if d < min_distance or d > max_distance:
            ok = False
    if not distances:
        return {"min_distance": None, "max_distance": None, "pass": True, "checked": 0}
    return {
        "min_distance": float(min(distances)),
        "max_distance": float(max(distances)),
        "pass": bool(ok),
        "checked": int(len(distances)),
    }


def reactive_core_distance_check(
    coords: np.ndarray,
    reactive_mask: Optional[Sequence[bool]],
    active_bond_pairs: Optional[Sequence[Sequence[int]]] = None,
    min_distance: float = REACTIVE_BOND_MIN_ANGSTROM,
    max_distance: float = REACTIVE_BOND_MAX_ANGSTROM,
) -> Dict[str, Any]:
    """Deprecated wrapper: use :func:`reactive_bond_distance_check` for pass/fail.

    Kept so external callers still get the reactive-mask spread descriptor plus (if
    supplied) the active-bond check result.  Never fails on all-pairs spread.
    """
    spread = reactive_mask_spread_descriptor(coords, reactive_mask)
    bond = reactive_bond_distance_check(
        coords, active_bond_pairs, min_distance=min_distance, max_distance=max_distance
    )
    return {
        "min_distance": spread["min_distance"],
        "max_distance": spread["max_distance"],
        "n_core": spread["n_core"],
        "active_bond_min_distance": bond["min_distance"],
        "active_bond_max_distance": bond["max_distance"],
        "pass": bool(bond["pass"]),
        "checked": int(bond["checked"]),
    }


def _parse_edge_pair(edge: Any) -> Optional[tuple]:
    """Normalize an ``[i, j]`` index pair (or ``{src, dst}`` dict) into ``(i, j)``."""
    if isinstance(edge, dict):
        src = edge.get("src", edge.get("donor", edge.get("from", edge.get("i"))))
        dst = edge.get("dst", edge.get("acceptor", edge.get("to", edge.get("j"))))
        if src is not None and dst is not None:
            try:
                return int(src), int(dst)
            except (TypeError, ValueError):
                return None
    if isinstance(edge, (list, tuple)) and len(edge) >= 2:
        if all(isinstance(x, (int, np.integer)) for x in edge[:2]):
            return int(edge[0]), int(edge[1])
    return None


def _parse_dative_edge(edge: Any) -> Optional[Dict[str, Any]]:
    """Normalize a ``dative_edges_json`` entry into ``{src, dst}`` (or None)."""
    pair = _parse_edge_pair(edge)
    if pair is not None:
        return {"src": pair[0], "dst": pair[1], "kind": "dative"}
    if isinstance(edge, (list, tuple)) and len(edge) >= 2 and all(isinstance(x, str) for x in edge[:2]):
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
    if dative_edges is None or len(dative_edges) == 0:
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
    active_bond_pairs: Optional[Sequence[Sequence[int]]] = None,
) -> GeometryGateResult:
    """Run all metal-aware geometry gates for one generated structure."""
    coords = np.asarray(coords, dtype=np.float64)
    z = np.asarray(atomic_numbers, dtype=np.int64)
    pd = pd_coordination_sphere(coords, z)
    clash = min_interatomic_clash_check(coords, z)
    spread = reactive_mask_spread_descriptor(coords, reactive_mask)
    bond = reactive_bond_distance_check(coords, active_bond_pairs)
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
        reactive_mask_min_distance=spread["min_distance"],
        reactive_mask_max_distance=spread["max_distance"],
        reactive_bond_min_distance=bond["min_distance"],
        reactive_bond_max_distance=bond["max_distance"],
        reactive_bond_pass=bool(bond["pass"]),
        reactive_bond_checked=int(bond["checked"]),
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
        "reactive_bond_pass_rate": _frac("reactive_bond_pass"),
        "reactive_core_pass_rate": _frac("reactive_bond_pass"),
        "dative_pass_rate": _frac("dative_pass"),
        "n_with_pd": sum(1 for r in rows if r.get("has_pd")),
        "mean_pd_coordination_number": (
            float(np.mean([c for r in rows for c in r.get("pd_coordination_numbers", [])]))
            if any(r.get("pd_coordination_numbers") for r in rows)
            else None
        ),
    }
