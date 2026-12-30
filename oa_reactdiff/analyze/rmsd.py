import math
from typing import Any, List, Optional
import numpy as np

from pymatgen.core import Molecule
from pymatgen.analysis.molecule_matcher import (
    BruteForceOrderMatcher,
    GeneticOrderMatcher,
    HungarianOrderMatcher,
    KabschMatcher,
)
from pymatgen.io.xyz import XYZ

from torch import Tensor

# 12-element bh-pilot feature width: pos(3) + one_hot(12) + charge(1).
BH_NODE_FEATURE_WIDTH = 3 + 12 + 1


def xh_atomic_numbers(xh: Any) -> np.ndarray:
    """Atomic numbers from a combined ``xh`` tensor.

    Legacy 9-wide Transition1x features (``[pos(3), one_hot(5), Z]``) carry the
    atomic number in the last column.  The 12-element BH layout (16-wide,
    ``[pos(3), one_hot(12), charge(1)]``) stores a normalized/zeroed charge column
    when ``charge_mode`` is ``rescale_max_z`` or ``drop``, so the element identity is
    taken from the one-hot block via argmax over ``BH_ATOMIC_NUMBERS``.
    """
    if xh.dim() == 2 and xh.shape[1] == BH_NODE_FEATURE_WIDTH:
        from oa_reactdiff.dataset.elements import BH_ATOMIC_NUMBERS

        one_hot = xh[:, 3 : 3 + len(BH_ATOMIC_NUMBERS)]
        idx = one_hot.argmax(dim=1).long().cpu().numpy()
        return np.asarray(BH_ATOMIC_NUMBERS, dtype=np.int64)[idx]
    return xh[:, -1].long().cpu().numpy()


def xh2pmg(xh, atomic_numbers: Optional[Any] = None):
    species = xh_atomic_numbers(xh) if atomic_numbers is None else atomic_numbers
    mol = Molecule(
        species=species,
        coords=xh[:, :3].cpu().numpy(),
    )
    return mol


def xyz2pmg(xyzfile):
    xyz_converter = XYZ(mol=None)
    mol = xyz_converter.from_file(xyzfile).molecule
    return mol


def rmsd_core(mol1, mol2, threshold=0.5, same_order=False):
    _, count = np.unique(mol1.atomic_numbers, return_counts=True)
    if same_order:
        bfm = KabschMatcher(mol1)
        _, rmsd = bfm.fit(mol2)
        return rmsd
    total_permutations = 1
    for c in count:
        total_permutations *= math.factorial(int(c))
    if total_permutations < 1e4:
        bfm = BruteForceOrderMatcher(mol1)
        _, rmsd = bfm.fit(mol2)
    else:
        bfm = GeneticOrderMatcher(mol1, threshold=threshold)
        pairs = bfm.fit(mol2)
        rmsd = threshold
        for pair in pairs:
            rmsd = min(rmsd, pair[-1])
        if not len(pairs):
            bfm = HungarianOrderMatcher(mol1)
            _, rmsd = bfm.fit(mol2)
    return rmsd


def pymatgen_rmsd(
    mol1,
    mol2,
    ignore_chirality=False,
    threshold=0.5,
    same_order=False,
):
    if isinstance(mol1, str):
        mol1 = xyz2pmg(mol1)
    if isinstance(mol2, str):
        mol2 = xyz2pmg(mol2)
    rmsd = rmsd_core(mol1, mol2, threshold, same_order=same_order)
    if ignore_chirality:
        coords = mol2.cart_coords.copy()
        coords[:, -1] = -coords[:, -1]
        mol2_reflect = Molecule(
            species=mol2.species,
            coords=coords,
        )
        rmsd_reflect = rmsd_core(mol1, mol2_reflect, threshold, same_order=same_order)
        rmsd = min(rmsd, rmsd_reflect)
    return rmsd


def kabsch_rmsd_same_order(coords_a: np.ndarray, coords_b: np.ndarray) -> float:
    """Optimal proper-rotation RMSD between two (N, 3) coordinate sets in 1:1 order.

    Coordinates are centered before the Kabsch rotation; reflection is not allowed.
    """
    coords_a = np.asarray(coords_a, dtype=np.float64)
    coords_b = np.asarray(coords_b, dtype=np.float64)
    if coords_a.shape != coords_b.shape or coords_a.ndim != 2 or coords_a.shape[1] != 3:
        raise ValueError(
            f"Expected matching (N, 3) coordinate arrays, got {coords_a.shape} and "
            f"{coords_b.shape}"
        )
    if coords_a.shape[0] == 0:
        return 0.0
    a = coords_a - coords_a.mean(axis=0, keepdims=True)
    b = coords_b - coords_b.mean(axis=0, keepdims=True)
    # Cross-covariance H = a^T b; find rotation R minimizing ||a R - b||.
    h = a.T @ b
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    # Proper rotation (det = +1) only; reflection is not a valid alignment.
    correction = np.diag([1.0, 1.0, d if d != 0 else 1.0])
    rot = vt.T @ correction @ u.T
    diff = a @ rot.T - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def batch_rmsd(
    fragments_nodes: List[Tensor],
    out_samples: List[Tensor],
    xh: List[Tensor],
    idx: int = 1,
    threshold=0.5,
    same_order: bool = False,
    strict: bool = True,
):
    """Per-reaction RMSD between generated and reference fragment ``idx``.

    Args:
        fragments_nodes: per-fragment atom-count tensors.
        out_samples: per-fragment ``(M, 3 + n_elements + 1)`` tensors (generated).
        xh: per-fragment reference tensors (ground truth).
        idx: fragment index to score (1 = transition state).
        threshold: permutation-matcher threshold passed to pymatgen.
        same_order: if True use 1:1 Kabsch RMSD without atom permutation search
            (required for large organometallic complexes).
        strict: if True (default), propagate errors instead of silently returning
            a saturated 1.0 RMSD.  Set False only for legacy behaviour.
    """
    rmsds = []
    out_samples_use = out_samples[idx]
    xh_use = xh[idx]
    nodes = fragments_nodes[idx].long().cpu().numpy()
    start_ind, end_ind = 0, 0
    for jj, natoms in enumerate(nodes):
        end_ind += natoms
        mol1 = xh2pmg(out_samples_use[start_ind:end_ind])
        mol2 = xh2pmg(xh_use[start_ind:end_ind])
        if same_order:
            rmsd = kabsch_rmsd_same_order(mol1.cart_coords, mol2.cart_coords)
        else:
            try:
                rmsd = pymatgen_rmsd(
                    mol1,
                    mol2,
                    ignore_chirality=True,
                    threshold=threshold,
                    same_order=same_order,
                )
            except Exception:
                if strict:
                    raise
                rmsd = 1.0
        rmsds.append(min(rmsd, 1.0))
        start_ind = end_ind
    return rmsds
