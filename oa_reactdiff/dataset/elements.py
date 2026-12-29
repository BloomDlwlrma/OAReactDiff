"""Element vocabulary and atomic-number encoding shared by OAReactDiff datasets.

The legacy Transition1x/QM9 vocabulary is five elements (``H, C, N, O, F``) stored in
``node_nfs = [3 + 5 + 1] * 3 = [9, 9, 9]``.  The ``bh-pilot`` vocabulary expands the
same table to twelve observed elements, preserving ``H..F`` at indices ``0..4`` and
appending ``Si, P, S, Cl, Br, Pd, I`` at indices ``5..11``.  Boron is deliberately
absent (zero atoms in ``bh-pilot``).

The node feature vector is ``[pos(3), one_hot(12), charge(1)]`` (``node_nfs = [16] * 3``),
where the final ``charge`` column is the nuclear charge ``Z`` passed through a
configurable encoding (:data:`CHARGE_MODES`):

* ``"raw"``            - legacy Transition1x behaviour, the integer atomic number ``Z``.
* ``"rescale_max_z"``  - ``Z / 53.0`` (``I`` is the heaviest ``bh-pilot`` element), which
  removes the OOD pre-activation spike for ``Pd (46)`` / ``I (53)``.
* ``"drop"``           - the ``Z`` column is zeroed (it is redundant with a complete
  one-hot when the observable is fully captured by the element vocabulary).
"""
from typing import Dict, List, Sequence

import numpy as np
import torch

# 12 observed bh-pilot elements.  H, C, N, O, F keep the legacy indices 0..4.
BH_ELEMENT_SYMBOLS: List[str] = [
    "H",
    "C",
    "N",
    "O",
    "F",
    "Si",
    "P",
    "S",
    "Cl",
    "Br",
    "Pd",
    "I",
]
BH_ATOMIC_NUMBERS: List[int] = [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 46, 53]
BH_ATOM_MAPPING: Dict[int, int] = {
    z: idx for idx, z in enumerate(BH_ATOMIC_NUMBERS)
}
BH_C2A: Dict[int, str] = {
    z: symbol for z, symbol in zip(BH_ATOMIC_NUMBERS, BH_ELEMENT_SYMBOLS)
}
BH_A2C: Dict[str, int] = {symbol: z for z, symbol in BH_C2A.items()}

NUM_BH_ELEMENTS: int = len(BH_ELEMENT_SYMBOLS)
BH_POS_DIM: int = 3
BH_CHARGE_DIM: int = 1
# 3 position + 12 one-hot + 1 charge column
BH_NODE_NFS: List[int] = [BH_POS_DIM + NUM_BH_ELEMENTS + BH_CHARGE_DIM] * 3
# Maximum atomic number in the bh-pilot vocabulary (Iodine, Z = 53)
BH_MAX_ATOMIC_NUMBER: float = float(max(BH_ATOMIC_NUMBERS))

CHARGE_MODES: Sequence[str] = ("drop", "rescale_max_z", "raw")
DEFAULT_CHARGE_MODE: str = "drop"


def validate_charge_mode(charge_mode: str) -> str:
    if charge_mode not in CHARGE_MODES:
        raise ValueError(
            f"Unknown charge_mode {charge_mode!r}; expected one of {list(CHARGE_MODES)}"
        )
    return charge_mode


def encode_nuclear_charge(
    atomic_numbers: Sequence[int],
    charge_mode: str = DEFAULT_CHARGE_MODE,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the ``(N, 1)`` charge feature column for ``atomic_numbers``.

    ``Z / 53.0`` is evaluated in float64 and cast to ``dtype`` so PyTorch and NumPy
    encoders agree for ``rescale_max_z``.
    """
    validate_charge_mode(charge_mode)
    z = np.asarray(atomic_numbers, dtype=np.float64).reshape(-1, 1)
    if charge_mode == "raw":
        values = z
    elif charge_mode == "rescale_max_z":
        values = z / BH_MAX_ATOMIC_NUMBER
    else:  # "drop"
        values = np.zeros_like(z)
    return torch.tensor(values, dtype=dtype)


def encode_element_features(
    atomic_numbers: Sequence[int],
    charge_mode: str = DEFAULT_CHARGE_MODE,
    atom_mapping: Dict[int, int] = BH_ATOM_MAPPING,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return the ``(N, n_elements + 1)`` feature tail ``[one_hot, charge]``.

    The position columns (3) are prepended by the dataset adapter to form *xh*.
    Unmapped atomic numbers raise ``KeyError`` listing the offending element.
    """
    n_elements = len(atom_mapping)
    unknown = sorted({int(z) for z in atomic_numbers if int(z) not in atom_mapping})
    if unknown:
        raise KeyError(f"Atomic numbers not in element vocabulary: {unknown}")
    indices = torch.tensor(
        [atom_mapping[int(z)] for z in atomic_numbers], dtype=torch.long
    )
    one_hot = torch.nn.functional.one_hot(indices, num_classes=n_elements).to(dtype)
    charge = encode_nuclear_charge(atomic_numbers, charge_mode=charge_mode, dtype=dtype)
    return torch.cat([one_hot, charge], dim=1)
