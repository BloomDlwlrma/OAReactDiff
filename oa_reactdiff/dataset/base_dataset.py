import pickle
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F

from oa_reactdiff.dataset.elements import encode_nuclear_charge

# Legacy Transition1x/QM9 vocabulary (indices 0..4 of BH_ATOM_MAPPING).
ATOM_MAPPING = {
    1: 0,
    6: 1,
    7: 2,
    8: 3,
    9: 4,
}
n_element = len(list(ATOM_MAPPING.keys()))


class BaseDataset(Dataset):
    def __init__(
        self,
        npz_path,
        center=True,
        zero_charge=False,
        device="cpu",
        remove_h=False,
        n_fragment=3,
        atom_mapping: Optional[Dict[int, int]] = None,
        charge_mode: str = "raw",
    ) -> None:
        super().__init__()

        if ".npz" in str(npz_path):
            with np.load(npz_path, allow_pickle=True) as f:
                data = {key: val for key, val in f.items()}
        elif ".pkl" in str(npz_path):
            data = pickle.load(open(npz_path, "rb"))
        else:
            raise ValueError("data file should be either .npz or .pkl")

        self.raw_dataset = data
        self.n_samples = -1
        self.data = {}
        self.n_fragment = n_fragment

        self.remove_h = remove_h
        self.zero_charge = zero_charge
        self.center = center
        self.device = device
        # Legacy datasets keep the 5-element vocabulary and raw Z behaviour.
        self.atom_mapping = ATOM_MAPPING if atom_mapping is None else atom_mapping
        self.n_element = len(self.atom_mapping)
        self.charge_mode = "raw" if charge_mode == "raw" else charge_mode

    def __len__(self):
        return len(self.data["size_0"])

    def __getitem__(self, idx):
        return {key: val[idx] for key, val in self.data.items()}

    @staticmethod
    def collate_fn(batch):
        sizes = []
        for k in batch[0].keys():
            if "size" in k:
                sizes.append(int(k.split("_")[-1]))
        n_fragment = len(sizes)
        out = [{} for _ in range(n_fragment)]
        res = {}
        for prop in batch[0].keys():
            # Per-fragment tensors are named `<name>_<fragment_idx>`.
            suffix = prop.rsplit("_", 1)[-1]
            is_fragment_key = suffix.isdigit()
            if is_fragment_key:
                idx = int(suffix)
                _prop = prop[: -(len(suffix) + 1)]
            if is_fragment_key and "size" in _prop:
                out[idx][_prop] = torch.tensor(
                    [x[prop] for x in batch],
                    device=batch[0][prop].device,
                )
            elif is_fragment_key and "mask" in _prop:
                # make sure indices in batch start at zero (needed for
                # torch_scatter)
                out[idx][_prop] = torch.cat(
                    [
                        i * torch.ones(len(x[prop]), device=x[prop].device).long()
                        for i, x in enumerate(batch)
                    ],
                    dim=0,
                )
            elif is_fragment_key:
                out[idx][_prop] = torch.cat([x[prop] for x in batch], dim=0)
            elif prop in ["condition", "target", "rmsd", "ediff"]:
                res[prop] = torch.cat([x[prop] for x in batch], dim=0)
            # Other scalar/metadata keys (e.g. ts_class_id) are not part of the
            # (representations, conditions) contract; they are collated separately
            # by dataset-specific `collate_with_metadata` helpers.
        if len(list(res.keys())) == 1:
            return out, res["condition"]
        return out, res

    def _encode_charge(self, atomic_numbers) -> torch.Tensor:
        """Return the normalized (N, 1) charge column for the dataset's charge_mode."""
        values = encode_nuclear_charge(
            atomic_numbers, charge_mode=self.charge_mode, dtype=torch.float32
        )
        return values.to(self.device)

    def patch_dummy_molecules(self, idx):
        self.data[f"size_{idx}"] = torch.ones_like(
            self.data[f"size_0"],
            device=self.device,
        )
        self.data[f"pos_{idx}"] = [
            torch.tensor(
                [[0, 0, 0]],
                device=self.device,
            )
            for _ in range(self.n_samples)
        ]

        self.data[f"one_hot_{idx}"] = [
            torch.tensor(
                [0],
                device=self.device,
            )
            for _ in range(self.n_samples)
        ]
        self.data[f"one_hot_{idx}"] = [
            F.one_hot(_z, num_classes=self.n_element)
            for _z in self.data[f"one_hot_{idx}"]
        ]

        self.data[f"charge_{idx}"] = [
            torch.zeros(
                size=(1, 1),
                dtype=torch.float32 if self.charge_mode != "raw" else torch.int64,
                device=self.device,
            )
            for _ in range(self.n_samples)
        ]

        self.data[f"mask_{idx}"] = [
            torch.zeros(
                size=(1,),
                dtype=torch.int64,
                device=self.device,
            )
            for _ in range(self.n_samples)
        ]

    def process_molecules(
        self, dataset_name, n_samples, idx, append_charge=None, position_key="positions"
    ):
        data = getattr(self, dataset_name)
        self.data[f"size_{idx}"] = torch.tensor(data["num_atoms"], device=self.device)
        self.data[f"pos_{idx}"] = [
            torch.tensor(
                data[position_key][ii][: data["num_atoms"][ii]],
                device=self.device,
                dtype=torch.float32,
            )
            for ii in range(n_samples)
        ]

        atom_mapping = self.atom_mapping
        self.data[f"one_hot_{idx}"] = [
            torch.tensor(
                [
                    atom_mapping[int(_at)]
                    for _at in data["charges"][ii][: data["num_atoms"][ii]]
                ],
                device=self.device,
            )
            for ii in range(n_samples)
        ]
        self.data[f"one_hot_{idx}"] = [
            F.one_hot(_z, num_classes=self.n_element)
            for _z in self.data[f"one_hot_{idx}"]
        ]

        if self.zero_charge:
            self.data[f"charge_{idx}"] = [
                torch.zeros(
                    size=(_size, 1),
                    dtype=torch.float32 if self.charge_mode != "raw" else torch.int64,
                    device=self.device,
                )
                for _size in data["num_atoms"]
            ]
        else:
            if append_charge is None:
                self.data[f"charge_{idx}"] = [
                    self._encode_charge(data["charges"][ii][: data["num_atoms"][ii]])
                    for ii in range(n_samples)
                ]
            else:
                self.data[f"charge_{idx}"] = [
                    torch.cat(
                        [
                            self._encode_charge(
                                data["charges"][ii][: data["num_atoms"][ii]]
                            ),
                            torch.full(
                                (data["num_atoms"][ii], 1),
                                float(append_charge),
                                device=self.device,
                            ),
                        ],
                        dim=1,
                    )
                    for ii in range(n_samples)
                ]

        self.data[f"mask_{idx}"] = [
            torch.zeros(
                size=(_size,),
                dtype=torch.int64,
                device=self.device,
            )
            for _size in data["num_atoms"]
        ]

        if self.center:
            self.data[f"pos_{idx}"] = [
                pos - torch.mean(pos, dim=0) for pos in self.data[f"pos_{idx}"]
            ]
