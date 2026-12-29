from typing import Tuple, List, Dict

import torch
from torch import nn, Tensor

FEATURE_MAPPING = ["pos", "one_hot", "charge"]


class Normalizer(nn.Module):
    def __init__(
        self,
        norm_values: Tuple = (1.0, 1.0, 1.0),
        norm_biases: Tuple = (0.0, 0.0, 0.0),
        pos_dim: int = 3,
    ) -> None:
        super().__init__()
        self.norm_values = norm_values
        self.norm_biases = norm_biases
        self.pos_dim = pos_dim

    def normalize(self, representations: List[Dict]) -> List[Dict]:
        for ii in range(len(representations)):
            for jj, feature_type in enumerate(FEATURE_MAPPING):
                representations[ii][feature_type] = (
                    representations[ii][feature_type] - self.norm_biases[jj]
                ) / self.norm_values[jj]
        return representations

    def unnormalize(self, x: Tensor, ind: int) -> Tensor:
        return x * self.norm_values[ind] + self.norm_biases[ind]

    def normalize_xh(self, xh_list: List[Tensor]) -> List[Tensor]:
        """Normalize combined ``[pos, one_hot..., charge]`` tensors feature-wise.

        Used for fixed conditioning tensors (``xh_fixed`` in ``inpaint``) so they are
        scaled identically to the training-time ``representations``.
        """
        out = []
        for xh in xh_list:
            pos = xh[:, : self.pos_dim]
            one_hot = xh[:, self.pos_dim : -1]
            charge = xh[:, -1:]
            out.append(
                torch.cat(
                    [
                        (pos - self.norm_biases[0]) / self.norm_values[0],
                        (one_hot - self.norm_biases[1]) / self.norm_values[1],
                        (charge - self.norm_biases[2]) / self.norm_values[2],
                    ],
                    dim=1,
                )
            )
        return out

    def unnormalize_z(self, z_combined: List[Tensor]) -> List[Tensor]:
        for ii in range(len(z_combined)):
            z_combined[ii][:, : self.pos_dim] = self.unnormalize(
                z_combined[ii][:, : self.pos_dim], 0
            )
            z_combined[ii][:, self.pos_dim : -1] = self.unnormalize(
                z_combined[ii][:, self.pos_dim : -1], 1
            )
            z_combined[ii][:, -1:] = self.unnormalize(z_combined[ii][:, -1:], 2)
        return z_combined
