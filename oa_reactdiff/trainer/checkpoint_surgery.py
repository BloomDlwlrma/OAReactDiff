"""Checkpoint surgery for the Arm B (pretrained transfer) ``bh-pilot`` training arm.

``pretrained-ts1x-diff.ckpt`` (Lightning ``1.8.6``, committed via Git LFS) was trained
with a 5-element vocabulary (``node_nfs=[9, 9, 9]``, ``H/C/N/O/F``).  Instantiating a
model with the 12-element ``bh-pilot`` vocabulary (``node_nfs=[16, 16, 16]``) changes
the shapes of exactly **24** tensors - the two linear layers (weight + bias) of each of
the three fragment encoders and three fragment decoders.  The remaining **224** tensors
of ``LEFTNet`` + gamma schedules are vocabulary-independent and are copied verbatim
with strict shape verification.

Tensor accounting (verified against the audited checkpoint):

* ``24`` resized/rebuilt tensors: ``encoders.{0,1,2}.mlp.{0,1}.linear.{weight,bias}``
  and ``decoders.{0,1,2}.mlp.{0,1}.linear.{weight,bias}``:
  - ``encoders.{i}.mlp.0.linear.weight`` grows along the *input* width (9 -> 13):
    legacy ``[pos(3), one_hot(5), Z(1)]`` -> ``[pos(3), one_hot(12), charge(1)]``.
  - ``decoders.{i}.mlp.1.linear.{weight,bias}`` grows along the *output* width
    (9 -> 13) with the same column mapping.
  - The remaining encoder/decoder linears are shape-preserving and copied verbatim
    (still counted in the ``24`` vocabulary-dependent tensor group because they live
    in the encoder/decoder MLPs).
* ``224`` exact-matched ``LEFTNet`` + schedule tensors copied verbatim.
* Strict mode: any missing or unexpected state-dict key raises
  :class:`CheckpointSurgeryError`.

Legacy checkpoint loading uses ``torch.load(..., weights_only=False)`` (the upstream
checkpoint pickles ``oa_reactdiff.model.leftnet.LEFTNet`` as a class object inside
``hyper_parameters``).  Newly saved checkpoints store the *string* model key
(``"leftnet"``) and are loadable with ``weights_only=True``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import nn

from oa_reactdiff.dataset.elements import (
    BH_ATOM_MAPPING,
    BH_NODE_NFS,
    DEFAULT_CHARGE_MODE,
    validate_charge_mode,
)
from oa_reactdiff.model import LEFTNet
from oa_reactdiff.model.core import MLP
from oa_reactdiff.diffusion._schedule import PredefinedNoiseSchedule

# Legacy (pretrained Transition1x) element vocabulary: H, C, N, O, F at columns 0..4.
LEGACY_ATOM_MAPPING: Dict[int, int] = {1: 0, 6: 1, 7: 2, 8: 3, 9: 4}
LEGACY_NUM_ELEMENTS: int = len(LEGACY_ATOM_MAPPING)  # 5
LEGACY_FEATURE_DIM: int = 3 + LEGACY_NUM_ELEMENTS + 1  # pos(3) + one-hot(5) + charge(1) = 9
BH_FEATURE_DIM: int = len(BH_ATOM_MAPPING) + 1  # 12 one-hot + 1 charge = 13

# Expected tensor counts audited on pretrained-ts1x-diff.ckpt (248 state_dict tensors).
NUM_VOCAB_DEPENDENT_TENSORS = 24
NUM_VOCAB_INDEPENDENT_TENSORS = 224
NUM_TOTAL_STATE_TENSORS = NUM_VOCAB_DEPENDENT_TENSORS + NUM_VOCAB_INDEPENDENT_TENSORS

_VOCAB_DEPENDENT_PREFIXES = (
    "ddpm.dynamics.encoders.",
    "ddpm.dynamics.decoders.",
)


class CheckpointSurgeryError(ValueError):
    """Raised when the checkpoint does not match the expected tensor inventory."""


@dataclass
class SurgeryReport:
    matched: List[str] = field(default_factory=list)    # vocab-independent exact copies
    resized: List[str] = field(default_factory=list)    # vocab-dependent encoder/decoder tensors
    rebuild: List[str] = field(default_factory=list)    # resized + shape-preserving encoder/decoder parts
    skipped: List[str] = field(default_factory=list)    # optimizer/callback keys intentionally ignored
    missing: List[str] = field(default_factory=list)
    unexpected: List[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"checkpoint surgery: matched={len(self.matched)} "
            f"resized={len(self.resized)} rebuild={len(self.rebuild)} "
            f"skipped={len(self.skipped)} missing={len(self.missing)} "
            f"unexpected={len(self.unexpected)}"
        )


def load_legacy_checkpoint(
    checkpoint_path: str | Path,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load the upstream Lightning 1.8 checkpoint with ``weights_only=False``.

    This is the ONLY place that tolerates the legacy pickle globals (the ``LEFTNet``
    class object inside ``hyper_parameters["model"]``).  Newly saved checkpoints do
    not need this helper.
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return torch.load(checkpoint_path, map_location=map_location, weights_only=False)


def is_vocab_dependent_key(key: str) -> bool:
    return key.startswith(_VOCAB_DEPENDENT_PREFIXES)


def _feature_col_map(legacy_dim: int, new_dim: int) -> Dict[int, int]:
    """Map legacy feature columns ``[one_hot(H..F), Z]`` to new ``[one_hot(H..I), charge]``.

    Legacy indices ``0..4`` (H,C,N,O,F) map to the same indices; legacy index 5 (Z)
    maps to the last column ``new_dim - 1`` (charge).
    """
    mapping: Dict[int, int] = {}
    shared = min(LEGACY_NUM_ELEMENTS, new_dim - 1)
    for i in range(shared):
        mapping[i] = i
    mapping[legacy_dim - 1] = new_dim - 1
    return mapping


def _rebuild_vocab_dependent_tensor(
    key: str,
    old: torch.Tensor,
    target_shape: Tuple[int, ...],
    charge_mode: str,
) -> torch.Tensor:
    """Grow one encoder/decoder tensor from the legacy layout to the 12-element layout.

    Layout recap (per fragment, ``f = node_nf - pos_dim``, hidden = ``2f``):
      legacy: f=6 (5 one-hot + Z), hidden=12
      bh:     f=13 (12 one-hot + charge), hidden=26

    All 8 tensors per fragment (3 fragments = 24) are rebuilt:
      enc0.weight (hidden, f)      enc0.bias (hidden,)
      enc1.weight (E, hidden)      enc1.bias (E,)          [shape unchanged]
      dec0.weight (hidden, E)      dec0.bias (hidden,)
      dec1.weight (f, hidden)      dec1.bias (f,)

    Rules: existing hidden units (0..11) copy verbatim; new hidden units (12..25) are
    zero in both the producing and consuming layers, and new element columns
    (Si..I at feature indices 5..11, i.e. later feature rows/cols) are zero, so the
    step-0 output on H/C/N/O/F matches the pretrained checkpoint.  Charge column
    handling: ``raw`` copies the legacy Z column verbatim; ``rescale_max_z`` keeps
    the same weight on a feature that is now ``Z/53`` (smaller input, no Pd/I
    spike); ``drop`` zeroes it.
    """
    is_encoder = ".encoders." in key
    is_first = ".mlp.0.linear." in key
    is_weight = key.endswith(".weight")
    old_f = LEGACY_FEATURE_DIM - 3  # 6 (5 one-hot + Z)

    new_t = torch.zeros(target_shape, dtype=old.dtype)

    if is_weight:
        if is_encoder and is_first:
            # weight (hidden, f): rows hidden, cols feature
            rows = min(old.shape[0], target_shape[0])
            col_map = _feature_col_map(old_f, target_shape[1])
            for oc, nc in col_map.items():
                if oc == old_f - 1 and charge_mode == "drop":
                    continue
                new_t[:rows, nc] = old[:rows, oc]
            return new_t
        if is_encoder and not is_first:
            # weight (E, hidden): copy existing hidden cols
            rows = min(old.shape[0], target_shape[0])
            cols = min(old.shape[1], target_shape[1])
            new_t[:rows, :cols] = old[:rows, :cols]
            return new_t
        if (not is_encoder) and is_first:
            # weight (hidden, E): copy existing hidden rows
            rows = min(old.shape[0], target_shape[0])
            cols = min(old.shape[1], target_shape[1])
            new_t[:rows, :cols] = old[:rows, :cols]
            return new_t
        # decoder second weight (f, hidden): rows = feature, cols = hidden
        row_map = _feature_col_map(old_f, target_shape[0])
        cols = min(old.shape[1], target_shape[1])
        for orow, nrow in row_map.items():
            if orow == old_f - 1 and charge_mode == "drop":
                continue
            new_t[nrow, :cols] = old[orow, :cols]
        return new_t
    # ---- biases ----
    if is_encoder and is_first:
        rows = min(old.shape[0], target_shape[0])
        new_t[:rows] = old[:rows]
        return new_t
    if is_encoder and not is_first:
        if tuple(old.shape) != tuple(target_shape):
            raise CheckpointSurgeryError(
                f"{key}: bias shape changed {tuple(old.shape)} -> {tuple(target_shape)}"
            )
        return old.clone()
    if (not is_encoder) and is_first:
        rows = min(old.shape[0], target_shape[0])
        new_t[:rows] = old[:rows]
        return new_t
    # decoder second bias (f,)
    row_map = _feature_col_map(old_f, target_shape[0])
    for orow, nrow in row_map.items():
        if orow == old_f - 1 and charge_mode == "drop":
            continue
        new_t[nrow] = old[orow]
    return new_t


def build_target_state_dict(
    pretrained_state_dict: Dict[str, torch.Tensor],
    in_hidden_channels: int = 8,
    num_layers: int = 6,
    hidden_channels: int = 196,
    num_radial: int = 96,
    condition_nf: int = 1,
    condition_time: bool = True,
    pos_dim: int = 3,
    node_nfs: Optional[List[int]] = None,
    leftnet_kwargs: Optional[Dict[str, Any]] = None,
    charge_mode: str = DEFAULT_CHARGE_MODE,
    strict: bool = True,
) -> Tuple[Dict[str, torch.Tensor], SurgeryReport]:
    """Resize the 24 vocab-dependent tensors and exact-match the 224 vocab-independent ones.

    The resize is fully deterministic (verbatim copies + zero-init new hidden
    units / new element columns), so no RNG seed is involved.

    Args:
        pretrained_state_dict: full ``checkpoint["state_dict"]`` from
            ``pretrained-ts1x-diff.ckpt`` (model tensors only; ``state_dict`` keys).
        charge_mode: ``"drop"``, ``"rescale_max_z"`` or ``"raw"``.
        node_nfs: target per-fragment feature widths (default ``[16, 16, 16]``).
        strict: raise on any missing / unexpected model key.

    Returns:
        ``(new_state_dict, report)``.
    """
    validate_charge_mode(charge_mode)
    node_nfs = list(node_nfs or BH_NODE_NFS)
    embed_dim = in_hidden_channels - (1 if condition_time else 0) - condition_nf
    if embed_dim <= 0:
        raise CheckpointSurgeryError(
            f"in_hidden_channels={in_hidden_channels} leaves embed_dim={embed_dim}"
        )

    # Build a reference module to obtain exact target tensor names + shapes.
    ref = _ReferenceModel(
        in_hidden_channels=in_hidden_channels,
        num_layers=num_layers,
        hidden_channels=hidden_channels,
        num_radial=num_radial,
        condition_nf=condition_nf,
        condition_time=condition_time,
        pos_dim=pos_dim,
        node_nfs=node_nfs,
        leftnet_kwargs=leftnet_kwargs,
    )
    target_sd = ref.state_dict()
    report = SurgeryReport()
    new_sd: Dict[str, torch.Tensor] = {}

    # Keys in pretrained checkpoint that belong to the model (exclude optimizer etc.)
    ckpt_model_keys = {
        k: v
        for k, v in pretrained_state_dict.items()
        if k.startswith("ddpm.") or k.startswith("sampling_schedule.")
    }
    ignored = sorted(set(pretrained_state_dict) - set(ckpt_model_keys))
    report.skipped.extend(ignored)

    for key, target in target_sd.items():
        old = ckpt_model_keys.get(key)
        if old is None:
            report.missing.append(key)
            continue
        if is_vocab_dependent_key(key):
            new_sd[key] = _rebuild_vocab_dependent_tensor(
                key=key,
                old=old,
                target_shape=tuple(target.shape),
                charge_mode=charge_mode,
            )
            report.resized.append(key)
            report.rebuild.append(key)
        else:
            if old.shape != target.shape:
                raise CheckpointSurgeryError(
                    f"Shape mismatch for vocab-independent tensor {key}: "
                    f"{tuple(old.shape)} (ckpt) vs {tuple(target.shape)} (target)"
                )
            new_sd[key] = old.clone()
            report.matched.append(key)

    report.unexpected = sorted(set(ckpt_model_keys) - set(target_sd))
    if strict and (report.missing or report.unexpected):
        raise CheckpointSurgeryError(
            f"Strict surgery key mismatch: missing={report.missing[:8]} "
            f"unexpected={report.unexpected[:8]}"
        )
    return new_sd, report


class _ReferenceModel(nn.Module):
    """Carries the exact ``ddpm.dynamics.{encoders,decoders,model}`` + schedule keys."""

    def __init__(
        self,
        in_hidden_channels: int,
        num_layers: int,
        hidden_channels: int,
        num_radial: int,
        condition_nf: int,
        condition_time: bool,
        pos_dim: int,
        node_nfs: List[int],
        leftnet_kwargs: Optional[Dict[str, Any]] = None,
    ):
        super().__init__()
        embed_dim = in_hidden_channels - (1 if condition_time else 0) - condition_nf
        self.embed_dim = embed_dim
        self.ddpm = nn.Module()
        self.ddpm.dynamics = nn.Module()
        encoders = nn.ModuleList()
        decoders = nn.ModuleList()
        for i in range(len(node_nfs)):
            h = node_nfs[i] - pos_dim
            encoders.append(
                MLP(
                    in_dim=h,
                    out_dims=[2 * h, embed_dim],
                    activation="swish",
                    last_layer_no_activation=True,
                )
            )
            decoders.append(
                MLP(
                    in_dim=embed_dim,
                    out_dims=[2 * h, h],
                    activation="swish",
                    last_layer_no_activation=True,
                )
            )
        self.ddpm.dynamics.encoders = encoders
        self.ddpm.dynamics.decoders = decoders
        kwargs = dict(leftnet_kwargs or {})
        kwargs.setdefault("pos_require_grad", False)
        kwargs.setdefault("cutoff", 10.0)
        kwargs.setdefault("num_layers", num_layers)
        kwargs.setdefault("hidden_channels", hidden_channels)
        kwargs.setdefault("num_radial", num_radial)
        kwargs.setdefault("in_hidden_channels", in_hidden_channels)
        kwargs.setdefault("reflect_equiv", True)
        kwargs.setdefault("legacy", True)
        kwargs.setdefault("update", True)
        kwargs.setdefault("pos_grad", False)
        kwargs.setdefault("single_layer_output", True)
        kwargs.setdefault("object_aware", True)
        self.ddpm.dynamics.model = LEFTNet(**kwargs)
        # Schedule buffers present in pretrained-ts1x-diff.ckpt (cosine T=5000 and
        # sampling polynomial_2 T=150).  They are copied verbatim from the checkpoint;
        # these hardcoded values only shape the reference model's key inventory.
        self.ddpm.schedule = nn.Module()
        self.ddpm.schedule.gamma_module = PredefinedNoiseSchedule(
            noise_schedule="cosine", timesteps=5000, precision=1e-5
        )
        self.sampling_schedule = nn.Module()
        self.sampling_schedule.gamma_module = PredefinedNoiseSchedule(
            noise_schedule="polynomial_2", timesteps=150, precision=1e-5
        )


def summary_counts(report: SurgeryReport) -> Dict[str, int]:
    return {
        "matched": len(report.matched),
        "resized": len(report.resized),
        "rebuild": len(report.rebuild),
        "skipped": len(report.skipped),
        "missing": len(report.missing),
        "unexpected": len(report.unexpected),
    }
