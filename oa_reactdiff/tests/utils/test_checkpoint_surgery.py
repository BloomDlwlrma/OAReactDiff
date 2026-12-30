"""Unit tests for checkpoint surgery tensor matching (synthetic LEFTNet-sized model)."""

from __future__ import annotations

import pytest
import torch

from oa_reactdiff.dataset.elements import BH_NODE_NFS
from oa_reactdiff.trainer import checkpoint_surgery as cs


def _tiny_leftnet_kwargs():
    # Small LEFTNet so tests run quickly while keeping the same tensor naming.
    return dict(
        pos_require_grad=False,
        cutoff=10.0,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        in_hidden_channels=8,
        reflect_equiv=True,
        legacy=True,
        update=True,
        pos_grad=False,
        single_layer_output=True,
        object_aware=True,
    )


def _make_legacy_reference_state_dict():
    """Build a legacy 5-element (9-wide) checkpoint state_dict via the reference model."""
    ref = cs._ReferenceModel(
        in_hidden_channels=8,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        condition_nf=1,
        condition_time=True,
        pos_dim=3,
        node_nfs=[9, 9, 9],
        leftnet_kwargs=_tiny_leftnet_kwargs(),
    )
    return ref.state_dict()


def test_vocab_dependent_key_count_is_24():
    legacy = _make_legacy_reference_state_dict()
    vocab_keys = [k for k in legacy if cs.is_vocab_dependent_key(k)]
    assert len(vocab_keys) == 24, sorted(vocab_keys)
    # 3 encoders + 3 decoders x 2 linear layers x (weight, bias)
    enc = [k for k in vocab_keys if ".encoders." in k]
    dec = [k for k in vocab_keys if ".decoders." in k]
    assert len(enc) == 12 and len(dec) == 12


def test_surgery_resizes_24_and_exact_matches_rest():
    legacy = _make_legacy_reference_state_dict()
    new_sd, report = cs.build_target_state_dict(
        pretrained_state_dict=legacy,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        in_hidden_channels=8,
        condition_nf=1,
        leftnet_kwargs=_tiny_leftnet_kwargs(),
        charge_mode="rescale_max_z",
        strict=True,
    )
    ref_new = cs._ReferenceModel(
        in_hidden_channels=8,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        condition_nf=1,
        condition_time=True,
        pos_dim=3,
        node_nfs=list(BH_NODE_NFS),
        leftnet_kwargs=_tiny_leftnet_kwargs(),
    )
    target_sd = ref_new.state_dict()
    assert set(new_sd) == set(target_sd)
    for k, v in new_sd.items():
        assert v.shape == target_sd[k].shape, k
    counts = cs.summary_counts(report)
    assert counts["missing"] == 0 and counts["unexpected"] == 0
    assert counts["resized"] == 24
    # every vocab-independent LEFTNet/schedule tensor was exact-copied
    assert counts["matched"] == len(legacy) - 24
    for k in report.matched:
        assert torch.equal(new_sd[k], legacy[k])


def test_surgery_does_not_mutate_legacy_tensors_and_preserves_hcno_f():
    legacy = _make_legacy_reference_state_dict()
    snapshots = {k: v.clone() for k, v in legacy.items()}
    new_sd, _ = cs.build_target_state_dict(
        pretrained_state_dict=legacy,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        charge_mode="rescale_max_z",
        leftnet_kwargs=_tiny_leftnet_kwargs(),
    )
    for k in legacy:
        assert torch.equal(legacy[k], snapshots[k])
    # Per fragment legacy f = node_nf - pos_dim = 9 - 3 = 6, hidden = 12;
    # bh f = 16 - 3 = 13, hidden = 26.
    for i in range(3):
        wkey = f"ddpm.dynamics.encoders.{i}.mlp.0.linear.weight"
        old = legacy[wkey]
        new = new_sd[wkey]
        assert old.shape == (12, 6) and new.shape == (26, 13)
        # existing hidden units (rows 0..11) copy H..F one-hot cols 0..4 verbatim
        assert torch.equal(new[:12, :5], old[:, :5])
        # new hidden units (rows 12..25) and new element cols (5..11) are zero
        assert torch.all(new[12:, :] == 0.0)
        assert torch.all(new[:, 5:12] == 0.0)
        # charge col 12 copies the old Z col 5 (same weight, feature now Z/53)
        assert torch.equal(new[:12, 12], old[:, 5])
        # new hidden biases rows 12..25 are zero; old 12 rows copied
        bkey = f"ddpm.dynamics.encoders.{i}.mlp.0.linear.bias"
        assert new_sd[bkey].shape == (26,)
        assert torch.equal(new_sd[bkey][:12], legacy[bkey])
        assert torch.all(new_sd[bkey][12:] == 0.0)
        # second encoder linear (E=6, hidden): old hidden cols copied, new cols zero
        w1 = f"ddpm.dynamics.encoders.{i}.mlp.1.linear.weight"
        old1, new1 = legacy[w1], new_sd[w1]
        assert old1.shape == (6, 12) and new1.shape == (6, 26)
        assert torch.equal(new1[:, :12], old1)
        assert torch.all(new1[:, 12:] == 0.0)
        assert torch.equal(new_sd[f"ddpm.dynamics.encoders.{i}.mlp.1.linear.bias"], legacy[f"ddpm.dynamics.encoders.{i}.mlp.1.linear.bias"])
        # decoder first linear (hidden, E): old rows copied, new rows zero
        d0w = f"ddpm.dynamics.decoders.{i}.mlp.0.linear.weight"
        d0b = f"ddpm.dynamics.decoders.{i}.mlp.0.linear.bias"
        assert torch.equal(new_sd[d0w][:12], legacy[d0w])
        assert torch.all(new_sd[d0w][12:] == 0.0)
        assert torch.equal(new_sd[d0b][:12], legacy[d0b])
        # decoder second linear (f, hidden): rows are features, cols hidden
        d1w = f"ddpm.dynamics.decoders.{i}.mlp.1.linear.weight"
        d1b = f"ddpm.dynamics.decoders.{i}.mlp.1.linear.bias"
        assert legacy[d1w].shape == (6, 12) and new_sd[d1w].shape == (13, 26)
        assert torch.equal(new_sd[d1w][:5, :12], legacy[d1w][:5, :12])
        assert torch.equal(new_sd[d1w][12, :12], legacy[d1w][5, :12])
        assert torch.all(new_sd[d1w][5:12, :] == 0.0)
        assert torch.all(new_sd[d1w][:, 12:] == 0.0)
        assert new_sd[d1b].shape == (13,)
        assert torch.equal(new_sd[d1b][:5], legacy[d1b][:5])
        assert torch.equal(new_sd[d1b][12], legacy[d1b][5])
        assert torch.all(new_sd[d1b][5:12] == 0.0)


def test_surgery_drop_zeroes_charge_column():
    legacy = _make_legacy_reference_state_dict()
    new_sd, _ = cs.build_target_state_dict(
        pretrained_state_dict=legacy,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        charge_mode="drop",
        leftnet_kwargs=_tiny_leftnet_kwargs(),
    )
    for i in range(3):
        key = f"ddpm.dynamics.encoders.{i}.mlp.0.linear.weight"
        assert torch.all(new_sd[key][:, 12] == 0.0)
        d1w = f"ddpm.dynamics.decoders.{i}.mlp.1.linear.weight"
        assert torch.all(new_sd[d1w][12, :] == 0.0)
    # raw charge mode keeps the old charge column verbatim
    new_sd_raw, _ = cs.build_target_state_dict(
        pretrained_state_dict=legacy,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        charge_mode="raw",
        leftnet_kwargs=_tiny_leftnet_kwargs(),
    )
    for i in range(3):
        key = f"ddpm.dynamics.encoders.{i}.mlp.0.linear.weight"
        assert torch.equal(new_sd_raw[key][:12, 12], legacy[key][:, 5])


def test_surgery_strict_raises_on_missing_or_unexpected_key():
    legacy = _make_legacy_reference_state_dict()
    # Remove one key -> missing
    broken = dict(legacy)
    broken.pop(next(iter(broken)))
    with pytest.raises(cs.CheckpointSurgeryError):
        cs.build_target_state_dict(
            pretrained_state_dict=broken,
            num_layers=2,
            hidden_channels=32,
            num_radial=16,
            charge_mode="drop",
            leftnet_kwargs=_tiny_leftnet_kwargs(),
            strict=True,
        )
    # Add an unexpected model key -> unexpected
    extra = dict(legacy)
    extra["ddpm.dynamics.model.unexpected_tensor"] = torch.zeros(1)
    with pytest.raises(cs.CheckpointSurgeryError):
        cs.build_target_state_dict(
            pretrained_state_dict=extra,
            num_layers=2,
            hidden_channels=32,
            num_radial=16,
            charge_mode="drop",
            leftnet_kwargs=_tiny_leftnet_kwargs(),
            strict=True,
        )
    # Shape mismatch on a vocab-independent tensor -> raises even though key exists
    bad_shape = dict(legacy)
    k = next(k for k in legacy if k.startswith("ddpm.dynamics.model.") and not cs.is_vocab_dependent_key(k))
    bad_shape[k] = torch.zeros(3)
    with pytest.raises(cs.CheckpointSurgeryError):
        cs.build_target_state_dict(
            pretrained_state_dict=bad_shape,
            num_layers=2,
            hidden_channels=32,
            num_radial=16,
            charge_mode="drop",
            leftnet_kwargs=_tiny_leftnet_kwargs(),
            strict=True,
        )


def test_surgery_skips_optimizer_and_callback_keys():
    legacy = _make_legacy_reference_state_dict()
    augmented = dict(legacy)
    augmented["optimizer_states"] = [{"state": {}}]
    augmented["callbacks"] = {"EMACallback": {}}
    _, report = cs.build_target_state_dict(
        pretrained_state_dict=augmented,
        num_layers=2,
        hidden_channels=32,
        num_radial=16,
        charge_mode="drop",
        leftnet_kwargs=_tiny_leftnet_kwargs(),
        strict=True,
    )
    assert "optimizer_states" in report.skipped
    assert "callbacks" in report.skipped


def test_real_pretrained_checkpoint_key_counts_if_available():
    """When the LFS blob is materialized, verify the audited 24/224 split directly."""
    from pathlib import Path

    ckpt = Path(__file__).resolve().parents[3] / "pretrained-ts1x-diff.ckpt"
    if not ckpt.is_file() or ckpt.stat().st_size < 1_000_000:
        pytest.skip("pretrained-ts1x-diff.ckpt LFS blob not materialized in this checkout")
    try:
        raw = torch.load(ckpt, map_location="cpu", weights_only=True)
        pytest.skip("legacy checkpoint unexpectedly loaded with weights_only=True")
    except Exception:
        pass
    ckpt = cs.load_legacy_checkpoint(ckpt, map_location="cpu")
    sd = ckpt["state_dict"]
    vocab = [k for k in sd if cs.is_vocab_dependent_key(k)]
    assert len(sd) == cs.NUM_TOTAL_STATE_TENSORS == 248
    assert len(vocab) == cs.NUM_VOCAB_DEPENDENT_TENSORS == 24
    assert len(sd) - len(vocab) == cs.NUM_VOCAB_INDEPENDENT_TENSORS == 224
