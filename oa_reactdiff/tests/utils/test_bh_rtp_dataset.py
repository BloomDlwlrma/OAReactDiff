"""Unit tests for the bh_rtp.v1 loader (serialization/shape/split logic only).

These use a tiny synthetic fixture created inside pytest tmp_path -- NOT real
bh-pilot data and NOT a substitute for Phase B GPU verification.
"""

from __future__ import annotations

import pytest
import torch

from oa_reactdiff.dataset.bh_rtp import (
    BH_SPLITS,
    BHRtpSchemaError,
    ProcessedBHReaction,
    resolve_split_npz_paths,
)
from oa_reactdiff.tests.utils.bh_rtp_fixture import write_tiny_bh_rtp_v1


@pytest.mark.parametrize("layout", ["flat", "splits_dir", "split_npz"])
def test_loader_roundtrip_all_layouts(tmp_path, layout):
    fx = write_tiny_bh_rtp_v1(tmp_path, layout=layout, with_sha256=True)
    ds = ProcessedBHReaction(
        data_dir=tmp_path, split="train", split_layout="auto", charge_mode="rescale_max_z"
    )
    assert len(ds) == 2
    sample = ds[0]
    n = 4
    for frag in range(3):
        assert int(sample[f"size_{frag}"]) == n
        assert sample[f"pos_{frag}"].shape == (n, 3)
        assert sample[f"one_hot_{frag}"].shape == (n, 12)
        assert sample[f"charge_{frag}"].shape == (n, 1)
        assert sample[f"mask_{frag}"].shape == (n,)
        # zero-COM re-centered per fragment
        assert torch.allclose(sample[f"pos_{frag}"].mean(dim=0), torch.zeros(3), atol=1e-5)
        # one-hot from vocabulary, charges rescaled Z/53
        one_hot = sample[f"one_hot_{frag}"]
        assert int(one_hot[:, 10].sum()) == 1  # Pd at index 10
        expected_pd_charge = 46.0 / 53.0
        pd_row = int(one_hot[:, 10].argmax())
        assert float(sample[f"charge_{frag}"][pd_row, 0]) == pytest.approx(expected_pd_charge, abs=1e-6)
    assert sample["condition"].shape == (1, 1)
    assert sample["condition"].dtype == torch.float32
    assert int(sample["condition"][0, 0]) == int(ds.records[0].total_charge)
    # metadata fields exposed
    assert isinstance(int(sample["ts_class_id"]), int)
    assert sample["reactive_mask"].dtype == torch.bool
    assert sample["reactive_mask"].shape == (12,)  # 3 fragments x 4 atoms
    assert sample["component_mask"].shape == (12,)
    assert "endpoint_tier" in sample and "is_double_ended_complete" in sample
    assert sample["dative_edges_json"] == "[[7,46]]"


def test_loader_condition_nf_1_is_total_charge(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    charges = [int(ds[i]["condition"][0, 0]) for i in range(len(ds))]
    assert charges == [int(r.total_charge) for r in ds.records]
    assert all(c in (-1, 0, 1) for c in charges)


def test_loader_collate_fn_matches_base_dataset_interface(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    batch = [ds[0], ds[1]]
    reps, conditions = ProcessedBHReaction.collate_fn(batch)
    assert isinstance(reps, list) and len(reps) == 3
    assert conditions.shape == (2, 1)
    for frag in range(3):
        assert reps[frag]["pos"].shape == (8, 3)
        assert reps[frag]["one_hot"].shape == (8, 12)
        assert reps[frag]["size"].tolist() == [4, 4]
        assert reps[frag]["mask"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    reps3, cond3, meta = ProcessedBHReaction.collate_with_metadata(batch)
    assert meta["ts_class_id"].shape == (2,)
    assert len(meta["dative_edges_json"]) == 2
    assert meta["is_double_ended_complete"].dtype == torch.bool


def test_loader_zero_leakage_split_preservation(tmp_path):
    """Splits are read verbatim from reactions table order; no reshuffle."""
    fx = write_tiny_bh_rtp_v1(tmp_path, layout="flat", reactions_per_split=2)
    for split in BH_SPLITS:
        ds = ProcessedBHReaction(data_dir=tmp_path, split=split)
        assert len(ds) == 2
        assert all(r.split == split for r in ds.records)
        assert [r.reaction_id for r in ds.records] == [f"{split}_0", f"{split}_1"]
    # ligands are disjoint across splits in the fixture
    lig = {
        split: {r.extra["ligand_id"] for r in ProcessedBHReaction(data_dir=tmp_path, split=split).records}
        for split in BH_SPLITS
    }
    assert lig["train"].isdisjoint(lig["val"])
    assert lig["train"].isdisjoint(lig["test"])
    assert lig["val"].isdisjoint(lig["test"])


def test_loader_sha256_mismatch_raises(tmp_path):
    fx = write_tiny_bh_rtp_v1(tmp_path, layout="flat", with_sha256=True)
    # Corrupt the train npz after manifest was written -> sha256 mismatch
    npz_path = fx["npz_paths"]["train"]
    with open(npz_path, "ab") as f:
        f.write(b"corrupt")
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train", strict_sha256=True)
    # Non-strict mode bypasses the checksum but still validates schema
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train", strict_sha256=False)
    assert len(ds) == 2


def test_loader_rejects_unknown_schema_and_missing_split(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    import json

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema_version"] = "bh_rtp.v0"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")
    with pytest.raises(FileNotFoundError):
        resolve_split_npz_paths(tmp_path, "val", split_layout="splits_dir")


def test_loader_rejects_nonzero_leakage_flag(tmp_path):
    fx = write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    import json

    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["quality_gates"] = {"ligand_leakage": 3}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")


def test_loader_charge_mode_drop_zeros_charge_column(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train", charge_mode="drop")
    s = ds[0]
    for frag in range(3):
        assert torch.all(s[f"charge_{frag}"] == 0.0)
