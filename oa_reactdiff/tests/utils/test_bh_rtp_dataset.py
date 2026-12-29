"""Unit tests for the bh_rtp.v1 loader (serialization/shape/split logic only).

These use a tiny synthetic fixture created inside pytest tmp_path that mirrors the
real builder output schema -- NOT real bh-pilot data and NOT a substitute for GPU
verification.
"""

from __future__ import annotations

import json

import pytest
import torch

from oa_reactdiff.dataset.bh_rtp import (
    BH_SPLITS,
    BH_TS_CLASS_TO_ID,
    BHRtpSchemaError,
    BHRtpSplitMissingError,
    ProcessedBHReaction,
    resolve_split_npz_paths,
)
from oa_reactdiff.tests.utils.bh_rtp_fixture import write_tiny_bh_rtp_v1


@pytest.mark.parametrize("layout", ["flat", "splits_dir", "split_npz"])
def test_loader_roundtrip_all_layouts(tmp_path, layout):
    write_tiny_bh_rtp_v1(tmp_path, layout=layout, with_sha256=True)
    ds = ProcessedBHReaction(
        data_dir=tmp_path, split="train", split_layout="auto", charge_mode="rescale_max_z"
    )
    assert len(ds) == 2
    sample = ds[0]
    n = 4
    assert int(sample["size_0"]) == n
    for frag in range(3):
        assert sample[f"pos_{frag}"].shape == (n, 3)
        assert sample[f"one_hot_{frag}"].shape == (n, 12)
        assert sample[f"charge_{frag}"].shape == (n, 1)
        assert sample[f"mask_{frag}"].shape == (n,)
        # zero-COM re-centered per fragment
        assert torch.allclose(sample[f"pos_{frag}"].mean(dim=0), torch.zeros(3), atol=1e-5)
        # one-hot from vocabulary, charges rescaled Z/53
        one_hot = sample[f"one_hot_{frag}"]
        assert int(one_hot[:, 10].sum()) == 1  # Pd at index 10
        assert int(one_hot[:, 2].sum()) == 1  # N at index 2
        pd_row = int(one_hot[:, 10].argmax())
        assert float(sample[f"charge_{frag}"][pd_row, 0]) == pytest.approx(46.0 / 53.0, abs=1e-6)
    assert sample["condition"].shape == (1, 1)
    assert sample["condition"].dtype == torch.float32
    assert int(sample["condition"][0, 0]) == int(ds.records[0].total_charge)
    # metadata fields exposed from npz + parquet
    assert isinstance(int(sample["ts_class_id"]), int)
    assert sample["reactive_mask"].dtype == torch.bool
    assert sample["reactive_mask"].shape == (12,)  # 3 fragments x 4 atoms
    assert sample["reactive_mask"][:4].tolist() == [True, True, False, False]
    assert sample["component_mask"].shape == (12,)
    assert sample["component_mask"][:4].tolist() == [0, 0, 0, 1]
    assert "endpoint_tier" in sample and "is_double_ended_complete" in sample
    assert sample["endpoint_tier_name"] == "xtb_relaxed_from_xtb_ts"
    # dative edges are atom-index pairs (not atomic numbers)
    assert sample["dative_edges_json"] == "[[2,3]]"
    assert ds.records[0].dative_edges == [[2, 3]]


def test_loader_condition_nf_1_is_total_charge(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    charges = [int(ds[i]["condition"][0, 0]) for i in range(len(ds))]
    assert charges == [int(r.total_charge) for r in ds.records]
    assert all(c in (-1, 0, 1) for c in charges)


def test_loader_ts_class_id_canonical_mapping(tmp_path):
    """Loader must respect the builder's canonical ts_class_to_id (RE-TS=1, DEP=2/3)."""
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    for rec in ds.records:
        assert rec.ts_class_id == BH_TS_CLASS_TO_ID[rec.ts_class]
    # canonical map (not name-order)
    assert BH_TS_CLASS_TO_ID == {
        "OA-TS": 0, "RE-TS": 1, "DEP-TS-MTBD": 2, "DEP-TS-tBuO": 3, "BHE-TS": 4
    }


def test_loader_collate_fn_matches_base_dataset_interface(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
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
    assert meta["endpoint_tier_name"] == ["xtb_relaxed_from_xtb_ts"] * 2
    assert len(meta["reactive_mask_fragments"]) == 3
    assert meta["reactive_mask_fragments"][0].shape == (8,)
    assert len(meta["component_mask_fragments"]) == 3


def test_loader_zero_leakage_split_preservation(tmp_path):
    """Splits are read verbatim from reactions table order; no reshuffle."""
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir", reactions_per_split=2)
    for split in BH_SPLITS:
        ds = ProcessedBHReaction(data_dir=tmp_path, split=split)
        assert len(ds) == 2
        assert all(r.split == split for r in ds.records)
        assert [r.extra["ligand_id"] for r in ds.records] == [
            100 + BH_SPLITS.index(split) * 2,
            101 + BH_SPLITS.index(split) * 2,
        ]
    lig = {
        split: {r.extra["ligand_id"] for r in ProcessedBHReaction(data_dir=tmp_path, split=split).records}
        for split in BH_SPLITS
    }
    assert lig["train"].isdisjoint(lig["val"])
    assert lig["train"].isdisjoint(lig["test"])
    assert lig["val"].isdisjoint(lig["test"])


def test_loader_sha256_mismatch_raises(tmp_path):
    fx = write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir", with_sha256=True)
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
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["schema"] = "bh_rtp.v0"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")
    # Remove val split file -> resolving it raises BHRtpSplitMissingError
    (tmp_path / "splits" / "val_coords.npz").unlink()
    with pytest.raises(BHRtpSplitMissingError):
        resolve_split_npz_paths(tmp_path, "val", split_layout="splits_dir")


def test_loader_missing_empty_split_handling(tmp_path):
    """Builder omits a split npz when it has 0 reactions; default raises, allow returns empty."""
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir", include_test=False)
    assert not (tmp_path / "splits" / "test_coords.npz").exists()
    assert json.loads((tmp_path / "manifest.json").read_text())["splits"]["reaction_counts"]["test"] == 0
    with pytest.raises(BHRtpSplitMissingError):
        ProcessedBHReaction(data_dir=tmp_path, split="test")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="test", allow_missing_split=True)
    assert len(ds) == 0
    assert ds.missing_split is True


def test_loader_rejects_nonzero_overlap_and_count_mismatch(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["splits"]["cross_split_ligand_overlap"] = {"train_and_val": 3}
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")
    manifest["splits"]["cross_split_ligand_overlap"] = {"train_and_val": 0}
    manifest["splits"]["reaction_counts"]["train"] = 99
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")


def test_loader_charge_mode_drop_zeros_charge_column(tmp_path):
    write_tiny_bh_rtp_v1(tmp_path, layout="splits_dir")
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train", charge_mode="drop")
    s = ds[0]
    for frag in range(3):
        assert torch.all(s[f"charge_{frag}"] == 0.0)


def test_loader_accepts_legacy_proposal_npz_names(tmp_path):
    """Legacy fixture names (num_atoms, pos_r/pos_ts/pos_p, total_charge) still load."""
    write_tiny_bh_rtp_v1(tmp_path, layout="flat")
    for split in ("train", "val", "test"):
        path = tmp_path / f"{split}.npz"
        d = dict(__import__("numpy").load(path, allow_pickle=False))
        d["num_atoms"] = __import__("numpy").diff(d["ptr"]).astype("int32")
        d["pos_r"], d["pos_ts"], d["pos_p"] = d.pop("r_pos"), d.pop("ts_pos"), d.pop("p_pos")
        d["total_charge"] = __import__("numpy").zeros(len(d["num_atoms"]), dtype="int8")
        __import__("numpy").savez_compressed(path, **d)
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train", split_layout="flat", strict_sha256=False)
    assert len(ds) == 2
    # parquet total_charge wins when present; legacy npz total_charge is fallback
    assert int(ds[0]["condition"][0, 0]) == int(ds.records[0].total_charge)
