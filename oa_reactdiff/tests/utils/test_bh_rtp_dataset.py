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


# ---------------------------------------------------------------- clean-only policy
def _clean_fixture(tmp_path, **kwargs):
    """3 train rows: 1 clean, 1 restrained_weak (excluded), 1 failed (excluded)."""
    return write_tiny_bh_rtp_v1(
        tmp_path,
        layout="splits_dir",
        reactions_per_split=3,
        endpoint_sources={
            "train": [
                ("pushoff", "restrained_fallback"),  # clean
                ("restrained_weak", "pushoff"),      # weak -> excluded
                ("pushoff", "failed"),               # failed -> excluded
            ],
            "val": [("pushoff", "pushoff")],
            "test": [("restrained_fallback", "restrained_fallback")],
        },
        **kwargs,
    )


def test_clean_only_default_excludes_weak_and_failed(tmp_path):
    _clean_fixture(tmp_path)
    # Default clean-only: only the 1 clean train row (of 3), is_clean True.
    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    assert len(ds) == 1
    assert ds.n_clean == 1 and ds.n_complete == 3
    rec = ds.records[0]
    assert rec.is_clean is True
    assert rec.extra["endpoint_source_r"] == "pushoff"
    assert rec.extra["endpoint_source_p"] == "restrained_fallback"
    assert bool(ds[0]["is_clean"]) is True
    assert ds[0]["condition"].shape == (1, 1)
    # val/test rows are clean by predicate (all 3 rows each in the fixture).
    assert len(ProcessedBHReaction(data_dir=tmp_path, split="val")) == 3
    assert len(ProcessedBHReaction(data_dir=tmp_path, split="test")) == 3


def test_include_non_clean_returns_all_complete_rows(tmp_path):
    _clean_fixture(tmp_path)
    ds_raw = ProcessedBHReaction(data_dir=tmp_path, split="train", include_non_clean=True)
    assert len(ds_raw) == 3
    assert ds_raw.n_clean == 1 and ds_raw.n_complete == 3
    assert [bool(ds_raw[i]["is_clean"]) for i in range(len(ds_raw))] == [True, False, False]
    assert [r.is_clean for r in ds_raw.records] == [True, False, False]
    srcs = [(r.extra["endpoint_source_r"], r.extra["endpoint_source_p"]) for r in ds_raw.records]
    assert srcs == [
        ("pushoff", "restrained_fallback"),
        ("restrained_weak", "pushoff"),
        ("pushoff", "failed"),
    ]


def test_clean_mask_uses_coord_split_idx_not_parquet_position(tmp_path):
    """coord_split_idx maps a parquet row to its npz position; a weak row before a
    clean row must not shift the clean row's coordinates."""
    import numpy as np

    _clean_fixture(tmp_path)
    # Save the npz ts_pos rows (per-reaction 4-atom blocks) to compare.
    raw = np.load(tmp_path / "splits" / "train_coords.npz")
    ts_blocks = raw["ts_pos"].reshape(3, 4, 3)

    ds_clean = ProcessedBHReaction(data_dir=tmp_path, split="train")
    assert len(ds_clean) == 1
    rec = ds_clean.records[0]
    assert rec.extra["coord_split_idx"] == 0  # first train parquet row (clean)
    # zero-COM re-centering: compare centered ts block 0 from the npz
    block0 = ts_blocks[0] - ts_blocks[0].mean(0, keepdims=True)
    assert np.allclose(ds_clean[0]["pos_1"].numpy(), block0, atol=1e-5)

    # Now make the FIRST row non-clean and the SECOND row clean -> the clean row
    # must be mapped to npz position 1 (coord_split_idx=1), not parquet position 0.
    write_tiny_bh_rtp_v1(
        tmp_path,
        layout="splits_dir",
        reactions_per_split=3,
        endpoint_sources={
            "train": [
                ("restrained_weak", "pushoff"),      # idx 0 weak
                ("pushoff", "restrained_fallback"),  # idx 1 clean
                ("pushoff", "failed"),               # idx 2 failed
            ],
            "val": [("pushoff", "pushoff")],
            "test": [("restrained_fallback", "restrained_fallback")],
        },
    )
    raw2 = np.load(tmp_path / "splits" / "train_coords.npz")
    ts_blocks2 = raw2["ts_pos"].reshape(3, 4, 3)
    ds2 = ProcessedBHReaction(data_dir=tmp_path, split="train")
    assert len(ds2) == 1
    assert ds2.records[0].extra["coord_split_idx"] == 1
    block1 = ts_blocks2[1] - ts_blocks2[1].mean(0, keepdims=True)
    assert np.allclose(ds2[0]["pos_1"].numpy(), block1, atol=1e-5)
    assert not np.allclose(ds2[0]["pos_1"].numpy(), ts_blocks2[0] - ts_blocks2[0].mean(0, keepdims=True), atol=1e-3)


def test_incomplete_row_with_negative_coord_split_idx_never_indexed(tmp_path):
    """A parquet row with coord_split_idx=-1 (incomplete, failed) is excluded from
    both the clean view and the include_non_clean view and never shifts indexing."""
    write_tiny_bh_rtp_v1(
        tmp_path,
        layout="splits_dir",
        reactions_per_split=2,
        include_incomplete_train_row=True,
        endpoint_sources={"train": [("pushoff", "restrained_fallback")] * 2},
    )
    import json as _json
    manifest = _json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["counts"]["total_rows"] == 2 + 2 + 2 + 1  # +1 incomplete train
    assert manifest["counts"]["complete_rows"] == 6
    assert manifest["counts"]["incomplete_rows"] == 1
    assert manifest["splits"]["reaction_counts"]["train"] == 2  # complete rows only

    ds_clean = ProcessedBHReaction(data_dir=tmp_path, split="train")
    assert len(ds_clean) == 2
    assert ds_clean.n_complete == 2
    assert all(r.is_clean for r in ds_clean.records)
    ds_raw = ProcessedBHReaction(data_dir=tmp_path, split="train", include_non_clean=True)
    assert len(ds_raw) == 2  # incomplete row excluded even in the raw view
    assert all(r.reaction_id != "bh_g99999_BHE-TS_999" for r in ds_raw.records)


def test_explicit_is_clean_column_is_used_when_present(tmp_path):
    """When the manifest/parquet carries an is_clean column it is authoritative."""
    write_tiny_bh_rtp_v1(
        tmp_path,
        layout="splits_dir",
        reactions_per_split=3,
        endpoint_sources={
            # all rows look clean by endpoint sources ...
            "train": [("pushoff", "restrained_fallback")] * 3,
            "val": [("pushoff", "pushoff")],
            "test": [("restrained_fallback", "restrained_fallback")],
        },
        add_is_clean_column=True,
    )
    # ... then override the is_clean column to flag rows 1 and 2 as non-clean.
    import json as _json
    table_path = tmp_path / "reactions.jsonl"
    lines = [json.loads(l) for l in table_path.read_text().splitlines() if l.strip()]
    train_seen = 0
    for l in lines:
        if l["split"] == "train":
            l["is_clean"] = train_seen == 0
            train_seen += 1
    table_path.write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    # recompute checksum in manifest so sha256 validation still passes
    import hashlib
    manifest = _json.loads((tmp_path / "manifest.json").read_text())
    manifest["files"]["reactions.jsonl"]["sha256"] = hashlib.sha256(table_path.read_bytes()).hexdigest()
    manifest["files"]["reactions.jsonl"]["bytes"] = table_path.stat().st_size
    (tmp_path / "manifest.json").write_text(_json.dumps(manifest))

    ds = ProcessedBHReaction(data_dir=tmp_path, split="train")
    assert len(ds) == 1
    assert ds.records[0].is_clean is True
    ds_raw = ProcessedBHReaction(data_dir=tmp_path, split="train", include_non_clean=True)
    assert [bool(ds_raw[i]["is_clean"]) for i in range(3)] == [True, False, False]


def test_manifest_clean_counts_validated_when_present(tmp_path):
    _clean_fixture(tmp_path)
    import json as _json
    manifest = _json.loads((tmp_path / "manifest.json").read_text())
    # matching declared clean count (train 1) is accepted
    manifest["splits"]["clean_reaction_counts"] = {"train": 1, "val": 1, "test": 1}
    (tmp_path / "manifest.json").write_text(_json.dumps(manifest))
    assert len(ProcessedBHReaction(data_dir=tmp_path, split="train")) == 1
    # wrong declared clean count is rejected
    manifest["splits"]["clean_reaction_counts"]["train"] = 2
    (tmp_path / "manifest.json").write_text(_json.dumps(manifest))
    with pytest.raises(BHRtpSchemaError):
        ProcessedBHReaction(data_dir=tmp_path, split="train")
