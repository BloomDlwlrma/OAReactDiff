"""Unit tests for bh-pilot evaluation aggregation/outputs, promotion, and chemistry gates.

These run on tiny synthetic tensors/fixtures only (no real bh-pilot data, no GPU).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch


def _fake_result(reaction_id="r0", ts_class="OA-TS", shot=0, rmsd=0.25, gates_pass=True):
    return {
        "reaction_id": reaction_id,
        "ts_class": ts_class,
        "ts_class_id": 0,
        "endpoint_tier": "double_ended",
        "is_double_ended_complete": True,
        "shot": shot,
        "rmsd": rmsd,
        "reactive_core_rmsd": rmsd / 2,
        "gates": {
            "has_pd": True,
            "pd_coordination_numbers": [4],
            "pd_coordination_pass": gates_pass,
            "pd_min_contact_distance": 2.1,
            "pd_clash": False,
            "min_interatomic_distance": 0.9,
            "clash_count": 0,
            "clash_pass": True,
            "reactive_core_min_distance": 1.0,
            "reactive_core_max_distance": 2.2,
            "reactive_core_pass": True,
            "dative_min_distance": 2.3,
            "dative_pass": True,
            "passed": gates_pass,
        },
        "generated_ts_pos": np.zeros((4, 3)),
        "reference_ts_pos": np.ones((4, 3)),
        "atomic_numbers": np.array([1, 6, 7, 46]),
    }


def test_aggregate_results_and_write_outputs(tmp_path):
    from oa_reactdiff.evaluate.evaluate_bh_pilot import (
        aggregate_results,
        write_outputs,
    )

    results = [
        _fake_result("r0", "OA-TS", 0, 0.20),
        _fake_result("r0", "OA-TS", 1, 0.40),
        _fake_result("r1", "RE-TS", 0, 0.30, gates_pass=False),
    ]
    summary = aggregate_results(results)
    assert summary["n_samples"] == 3
    assert summary["n_reactions"] == 2
    assert summary["rmsd"]["mean"] == pytest.approx(0.30)
    assert summary["rmsd"]["median"] == pytest.approx(0.30)
    assert summary["rmsd"]["n"] == 3
    assert "OA-TS" in summary["per_ts_class"] and "RE-TS" in summary["per_ts_class"]
    assert summary["per_ts_class"]["OA-TS"]["gates"]["n"] == 2
    assert summary["gates"]["n"] == 3
    assert summary["gates"]["pass_rate"] == pytest.approx(2 / 3)

    out = tmp_path / "eval_out"
    summary_with_manifest = write_outputs(results, summary, out, write_xyz=True)
    for name in (
        "summary.json",
        "per_reaction.jsonl",
        "summary_table.csv",
        "summary_table.md",
        "sha256_manifest.json",
    ):
        assert (out / name).is_file(), name
    # sample XYZ files written
    xyz_files = list((out / "samples").rglob("*.xyz"))
    assert len(xyz_files) == 3 * 2  # generated + reference per result
    manifest = json.loads((out / "sha256_manifest.json").read_text())
    import hashlib

    for rel, digest in manifest.items():
        p = out / rel
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest
    assert "sha256_manifest" in summary_with_manifest


def test_promote_checkpoint(tmp_path):
    from oa_reactdiff.evaluate.evaluate_bh_pilot import promote_checkpoint

    ckpt = tmp_path / "src.ckpt"
    ckpt.write_bytes(b"dummy-checkpoint-bytes")
    cfg_path = tmp_path / "cfg.yaml"
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig

    cfg_path.write_text(BhPilotConfig().to_yaml_text())
    target = tmp_path / "model_path" / "oareactdiff_bh_pilot"
    manifest = promote_checkpoint(
        ckpt, cfg_path, target, extra_metadata={"rmsd_mean": 0.2}
    )
    assert (target / "checkpoint.ckpt").is_file()
    assert (target / "config.json").is_file()
    assert (target / "metrics.json").is_file()
    assert (target / "manifest.json").is_file()
    assert manifest["checkpoint"]["sha256"] == __import__("hashlib").sha256(b"dummy-checkpoint-bytes").hexdigest()
    assert manifest["config"]["present"] is True


def test_promote_directory_is_gitignored_default():
    from oa_reactdiff.evaluate.evaluate_bh_pilot import DEFAULT_PROMOTE_DIRECTORY

    assert DEFAULT_PROMOTE_DIRECTORY == "model_path/oareactdiff_bh_pilot"
    repo_root = Path(__file__).resolve().parents[3]
    gitignore = (repo_root / ".gitignore").read_text(encoding="utf-8")
    assert "model_path/oareactdiff_bh_*/" in gitignore
    assert "results/" in gitignore
    assert "data/bh_pilot_rtp_v1/" in gitignore


def test_evaluate_diffusion_loss_with_tiny_fixture(tmp_path):
    from oa_reactdiff.dataset.bh_rtp import ProcessedBHReaction
    from oa_reactdiff.evaluate.evaluate_bh_pilot import evaluate_diffusion_loss
    from oa_reactdiff.tests.utils.bh_rtp_fixture import write_tiny_bh_rtp_v1
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    write_tiny_bh_rtp_v1(tmp_path, layout="flat", reactions_per_split=2)
    cfg = BhPilotConfig()
    cfg.model.num_layers = 1
    cfg.model.hidden_channels = 16
    cfg.model.num_radial = 8
    cfg.data.graph_mode = "intra_radius_plus_one_to_one_inter"
    cfg.data.charge_mode = "rescale_max_z"
    mod = _build_ddpm_module(cfg)
    ds = ProcessedBHReaction(data_dir=tmp_path, split="test", charge_mode="rescale_max_z")
    out = evaluate_diffusion_loss(mod, ds, [0, 1], batch_size=2, device=torch.device("cpu"))
    assert out["n_batches"] == 2
    assert out["n_samples"] == 2
    assert out["val_totloss"] is not None
    assert np.isfinite(out["val_totloss"])
