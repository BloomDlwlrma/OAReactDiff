"""Unit tests for metal-aware Pd chemistry gates and PL 2.4 hook compatibility."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
import torch


# ---------------------------------------------------------------- chemistry gates
def _pd_complex_coords():
    """Pd with 4 donors (P at 2.3, N at 2.1, C at 2.05, Cl at 2.35) in a realistic sphere."""
    coords = np.array(
        [
            [0.0, 0.0, 0.0],        # 0 Pd (Z=46)
            [2.30, 0.0, 0.0],       # 1 P (15)
            [0.0, 2.10, 0.0],       # 2 N (7)
            [0.0, 0.0, 2.05],       # 3 C (6)
            [0.0, 0.0, -2.35],      # 4 Cl (17)
            [-3.0, 0.0, 0.0],       # 5 C (6) far ligand atom
            [-3.9, 0.0, 0.0],       # 6 H (1) bonded to C
        ],
        dtype=np.float64,
    )
    z = [46, 15, 7, 6, 17, 6, 1]
    return coords, z


def test_pd_coordination_sphere_pass_and_numbers():
    from oa_reactdiff.evaluate.bh_chemistry_gates import pd_coordination_sphere

    coords, z = _pd_complex_coords()
    res = pd_coordination_sphere(coords, z)
    assert res["has_pd"] is True
    assert res["coordination_numbers"] == [4]
    assert res["pass"] is True
    assert res["clash"] is False
    assert res["min_contact_distance"] == pytest.approx(2.05, abs=1e-6)


def test_pd_coordination_sphere_flags_overcoordination_and_clash():
    from oa_reactdiff.evaluate.bh_chemistry_gates import pd_coordination_sphere

    coords = np.array(
        [
            [0.0, 0.0, 0.0],   # Pd
            [1.0, 0.0, 0.0],   # Cl too close (clash, <1.8)
            [2.2, 0.0, 0.0],   # P
            [0.0, 2.2, 0.0],   # N
        ]
    )
    z = [46, 17, 15, 7]
    res = pd_coordination_sphere(coords, z, expected_min_donors=2, expected_max_donors=4)
    assert res["clash"] is True
    assert res["coordination_numbers"] == [2]  # only P and N within [2.0, 2.75]


def test_pd_absent_passes_trivially():
    from oa_reactdiff.evaluate.bh_chemistry_gates import pd_coordination_sphere

    coords = np.array([[0.0, 0.0, 0.0], [1.09, 0.0, 0.0]])
    z = [6, 1]
    res = pd_coordination_sphere(coords, z)
    assert res["has_pd"] is False
    assert res["pass"] is True


def test_min_interatomic_clash_check():
    from oa_reactdiff.evaluate.bh_chemistry_gates import min_interatomic_clash_check

    # normal geometry: no clash (C-C 1.54, C-H 1.09)
    coords = np.array([[0.0, 0.0, 0.0], [1.54, 0.0, 0.0], [-1.09, 0.0, 0.0]])
    z = [6, 6, 1]
    res = min_interatomic_clash_check(coords, z)
    assert res["pass"] is True
    assert res["clash_count"] == 0
    assert res["min_distance"] == pytest.approx(1.09, abs=1e-6)
    # overlapping heavy atoms clash
    coords_bad = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    res_bad = min_interatomic_clash_check(coords_bad, [6, 6])
    assert res_bad["pass"] is False
    assert res_bad["clash_count"] == 1


def test_reactive_mask_spread_is_descriptor_only_and_bond_check_is_passfail():
    from oa_reactdiff.evaluate.bh_chemistry_gates import (
        reactive_bond_distance_check,
        reactive_core_distance_check,
        reactive_mask_spread_descriptor,
    )

    coords = np.array(
        [
            [0.0, 0.0, 0.0],   # Pd
            [2.05, 0.0, 0.0],  # C
            [4.2, 0.0, 0.0],   # N -- 4.2 from Pd (real reactive_mask spans 3.9-6.9 A)
        ]
    )
    mask = [True, True, True]
    # Spread is a reported descriptor only, never pass/fail.
    spread = reactive_mask_spread_descriptor(coords, mask)
    assert spread["max_distance"] == pytest.approx(4.2)
    # No active bonds supplied -> non-failing no-op.
    res_no_bonds = reactive_bond_distance_check(coords, None)
    assert res_no_bonds["pass"] is True and res_no_bonds["checked"] == 0
    # Active bonds within the window pass; out-of-window fails.
    res_ok = reactive_bond_distance_check(coords, [[0, 1], [1, 2]])
    assert res_ok["pass"] is True and res_ok["checked"] == 2
    assert res_ok["max_distance"] == pytest.approx(2.15, abs=1e-6)
    res_bad = reactive_bond_distance_check(coords, [[0, 2]])
    assert res_bad["pass"] is False
    # Deprecated wrapper keeps the spread as descriptor and scores active bonds.
    wrapped = reactive_core_distance_check(coords, mask, active_bond_pairs=[[0, 1]])
    assert wrapped["max_distance"] == pytest.approx(4.2)
    assert wrapped["pass"] is True


def test_real_pilot_reference_ts_gates_all_pass():
    """Calibration: the 10 real bh_rtp.v1 pilot reference TS geometries pass the gates."""
    import json
    from pathlib import Path

    from oa_reactdiff.evaluate.bh_chemistry_gates import (
        evaluate_geometry_gates,
        summarize_gate_rows,
    )

    fixture = Path(__file__).parent / "fixtures" / "bh_pilot_pilot10_reference_ts.json"
    data = json.loads(fixture.read_text())
    records = data["records"]
    assert len(records) == 10
    rows = []
    for rec in records:
        coords = np.asarray(rec["coords"], dtype=np.float64)
        z = rec["atomic_numbers"]
        g = evaluate_geometry_gates(
            coords,
            z,
            reactive_mask=rec["reactive_mask"],
            dative_edges=rec["dative_edges"],
            active_bond_pairs=rec["active_bond_pairs"],
        )
        rows.append(g.to_dict())
        assert g.passed, (rec["reference_id"], g.to_dict())
    summary = summarize_gate_rows(rows)
    assert summary["pass_rate"] == 1.0
    assert summary["pd_coordination_pass_rate"] == 1.0
    assert summary["clash_pass_rate"] == 1.0
    assert summary["reactive_bond_pass_rate"] == 1.0
    assert summary["dative_pass_rate"] == 1.0
    # Pd coordination numbers on real references are 3-8 (bisphosphine complexes up to 8).
    all_cns = [c for r in rows for c in r["pd_coordination_numbers"]]
    assert all_cns and min(all_cns) >= 3 and max(all_cns) <= 8


def test_obviously_bad_synthetic_geometries_fail():
    """Synthetic bad structures must still fail the gates."""
    from oa_reactdiff.evaluate.bh_chemistry_gates import evaluate_geometry_gates

    # Pd detached >3.5 A from all donors -> coordination fails.
    coords = np.array(
        [
            [0.0, 0.0, 0.0],     # Pd
            [5.0, 0.0, 0.0],     # P (5 A away)
            [0.0, 5.0, 0.0],     # N (5 A away)
        ]
    )
    g = evaluate_geometry_gates(coords, [46, 15, 7], reactive_mask=[True, True, True])
    assert g.pd_coordination_pass is False
    assert g.passed is False

    # Atom overlap <0.5 A -> clash fail.
    coords_overlap = np.array(
        [
            [0.0, 0.0, 0.0],     # Pd
            [0.4, 0.0, 0.0],     # C overlapping
            [2.1, 0.0, 0.0],     # P
            [-2.1, 0.0, 0.0],    # N
        ]
    )
    g2 = evaluate_geometry_gates(coords_overlap, [46, 6, 15, 7])
    assert g2.pd_clash is True
    assert g2.clash_pass is False
    assert g2.passed is False

    # Active bond too long -> reactive bond fail.
    coords_bond = np.array(
        [
            [0.0, 0.0, 0.0],
            [2.1, 0.0, 0.0],
            [-2.1, 0.0, 0.0],
            [0.0, 2.2, 0.0],
            [4.5, 0.0, 0.0],
        ]
    )
    g3 = evaluate_geometry_gates(
        coords_bond, [46, 6, 6, 15, 7], active_bond_pairs=[[0, 4]]
    )
    assert g3.reactive_bond_pass is False
    assert g3.passed is False


def test_dative_geometry_check():
    from oa_reactdiff.evaluate.bh_chemistry_gates import dative_geometry_check

    coords, z = _pd_complex_coords()
    # Pd(0) - P(1) distance 2.30 -> passes
    res = dative_geometry_check(coords, [{"src": 0, "dst": 1}])
    assert res["pass"] is True and res["n_checked"] == 1
    assert res["min_distance"] == pytest.approx(2.30)
    # too long pair (Pd0 - C5 = 3.0 boundary inclusive passes; use H6 at 3.9 A -> fails)
    res_bad = dative_geometry_check(coords, [[0, 6]])
    assert res_bad["pass"] is False
    # element-pair entries cannot be distance-checked -> skipped
    res_skip = dative_geometry_check(coords, [["Pd", "P"]])
    assert res_skip["n_checked"] == 0 and res_skip["n_skipped"] == 1
    assert res_skip["pass"] is True


def test_evaluate_geometry_gates_and_summary():
    from oa_reactdiff.evaluate.bh_chemistry_gates import (
        evaluate_geometry_gates,
        summarize_gate_rows,
    )

    coords, z = _pd_complex_coords()
    # Reaction core = Pd + coordinated C only (dist 2.05, within the [0.7, 3.0] window).
    mask = [True, False, False, True, False, False, False]
    g = evaluate_geometry_gates(coords, z, reactive_mask=mask, dative_edges=[{"src": 0, "dst": 1}])
    assert g.has_pd is True
    assert g.pd_coordination_numbers == [4]
    assert g.passed is True
    d = g.to_dict()
    assert d["passed"] is True and d["has_pd"] is True
    summary = summarize_gate_rows([d, d])
    assert summary["n"] == 2
    assert summary["pass_rate"] == 1.0
    assert summary["n_with_pd"] == 2


# ------------------------------------------------------------ PL 2.4 hook interface
def test_pl_240_hook_signatures_and_removed_hooks():
    from pytorch_lightning import LightningModule

    from oa_reactdiff.trainer.pl_trainer import ConfModule, DDPMModule

    # removed PL 1.x hooks must not exist
    for cls in (DDPMModule, ConfModule):
        assert not hasattr(cls, "validation_epoch_end")
        assert not hasattr(cls, "training_epoch_end")
        # PL 2.x hooks exist
        assert hasattr(cls, "on_validation_epoch_end")
        assert hasattr(cls, "on_train_epoch_end")
        # configure_gradient_clipping takes (self, optimizer, gradient_clip_val, gradient_clip_algorithm)
        sig = inspect.signature(cls.configure_gradient_clipping)
        params = list(sig.parameters)
        assert params == [
            "self", "optimizer", "gradient_clip_val", "gradient_clip_algorithm"
        ], params
    # `LightningModule` in PL 2.4 defines `on_validation_epoch_end(self)` (no args)
    base_sig = inspect.signature(LightningModule.on_validation_epoch_end)
    assert list(base_sig.parameters) == ["self"]


def test_model_key_is_string_in_hyper_parameters(monkeypatch):
    from oa_reactdiff.trainer.pl_trainer import (
        MODEL_KEY_LEFTNET,
        model_key_for,
        resolve_model_module,
    )
    from oa_reactdiff.model import LEFTNet

    assert model_key_for(LEFTNet) == MODEL_KEY_LEFTNET == "leftnet"
    assert model_key_for("leftnet") == "leftnet"
    assert resolve_model_module("leftnet") is LEFTNet
    assert resolve_model_module(LEFTNet) is LEFTNet
    with pytest.raises(KeyError):
        resolve_model_module("bogus")


def test_configure_optimizers_plateau_dict_interface():
    """ReduceLROnPlateau must be returned as a Lightning dict with a monitor."""
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    cfg = BhPilotConfig()
    cfg.model.num_layers = 1
    cfg.model.hidden_channels = 32
    cfg.model.num_radial = 8
    cfg.data.node_nfs = [16, 16, 16]
    cfg.training.lr_schedule_type = "plateau"
    cfg.training.lr_schedule_config = {"mode": "min", "patience": 5}
    module = _build_ddpm_module(cfg)
    opt_cfg = module.configure_optimizers()
    assert isinstance(opt_cfg, dict)
    assert "optimizer" in opt_cfg and "lr_scheduler" in opt_cfg
    sched = opt_cfg["lr_scheduler"]
    assert sched["monitor"] == "val-totloss"
    assert sched["interval"] == "epoch"
    assert sched["frequency"] == 1
    from torch.optim.lr_scheduler import ReduceLROnPlateau

    assert isinstance(sched["scheduler"], ReduceLROnPlateau)


def test_save_hyperparameters_stores_string_model_key():
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    cfg = BhPilotConfig()
    cfg.model.num_layers = 1
    cfg.model.hidden_channels = 32
    cfg.model.num_radial = 8
    module = _build_ddpm_module(cfg)
    assert isinstance(module.hparams["model"], str)
    assert module.hparams["model"] == "leftnet"
    # newly saved checkpoints should be loadable with weights_only=True
    import io

    buf = io.BytesIO()
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    assert loaded["hyper_parameters"]["model"] == "leftnet"


def test_test_steps_accumulate_for_epoch_end_hooks():
    """on_validation_epoch_end / on_train_epoch_end consume accumulated step outputs."""
    from oa_reactdiff.trainer._metrics import average_over_batch_metrics

    metrics = average_over_batch_metrics(
        [{"val-totloss": 2.0, "val-rmsd": float("nan")}, {"val-totloss": 4.0, "val-rmsd": float("nan")}]
    )
    assert metrics["val-totloss"] == pytest.approx(3.0)
    assert np.isnan(metrics["val-rmsd"])
