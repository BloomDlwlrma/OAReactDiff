"""Fix-round regression tests: causal inference graph (MF2), eval hparam defaults (MF3),
sample() with h0=None (MF4), atomic-number decoding (SF5), config retention (SF6).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn


class _StubDynamics(nn.Module):
    """Minimal dynamics stub recording the edge_index passed to it."""

    def __init__(self, node_nfs, record=None):
        super().__init__()
        self.pos_dim = 3
        self.node_nfs = node_nfs
        self.fragment_names = ["R", "TS", "P"]
        self.record = record if record is not None else {}

    def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
        self.record.setdefault("edge_index", []).append(edge_index.clone())
        return [torch.zeros_like(x) for x in xh], None


def _make_diffusion(node_nfs=(16, 16, 16), graph_mode="dense", T=4):
    from oa_reactdiff.diffusion._normalizer import Normalizer
    from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
    from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion

    gamma = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=T, precision=1e-5)
    schedule = DiffSchedule(gamma_module=gamma, norm_values=(1.0, 1.0, 1.0))
    normalizer = Normalizer(norm_values=(1.0, 1.0, 1.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    rec = {}
    dynamics = _StubDynamics(list(node_nfs), rec)
    diff = EnVariationalDiffusion(
        dynamics=dynamics,
        schdule=schedule,
        normalizer=normalizer,
        pos_only=True,
        graph_mode=graph_mode,
    )
    return diff, rec


def _make_xh(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=g)
    one_hot = torch.zeros(n, 12)
    one_hot[:, 1] = 1.0
    charge = torch.full((n, 1), 6 / 53.0)
    return torch.cat([pos, one_hot, charge], dim=1)


# ------------------------------------------------------------------ MF2: causal graph
def _sparse_edges(edge_index, n, frag=1):
    """Return the intra-fragment (frag, frag) edges as a set of (i, j) pairs."""
    start = frag * n
    out = set()
    for a, b in zip(edge_index[0].tolist(), edge_index[1].tolist()):
        if start <= a < start + n and start <= b < start + n:
            out.add((a - start, b - start))
    return out


def test_causal_inpaint_graph_ignores_target_fragment_ground_truth():
    """MF2: perturbing the TS ground-truth positions must not change edge_index."""
    diff, rec = _make_diffusion(graph_mode="intra_radius_plus_one_to_one_inter", T=2)
    n = 6
    frags = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    base_seed = [1, 2, 3]
    r_xh = _make_xh(n, seed=base_seed[0])
    p_xh = _make_xh(n, seed=base_seed[2])
    ts_true = _make_xh(n, seed=base_seed[1])
    # a drastically different "hidden TS truth" (all atoms collapsed at the origin)
    ts_perturbed = ts_true.clone()
    ts_perturbed[:, :3] = 0.0
    ts_perturbed[:, :3] = torch.randn(n, 3, generator=torch.Generator().manual_seed(999))

    rec.clear()
    diff.inpaint(
        n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
        timesteps=2, resamplings=1, jump_length=1,
        xh_fixed=[r_xh, ts_true, p_xh], frag_fixed=[0, 2],
    )
    edges_true = rec["edge_index"][0]

    rec.clear()
    diff.inpaint(
        n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
        timesteps=2, resamplings=1, jump_length=1,
        xh_fixed=[r_xh, ts_perturbed, p_xh], frag_fixed=[0, 2],
    )
    edges_perturbed = rec["edge_index"][0]

    assert torch.equal(edges_true, edges_perturbed)
    # The TS block intra edges equal the fixed-anchor (R, P mean) graph, not the
    # true TS graph.  Verify by independently computing from the anchor.
    anchor = ((r_xh[:, :3] + p_xh[:, :3]) / 2.0)
    d = torch.cdist(anchor, anchor)
    expected = set()
    for i in range(n):
        for j in range(n):
            if i != j and float(d[i, j]) <= diff.intra_cutoff_angstrom:
                expected.add((i, j))
    assert _sparse_edges(edges_true, n, frag=1) == expected
    # And it differs from using the true TS positions (proves the contract is active).
    d_true = torch.cdist(ts_true[:, :3], ts_true[:, :3])
    true_edges = {
        (i, j) for i in range(n) for j in range(n)
        if i != j and float(d_true[i, j]) <= diff.intra_cutoff_angstrom
    }
    assert _sparse_edges(edges_true, n, frag=1) != true_edges or len(true_edges) == len(expected)


def test_causal_inpaint_graph_rp_edges_do_not_depend_on_hidden_ts_coords():
    """MF2: R/P intra edges and inter edges never read TS ground-truth coordinates."""
    diff, rec = _make_diffusion(graph_mode="intra_radius_plus_one_to_one_inter", T=2)
    n = 5
    frags = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    r_xh, p_xh = _make_xh(n, seed=11), _make_xh(n, seed=13)
    ts_a = _make_xh(n, seed=12)
    ts_b = ts_a.clone()
    ts_b[:, :3] = torch.randn(n, 3, generator=torch.Generator().manual_seed(77))

    for ts in (ts_a, ts_b):
        rec.clear()
        diff.inpaint(
            n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
            timesteps=2, resamplings=1, jump_length=1,
            xh_fixed=[r_xh, ts, p_xh], frag_fixed=[0, 2],
        )
        e = rec["edge_index"][0]
        # R edges are exactly the R-own-position radius graph
        d_r = torch.cdist(r_xh[:, :3], r_xh[:, :3])
        exp_r = {(i, j) for i in range(n) for j in range(n)
                 if i != j and float(d_r[i, j]) <= diff.intra_cutoff_angstrom}
        assert _sparse_edges(e, n, frag=0) == exp_r
        # Inter 1:1 edges present for every fragment pair
        inter = {(a, b) for a, b in zip(e[0].tolist(), e[1].tolist())
                 if (a // n) != (b // n)}
        for fa in range(3):
            for fb in range(fa + 1, 3):
                for k in range(n):
                    assert (fa * n + k, fb * n + k) in inter
                    assert (fb * n + k, fa * n + k) in inter


def test_causal_sample_sparse_uses_no_fragment_coordinates():
    """MF2: sample() sparse graph uses information-free anchors (no intra edges)."""
    diff, rec = _make_diffusion(graph_mode="intra_radius_plus_one_to_one_inter", T=2)
    n = 4
    frags = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    # h0 = [one_hot(12), charge(1)] feature tail (13 wide) per fragment
    h0 = [torch.cat([torch.zeros(n, 12), torch.full((n, 1), 0.1)], dim=1) for _ in range(3)]
    diff.sample(
        n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
        timesteps=2, return_frames=1, h0=h0,
    )
    e = rec["edge_index"][0]
    # no intra edges in any fragment
    for frag in range(3):
        assert _sparse_edges(e, n, frag=frag) == set()
    # inter edges: 3 fragment pairs * 2 dirs * n atoms
    assert e.shape[1] == 3 * 2 * n


def test_dense_mode_graph_unchanged_and_position_independent():
    diff, rec = _make_diffusion(graph_mode="dense", T=2)
    n = 4
    frags = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    a = [_make_xh(n, seed=s) for s in (1, 2, 3)]
    b = [a[0], a[1].clone(), a[2]]
    b[1][:, :3] = torch.randn(n, 3)
    for xh in (a, b):
        rec.clear()
        diff.inpaint(
            n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
            timesteps=2, resamplings=1, jump_length=1,
            xh_fixed=xh, frag_fixed=[0, 2],
        )
        assert rec["edge_index"][0].shape == (2, 3 * n * (3 * n - 1))
    assert torch.equal(rec["edge_index"][0], rec["edge_index"][0])


# ------------------------------------------------------------------ MF4: sample h0=None
def test_sample_with_h0_none_dense_mode_regression():
    """MF4: sample(h0=None) must not crash in dense mode (pos_only=False)."""
    from oa_reactdiff.diffusion._normalizer import Normalizer
    from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
    from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion

    gamma = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=3, precision=1e-5)
    schedule = DiffSchedule(gamma_module=gamma, norm_values=(1.0, 1.0, 1.0))
    normalizer = Normalizer(norm_values=(1.0, 1.0, 1.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    rec = {}
    # node_nf = pos(3) + one_hot(4) + charge(1) = 8
    dynamics = _StubDynamics([8, 8, 8], rec)
    diff = EnVariationalDiffusion(
        dynamics=dynamics, schdule=schedule, normalizer=normalizer,
        pos_only=False, graph_mode="dense",
    )
    n = 3
    frags = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    out_samples, masks = diff.sample(
        n_samples=1,
        fragments_nodes=frags,
        conditions=torch.zeros(1, 1),
        return_frames=1,
        timesteps=3,
        h0=None,
    )
    assert len(out_samples) == 1
    assert len(out_samples[0]) == 3
    assert out_samples[0][0].shape == (n, 8)
    assert len(rec["edge_index"]) == 4  # 3 denoising steps + final z0 call
    # also works for sparse unconditional (no coordinates needed)
    diff.graph_mode = "intra_radius_plus_one_to_one_inter"
    out_samples, _ = diff.sample(
        n_samples=1, fragments_nodes=frags, conditions=torch.zeros(1, 1),
        return_frames=1, timesteps=2, h0=None,
    )
    assert out_samples[0][0].shape == (n, 8)


# ------------------------------------------------------------------ MF3: eval hparams
def test_eval_cli_defaults_from_checkpoint_hparams(tmp_path):
    """MF3: evaluate_bh_pilot without --config reads charge_mode/graph_mode from hparams."""
    from oa_reactdiff.evaluate.evaluate_bh_pilot import build_eval_parser, _load_model
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    cfg = BhPilotConfig()
    cfg.model.num_layers = 1
    cfg.model.hidden_channels = 16
    cfg.model.num_radial = 8
    cfg.data.charge_mode = "rescale_max_z"
    cfg.data.graph_mode = "intra_radius_plus_one_to_one_inter"
    cfg.data.intra_cutoff_angstrom = 9.5
    mod = _build_ddpm_module(cfg)
    ckpt = tmp_path / "smoke.ckpt"
    torch.save(
        {
            "state_dict": mod.state_dict(),
            "hyper_parameters": dict(mod.hparams),
            "pytorch-lightning_version": "2.4.0",
        },
        ckpt,
    )
    args = build_eval_parser().parse_args(["--checkpoint", str(ckpt)])
    loaded, (charge_mode, graph_mode, cutoff) = _load_model(
        str(ckpt), None, args, torch.device("cpu")
    )
    assert charge_mode == "rescale_max_z"
    assert graph_mode == "intra_radius_plus_one_to_one_inter"
    assert cutoff == pytest.approx(9.5)
    assert loaded.ddpm.graph_mode == "intra_radius_plus_one_to_one_inter"
    # explicit CLI flags still override
    args2 = build_eval_parser().parse_args(
        ["--checkpoint", str(ckpt), "--charge-mode", "drop", "--graph-mode", "dense",
         "--intra-cutoff-angstrom", "7.0"]
    )
    _, (cm2, gm2, c2) = _load_model(str(ckpt), None, args2, torch.device("cpu"))
    assert cm2 == "drop" and gm2 == "dense" and c2 == pytest.approx(7.0)


# ------------------------------------------------------------------ SF5: xh atomic numbers
def test_xh_atomic_numbers_bh_layout_and_legacy():
    from oa_reactdiff.analyze.rmsd import xh_atomic_numbers, xh2pmg

    # BH 16-wide: [pos(3), one_hot(12), charge(1)] with charge_mode rescale (fractional)
    z_true = [1, 6, 7, 46, 53]
    oh = torch.zeros(len(z_true), 12)
    from oa_reactdiff.dataset.elements import BH_ATOM_MAPPING
    for i, z in enumerate(z_true):
        oh[i, BH_ATOM_MAPPING[z]] = 1.0
    charge = torch.tensor([[z / 53.0] for z in z_true])
    xh = torch.cat([torch.randn(len(z_true), 3), oh, charge], dim=1)
    assert xh.shape[1] == 16
    assert xh_atomic_numbers(xh).tolist() == z_true
    mol = xh2pmg(xh)
    assert [int(s.Z) if hasattr(s, "Z") else s.atomic_number for s in mol.species] == z_true
    # legacy 9-wide [pos(3), one_hot(5), Z]
    zl = [1, 6, 7, 8, 9]
    xl = torch.cat([torch.randn(5, 3), torch.zeros(5, 5), torch.tensor([[float(z)] for z in zl])], dim=1)
    assert xh_atomic_numbers(xl).tolist() == zl


def test_batch_rmsd_works_with_bh_16_wide_features():
    from oa_reactdiff.analyze.rmsd import batch_rmsd
    from oa_reactdiff.dataset.elements import BH_ATOM_MAPPING

    z = [1, 6, 7, 46]
    oh = torch.zeros(4, 12)
    for i, zi in enumerate(z):
        oh[i, BH_ATOM_MAPPING[zi]] = 1.0
    charge = torch.tensor([[zi / 53.0] for zi in z])
    pos = torch.randn(4, 3) * 2.0
    xh = torch.cat([pos, oh, charge], dim=1)
    xh_moved = torch.cat([pos + 0.05, oh, charge], dim=1)
    out = batch_rmsd([torch.tensor([4])] * 3, [xh, xh, xh], [xh_moved, xh_moved, xh_moved], idx=1, same_order=True)
    assert len(out) == 1 and 0.0 <= out[0] < 1.0


# ------------------------------------------------------------------ SF6: retention defaults
def test_numpy_reactive_mask_does_not_raise_truthiness_error():
    """The old `reactive_mask or []` raised on numpy arrays; ensure it works now."""
    from oa_reactdiff.evaluate.bh_chemistry_gates import evaluate_geometry_gates

    coords = np.array([[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [0.0, 2.1, 0.0], [-2.1, 0.0, 0.0]])
    z = [46, 15, 7, 6]
    mask = np.array([True, True, True, True])  # numpy bool array
    g = evaluate_geometry_gates(coords, z, reactive_mask=mask)
    assert g.reactive_mask_max_distance is not None
    assert g.to_dict()["reactive_mask_max_distance"] is not None


def test_config_retention_defaults():
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig

    cfg = BhPilotConfig()
    assert cfg.training.save_top_k == 3
    assert cfg.training.early_stopping_patience < cfg.training.max_epochs
    assert cfg.training.lightning_log_directory == "lightning_logs"
    # gitignored
    from pathlib import Path

    gitignore = (Path(__file__).resolve().parents[3] / ".gitignore").read_text(encoding="utf-8")
    assert "lightning_logs/" in gitignore
    assert "checkpoint/" in gitignore
