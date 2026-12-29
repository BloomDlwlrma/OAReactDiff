"""Focused unit tests for the upstream bugfixes: ema.py, rmsd.py, en_diffusion.py."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from oa_reactdiff.analyze import rmsd as rmsd_mod
from oa_reactdiff.diffusion._normalizer import Normalizer
from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion
from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
from oa_reactdiff.dataset.elements import (
    BH_NODE_NFS,
    encode_element_features,
)


# --------------------------------------------------------------------------- EMA
def test_ema_update_math_keeps_99_9_percent_of_old_weight():
    """A decay of 0.999 must keep 99.9% of the old EMA weight (not 0.1%)."""
    from oa_reactdiff.trainer.ema import EMACallback

    callback = EMACallback(decay=0.999)
    assert callback.decay == pytest.approx(0.999)

    # Minimal module with one parameter; verify the ModelEmaV2 update formula.
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(0.0)
    if callback.ema is None:
        # replicate on_fit_start without Lightning trainer
        from timm.utils.model_ema import ModelEmaV2

        callback.ema = ModelEmaV2(model, decay=callback.decay, device=None)

    # First update: EMA initialized as a copy; second update with model=1.0.
    with torch.no_grad():
        model.weight.fill_(1.0)
    callback.ema.update(model)
    ema_value = float(callback.ema.module.weight.item())
    # ema = decay * ema_old + (1 - decay) * model; ema_old was 0.0 after init copy
    # (ModelEmaV2 initializes the copy from the module at construction time = 0.0).
    expected = (1.0 - callback.decay) * 1.0 + callback.decay * 0.0
    assert ema_value == pytest.approx(expected, abs=1e-6)
    assert ema_value < 0.01  # keeps ~99.9% of old weight, not 0.1%


def test_ema_decay_validation():
    from oa_reactdiff.trainer.ema import EMACallback

    with pytest.raises(ValueError):
        EMACallback(decay=1.5)


# --------------------------------------------------------------------------- rmsd
def test_rmsd_uses_math_factorial_not_np_math():
    """rmsd_core must use stdlib ``math.factorial`` (not removed ``np.math.factorial``)."""
    import inspect

    source = inspect.getsource(rmsd_mod)
    assert "np.math" not in source
    assert "math.factorial" in source
    # Exercise the permutation-count path directly under NumPy 1.26.4.
    from pymatgen.core import Molecule

    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mol1 = Molecule(species=["H", "C", "N", "O"], coords=coords)
    mol2 = Molecule(species=["H", "C", "N", "O"], coords=coords + 0.0)
    rmsd = rmsd_mod.rmsd_core(mol1, mol2, same_order=False)
    assert rmsd == pytest.approx(0.0, abs=1e-6)


def test_kabsch_rmsd_same_order_zero_on_rigid_transform():
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(20, 3)) * 2.0
    q = rng.normal(size=(3, 3))
    u, _, vt = np.linalg.svd(q)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    moved = coords @ rot.T + np.array([1.0, -2.0, 3.0])
    assert rmsd_mod.kabsch_rmsd_same_order(coords, moved) < 1e-8
    # Different order / permuted coordinates give a non-zero RMSD.
    permuted = coords[[1, 0] + list(range(2, 20))]
    assert rmsd_mod.kabsch_rmsd_same_order(coords, permuted) > 0.05


# ------------------------------------------------------------------ en_diffusion
class _DummyDynamics(nn.Module):
    """Stub dynamics exposing only attributes EnVariationalDiffusion reads."""

    def __init__(self, node_nfs):
        super().__init__()
        self.pos_dim = 3
        self.node_nfs = node_nfs
        self.fragment_names = ["R", "TS", "P"]


def _make_diffusion(node_nfs):
    dynamics = _DummyDynamics(node_nfs)
    gamma = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=50, precision=1e-5)
    schedule = DiffSchedule(gamma_module=gamma, norm_values=(1.0, 1.0, 1.0))
    normalizer = Normalizer(norm_values=(1.0, 1.0, 1.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    return EnVariationalDiffusion(
        dynamics=dynamics, schdule=schedule, normalizer=normalizer, pos_only=True
    )


def test_en_diffusion_dynamic_node_nfs_16():
    diff = _make_diffusion([16, 16, 16])
    assert diff.num_elements == [12, 12, 12]
    assert diff.node_nfs == [16, 16, 16]


def test_log_pxh_dynamic_slice_keeps_full_node_width():
    """The old `3 + 5 + 1` slice must become dynamic `self.node_nfs[ii]` (16)."""
    diff = _make_diffusion([16, 16, 16])
    n = 4
    z = np.array([1, 6, 7, 46, 15, 16, 17, 35, 53, 14, 8, 9])[:n]
    feats = encode_element_features(z, charge_mode="rescale_max_z").float()  # (n, 13)
    pos = torch.randn(n, 3)
    # normalized representation layout: [pos, one_hot, charge]
    repr_one = {
        "pos": pos,
        "one_hot": feats[:, :-1].long(),
        "charge": feats[:, -1:].float(),
        "mask": torch.zeros(n, dtype=torch.long),
        "size": torch.tensor([n]),
    }
    representations = [repr_one, dict(repr_one), dict(repr_one)]
    z_t = [torch.cat([pos, feats], dim=1) for _ in range(3)]  # (n, 16)
    gamma_t = torch.full((1, 1), 0.5)
    eps_xh = [torch.zeros_like(x) for x in z_t]
    net_eps = [torch.zeros_like(x) for x in z_t]
    out = diff.log_pxh_given_z0_without_constants(
        representations=representations,
        z_t=z_t,
        eps_xh=eps_xh,
        net_eps_xh=net_eps,
        gamma_t=gamma_t,
    )
    # 3 fragments x [loss_0_x, loss_0_cat, loss_0_charge]
    assert len(out) == 3
    assert all(len(group) == 3 for group in out)
    # The categorical distribution must span all 12 elements (not 5).
    # est_atoms has shape (n, 12): check via the internal computed one-hot width by
    # recomputing the slice on z_t[0].
    assert z_t[0][:, diff.pos_dim : diff.pos_dim + diff.num_elements[0]].shape[1] == 12


def test_sample_p_xh_given_z0_unnormalize_feature_index_and_width():
    """unnormalize must use feature indices (0/1/2) and emit 12-wide one-hot."""
    class _StubDynamics(nn.Module):
        def __init__(self, node_nfs):
            super().__init__()
            self.pos_dim = 3
            self.node_nfs = node_nfs
            self.fragment_names = ["R", "TS", "P"]

        def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
            return [torch.zeros_like(x) for x in xh], None

    diff = _make_diffusion(BH_NODE_NFS)
    diff.dynamics = _StubDynamics(BH_NODE_NFS)
    n = 3
    z0 = [torch.randn(n, 16) for _ in range(3)]
    masks = [torch.zeros(n, dtype=torch.long) for _ in range(3)]
    pos, cat, charge = diff.sample_p_xh_given_z0(
        z0_xh=z0,
        edge_index=torch.zeros((2, 0), dtype=torch.long),
        n_frag_switch=torch.zeros(3 * n, dtype=torch.long),
        masks=masks,
        batch_size=1,
        conditions=torch.zeros(1, 1),
    )
    assert len(cat) == 3
    for c in cat:
        assert c.shape == (n, 12), f"expected 12-wide one-hot, got {c.shape}"


def test_normalizer_normalize_xh_matches_manual():
    normalizer = Normalizer(norm_values=(2.0, 4.0, 5.0), norm_biases=(1.0, 0.5, 2.0), pos_dim=3)
    xh = torch.randn(4, 3 + 12 + 1)
    out = normalizer.normalize_xh([xh])[0]
    expected = torch.cat(
        [
            (xh[:, :3] - 1.0) / 2.0,
            (xh[:, 3:-1] - 0.5) / 4.0,
            (xh[:, -1:] - 2.0) / 5.0,
        ],
        dim=1,
    )
    assert torch.allclose(out, expected)
    # unnormalize with feature indices restores xh
    restored = torch.cat(
        [
            normalizer.unnormalize(out[:, :3], 0),
            normalizer.unnormalize(out[:, 3:-1], 1),
            normalizer.unnormalize(out[:, -1:], 2),
        ],
        dim=1,
    )
    assert torch.allclose(restored, xh, atol=1e-5, rtol=1e-5)


def test_inpaint_preserves_float_h0_and_normalizes_xh_fixed():
    """inpaint() must not cast h0 to .long() and must normalize xh_fixed before conditioning."""
    seen = {}

    class _RecorderDynamics(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos_dim = 3
            self.node_nfs = [16, 16, 16]
            self.fragment_names = ["R", "TS", "P"]

        def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
            seen["xh_feature_dtypes"] = [x.dtype for x in xh]
            seen["xh_features"] = [x[:, 3:].detach().clone() for x in xh]
            seen["edge_index"] = edge_index
            return [torch.zeros_like(x) for x in xh], None

    diff = _make_diffusion(BH_NODE_NFS)
    diff.dynamics = _RecorderDynamics()
    diff.T = 4
    n = 2
    fragments_nodes = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    # xh_fixed with normalized-style fractional charge values (Z/53) that .long() would truncate
    made = []
    for _ in range(3):
        pos = torch.randn(n, 3)
        pos = pos - pos.mean(dim=0, keepdim=True)
        one_hot = torch.zeros(n, 12)
        one_hot[:, 0] = 1.0
        charge = torch.tensor([[46 / 53.0], [53 / 53.0]])
        made.append(torch.cat([pos, one_hot, charge], dim=1))
    xh_fixed_copy = [m.clone() for m in made]
    diff.inpaint(
        n_samples=1,
        fragments_nodes=fragments_nodes,
        conditions=torch.zeros(1, 1),
        timesteps=4,
        resamplings=1,
        jump_length=1,
        xh_fixed=made,
        frag_fixed=[0, 2],
    )
    # float h0 preserved (not truncated to 0/1 as .long() would)
    dtypes = seen["xh_feature_dtypes"]
    assert all(d.is_floating_point for d in dtypes)
    # caller tensors are not mutated by re-centering
    for before, after in zip(xh_fixed_copy, made):
        assert torch.allclose(before, after)
    # xh_fixed was normalized feature-wise before noised_representation:
    # check that with non-unit norm_values, the recorded features are scaled accordingly.
    normalizer = Normalizer(norm_values=(1.0, 2.0, 4.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    diff2 = _make_diffusion(BH_NODE_NFS)
    diff2.normalizer = normalizer
    diff2.T = 4
    diff2.dynamics = _RecorderDynamics()
    xh_norm_test = [m.clone() for m in made]
    diff2.inpaint(
        n_samples=1,
        fragments_nodes=fragments_nodes,
        conditions=torch.zeros(1, 1),
        timesteps=4,
        resamplings=1,
        jump_length=1,
        xh_fixed=xh_norm_test,
        frag_fixed=[0, 2],
    )
    # one-hot should be divided by norm_values[1]=2.0
    assert torch.allclose(seen["xh_features"][0][:, :12], torch.tensor([[0.5, 0.0] + [0.0] * 10, [0.5, 0.0] + [0.0] * 10]))


def test_get_edge_index_sparse_mode_dispatch():
    diff = _make_diffusion(BH_NODE_NFS)
    # default graph_mode is dense
    assert diff.graph_mode == "dense"
    diff.graph_mode = "intra_radius_plus_one_to_one_inter"
    diff.intra_cutoff_angstrom = 10.0
    n = 3
    fragments_nodes = [torch.tensor([n]), torch.tensor([n]), torch.tensor([n])]
    combined_mask = torch.zeros(3 * n, dtype=torch.long)
    pos = torch.randn(3 * n, 3)
    edges = diff.get_edge_index(combined_mask, fragments_nodes, pos)
    # intra: complete graph within each of 3 fragments (3*3*2=18 directed, no self loops)
    # inter: 3 fragment pairs * 2 directions * 3 atoms = 18
    assert edges.shape == (2, 18 + 18)
