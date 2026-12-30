"""Ticket #8 fix round 2 (post-NaN RCA) regression tests.

Fix 1: LEFTNet optional transfer-time scale normalizers (identity at None).
Fix 2: egnn_dynamics non-finite vel / h_final reset.
Fix 3: en_diffusion pos_only out-of-place cat (no CopySlices 0*NaN backward).
Fix 4: DDPMModule.configure_gradient_clipping non-finite grad_norm guard.
Fix 5: resumable chunked training config / CLI plumbing.
"""

from __future__ import annotations

import copy
from pathlib import Path

import pytest
import torch
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[3]


def _tiny_leftnet_kwargs(**extra):
    kwargs = dict(
        pos_require_grad=False,
        cutoff=5.0,
        num_layers=2,
        hidden_channels=16,
        num_radial=8,
        in_hidden_channels=8,
        reflect_equiv=True,
        legacy=True,
        update=True,
        pos_grad=False,
        single_layer_output=True,
        object_aware=True,
    )
    kwargs.update(extra)
    return kwargs


# ------------------------------------------------------------------ Fix 1: LEFTNet
def test_leftnet_scale_normalizers_identity_at_none_and_no_state_dict_change():
    from oa_reactdiff.model import LEFTNet

    torch.manual_seed(0)
    base = LEFTNet(**_tiny_leftnet_kwargs())
    torch.manual_seed(0)
    again = LEFTNet(**_tiny_leftnet_kwargs(deg_norm_ref=None, pos_prjt_max_radius=None))
    assert again.deg_norm_ref is None and again.pos_prjt_max_radius is None

    torch.manual_seed(0)
    overridden = LEFTNet(**_tiny_leftnet_kwargs(deg_norm_ref=12.0, pos_prjt_max_radius=3.0))
    assert overridden.deg_norm_ref == 12.0 and overridden.pos_prjt_max_radius == 3.0

    # Plain float attributes only: no new parameters, buffers or state_dict keys.
    assert list(base.state_dict().keys()) == list(overridden.state_dict().keys())
    assert [n for n, _ in base.named_parameters()] == [
        n for n, _ in overridden.named_parameters()
    ]
    assert list(base.state_dict().keys()) == list(again.state_dict().keys())

    n_atoms = 6
    pos = torch.randn(n_atoms, 3, generator=torch.Generator().manual_seed(1))
    h = torch.randn(n_atoms, 8, generator=torch.Generator().manual_seed(2))
    src = [i for i in range(n_atoms) for j in range(n_atoms) if i != j]
    dst = [j for i in range(n_atoms) for j in range(n_atoms) if i != j]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    base.eval()
    again.eval()
    with torch.no_grad():
        h_base, pos_base, _ = base(h, pos, edge_index)
        h_again, pos_again, _ = again(h, pos, edge_index)
    # Bit-for-bit identity when the fields are None.
    assert torch.equal(h_base, h_again) and torch.equal(pos_base, pos_again)
    # Edge masks / N fixed graph with small degree (< 12) is also identity.
    base.deg_norm_ref = 12.0
    base.pos_prjt_max_radius = 1000.0  # tanh ~ identity for tiny radii
    with torch.no_grad():
        h_on, pos_on, _ = base(h, pos, edge_index)
        deg = torch.bincount(edge_index[1], minlength=n_atoms).float()
        assert (deg <= 12.0).all()
def _make_two_chunk_harness(monkeypatch, tmp_path, max_time="00:00:00:05"):
    """Tiny BH-shaped DDPMModule + synthetic batches for real PL 2.4 fit()."""
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    cfg = BhPilotConfig.from_dict(
        dict(
            model=dict(
                num_layers=2, hidden_channels=32, num_radial=8,
                in_hidden_channels=8, cutoff_angstrom=10.0,
                deg_norm_ref=12.0, pos_prjt_max_radius=3.0,
            ),
            data=dict(
                charge_mode="rescale_max_z", graph_mode="dense",
                node_nfs=[16, 16, 16], condition_nf=1,
            ),
            training=dict(
                max_epochs=2, batch_size=1, accumulate_grad_batches=1,
                gradient_clip=True, use_ema=True, ema_decay=0.999,
            ),
        )
    )

    def make_batch(seed=0):
        g = torch.Generator().manual_seed(seed)
        reps = []
        for _ in range(3):
            n = 2
            pos = torch.randn(n, 3, generator=g)
            oh = torch.zeros(n, 12)
            oh[:, 1] = 1.0
            ch = torch.rand(n, 1, generator=g) * 0.1
            reps.append(dict(
                pos=pos, one_hot=oh, charge=ch,
                mask=torch.zeros(n, dtype=torch.long),
                size=torch.tensor([n]),
            ))
        return reps, torch.zeros(1, 1)

    class _FakeDS(torch.utils.data.Dataset):
        def __init__(self, n=4):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, i):
            return {"idx": i}

        @staticmethod
        def collate_fn(batch):
            return make_batch(seed=batch[0]["idx"])

    def build():
        import types

        m = _build_ddpm_module(cfg)
        train_ds, val_ds = _FakeDS(4), _FakeDS(2)
        m.setup = types.MethodType(lambda self, stage=None: None, m)
        m.train_dataset, m.val_dataset = train_ds, val_ds
        m.train_dataloader = types.MethodType(
            lambda self: torch.utils.data.DataLoader(
                train_ds, batch_size=1, collate_fn=_FakeDS.collate_fn
            ), m
        )
        m.val_dataloader = types.MethodType(
            lambda self: torch.utils.data.DataLoader(
                val_ds, batch_size=1, collate_fn=_FakeDS.collate_fn
            ), m
        )
        return m

    return cfg, build, max_time


def test_two_chunk_max_time_resume_gets_fresh_budget_and_restores_ema(monkeypatch, tmp_path):
    """MF1 + MF2: 2-chunk fit(ckpt_path=last.ckpt) with max_time and EMA.

    Regression for:
      * MF1 (PL Timer persists cumulative `time_elapsed` -> chunk 2 stops at 0
        steps with the same `max_time`).
      * MF2 (EMACallback.load_state_dict runs before on_fit_start when
        `self.ema is None` -> `state_dict_ema` dropped on every resume).
    """
    pytest.importorskip("pytorch_lightning")
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import ModelCheckpoint

    from oa_reactdiff.trainer.train_bh_pilot import _PerChunkTimer, _build_callbacks

    cfg, build, max_time = _make_two_chunk_harness(monkeypatch, tmp_path)
    cfg.training.output_directory = str(tmp_path)
    callbacks1 = _build_callbacks(cfg, max_time)
    assert any(isinstance(cb, _PerChunkTimer) for cb in callbacks1)
    # The stock Timer is not registered: Trainer(max_time=...) is NOT used, so
    # no stock Timer can restore a cumulative elapsed offset on resume.
    stock_timers = [cb for cb in callbacks1 if type(cb).__name__ == "Timer"]
    assert stock_timers == []

    def _trainer(callbacks, max_epochs):
        from pytorch_lightning.loggers import CSVLogger

        return Trainer(
            max_epochs=max_epochs,
            accelerator="cpu",
            devices=1,
            logger=CSVLogger(save_dir=str(tmp_path / "logs"), name="chunk"),
            enable_progress_bar=False,
            callbacks=callbacks,
            limit_train_batches=1.0,
            limit_val_batches=1.0,
            num_sanity_val_steps=0,
            log_every_n_steps=1,
            accumulate_grad_batches=1,
            enable_model_summary=False,
        )

    # ---- Chunk 1: fresh run, 2 epochs (8 optimizer steps).
    cb1 = _build_callbacks(cfg, max_time)
    tr1 = _trainer(cb1, max_epochs=2)
    mod1 = build()
    tr1.fit(mod1)
    assert tr1.global_step == 8, tr1.global_step
    last_ckpt = tmp_path / "last.ckpt"
    assert last_ckpt.exists()
    ckpt = torch.load(last_ckpt, map_location="cpu", weights_only=False)
    assert "EMACallback" in ckpt["callbacks"]
    ema_sd = ckpt["callbacks"]["EMACallback"]["state_dict_ema"]
    assert len(ema_sd) > 0

    # ---- Chunk 2: resume from last.ckpt with the SAME max_time.
    from oa_reactdiff.trainer.ema import EMACallback

    cb2 = _build_callbacks(cfg, max_time)
    timer2 = [cb for cb in cb2 if isinstance(cb, _PerChunkTimer)][0]
    ema_cb2 = [cb for cb in cb2 if isinstance(cb, EMACallback)][0]
    snapshots = {}

    from pytorch_lightning.callbacks import Callback

    class _SnapshotEma(Callback):
        def on_train_start(self, trainer, pl_module):
            # Fires AFTER on_fit_start (ModelEmaV2 + restored state) and BEFORE
            # any training update: this is the "restored" shadow.
            snapshots["ema"] = {
                k: v.detach().clone() for k, v in ema_cb2.ema.module.state_dict().items()
            }

    cb2.append(_SnapshotEma())
    tr2 = _trainer(cb2, max_epochs=4)
    mod2 = build()
    tr2.fit(mod2, ckpt_path=str(last_ckpt))
    # MF1: chunk 2 must actually run 2 more epochs (8 steps), not stop at 0.
    assert tr2.global_step == 16, tr2.global_step
    assert tr2.current_epoch == 4
    # MF2: the restored EMA shadow observed at chunk-2 `on_train_start` equals
    # the checkpoint's `callbacks.EMACallback.state_dict_ema` bit-for-bit.
    restored = snapshots["ema"]
    assert set(restored) == set(ema_sd)
    for k, v in ema_sd.items():
        assert torch.equal(restored[k], v), k
    # The resumed per-chunk timer ran under a fresh budget: its elapsed time is
    # the chunk-2 wall time only, not the cumulative checkpoint elapsed.
    ckpt_timers = ckpt["callbacks"].get(_PerChunkTimer.__qualname__, {})
    saved_elapsed = ckpt_timers.get("time_elapsed", {}).get("train")
    # The checkpoint was saved after a couple of seconds of chunk-1 training;
    # chunk 2 ran only a fraction of a second, so it must be well below the
    # duration cap (the bug stopped at 0 steps because offset >= duration).
    assert timer2._offset == 0
    assert timer2.time_elapsed() < timer2._duration
    assert saved_elapsed is None or saved_elapsed >= 0

    # MF2: the resumed EMA callback's shadow must equal the checkpoint's
    # `state_dict_ema` immediately after on_fit_start (before any step update).
    # Check the full path directly: fresh callback + load_state_dict (ema None)
    # then on_fit_start (constructs ModelEmaV2 and applies the staged EMA).
    cb_restore = EMACallback(decay=0.999)
    cb_restore.load_state_dict({"state_dict_ema": ema_sd})
    assert cb_restore.ema is None
    assert cb_restore._pending_ema_state_dict is not None
    mod3 = build()
    cb_restore.on_fit_start(None, mod3)
    assert cb_restore.ema is not None
    assert cb_restore._pending_ema_state_dict is None
    for k, v in cb_restore.ema.module.state_dict().items():
        assert torch.equal(v, ema_sd[k]), k
    # The restored shadow differs from the fresh model weights (proves the
    # checkpoint EMA was applied, not silently re-initialised from the module).
    live_sd = mod3.state_dict()
    assert any(
        not torch.equal(ema_sd[k], live_sd[n]) for k, n in zip(
            ema_sd.keys(),
            [n for n in live_sd if not n.startswith("sampling_schedule.")],
        )
    )

    # And through PL's own callback restore: after chunk-2 fit the EMA shadow
    # in cb2 is finite and has moved on from the chunk-1 value (loaded, not
    # reset from the resumed live weights).
    ema_cb = [cb for cb in cb2 if isinstance(cb, EMACallback)][0]
    assert ema_cb.ema is not None
    assert all(torch.isfinite(p).all() for p in ema_cb.ema.module.parameters())
    assert ema_cb.state_dict()["state_dict_ema"]
    first_w = next(iter(ema_sd.values()))
    shadow_w = next(iter(ema_cb.ema.module.state_dict().values()))
    assert not torch.equal(first_w, shadow_w)


def test_emacallback_state_dict_empty_before_fit_start():
    from oa_reactdiff.trainer.ema import EMACallback

    cb = EMACallback(decay=0.999)
    assert cb.ema is None
    assert cb.state_dict() == {}
    # load_state_dict with no state_dict_ema is a no-op (no KeyError).
    cb.load_state_dict({})


def test_arm_b_resume_skips_pretrained_surgery(monkeypatch, tmp_path):
    """Resuming from a checkpoint must not re-run pretrained surgery."""
    from oa_reactdiff.trainer import train_bh_pilot as tbp

    calls = []

    def fake_surgery(ddpm, cfg):
        calls.append(cfg.training.arm)
        return {"matched": 1}

    monkeypatch.setattr(tbp, "apply_pretrained_surgery", fake_surgery)
    monkeypatch.setattr(tbp, "set_backbone_frozen", lambda *a, **k: None)

    class _Stop(Exception):
        pass

    class _FakeTrainer:
        def __init__(self, *a, **k):
            pass

        def fit(self, *a, **k):
            raise _Stop

    monkeypatch.setattr("pytorch_lightning.Trainer", _FakeTrainer)
    monkeypatch.setattr("pytorch_lightning.seed_everything", lambda *a, **k: None)
    monkeypatch.setattr("pytorch_lightning.loggers.CSVLogger", lambda *a, **k: None)

    cfg_path = REPO_ROOT / "configs/bh_pilot/arm_b_pretrained_transfer.yaml"
    # Fresh (no resume): surgery runs.
    import yaml

    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw["data"]["data_directory"] = str(tmp_path)
    raw["training"]["output_directory"] = str(tmp_path / "out")
    raw["training"]["lightning_log_directory"] = str(tmp_path / "logs")
    raw_path = tmp_path / "arm_b.yaml"
    raw_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(_Stop):
        tbp.main(["--config", str(raw_path), "--device", "cpu"])
    assert len(calls) == 1
    # With --resume-from-checkpoint: surgery is skipped.
    with pytest.raises(_Stop):
        tbp.main([
            "--config", str(raw_path), "--device", "cpu",
            "--resume-from-checkpoint", str(tmp_path / "last.ckpt"),
        ])
    assert len(calls) == 1


def test_per_chunk_timer_ignores_persisted_elapsed():
    """MF1: _PerChunkTimer keeps a fresh budget even when given elapsed time."""
    pytest.importorskip("pytorch_lightning")
    from pytorch_lightning.callbacks import Timer

    from oa_reactdiff.trainer.train_bh_pilot import _PerChunkTimer

    t = _PerChunkTimer(duration="00:12:00:00", interval="step")
    # Stock Timer would restore cumulative elapsed time (e.g. 12h from chunk 1)...
    stock = Timer(duration="00:12:00:00", interval="step")
    stock.load_state_dict({"time_elapsed": {"train": 12 * 3600.0}})
    assert stock._offset == 12 * 3600.0
    # ...which would make the resumed chunk stop immediately:
    # stock.time_remaining() <= 0.
    assert stock.time_remaining() <= 0
    # _PerChunkTimer ignores it: fresh 12h budget.
    t.load_state_dict({"time_elapsed": {"train": 12 * 3600.0}})
    assert t._offset == 0
    assert t.time_remaining() == 12 * 3600.0



def test_leftnet_scale_normalizers_validate_positive_when_set():
    from oa_reactdiff.model import LEFTNet

    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="deg_norm_ref must be finite and > 0"):
            LEFTNet(**_tiny_leftnet_kwargs(deg_norm_ref=bad))
        with pytest.raises(ValueError, match="pos_prjt_max_radius must be finite and > 0"):
            LEFTNet(**_tiny_leftnet_kwargs(pos_prjt_max_radius=bad))
    # None stays the identity (no validation error).
    m = LEFTNet(**_tiny_leftnet_kwargs(deg_norm_ref=None, pos_prjt_max_radius=None))
    assert m.deg_norm_ref is None and m.pos_prjt_max_radius is None


def test_leftnet_scale_normalizers_activate_above_reference():
    from oa_reactdiff.model import LEFTNet

    torch.manual_seed(0)
    base = LEFTNet(**_tiny_leftnet_kwargs())
    overridden = LEFTNet(**_tiny_leftnet_kwargs(deg_norm_ref=2.0, pos_prjt_max_radius=0.1))
    overridden.load_state_dict(base.state_dict())
    base.eval()
    overridden.eval()

    n_atoms = 5
    pos = torch.randn(n_atoms, 3, generator=torch.Generator().manual_seed(3)) * 2.0
    h = torch.randn(n_atoms, 8, generator=torch.Generator().manual_seed(4))
    src = [i for i in range(n_atoms) for j in range(n_atoms)]
    dst = [j for i in range(n_atoms) for j in range(n_atoms)]
    edge_index = torch.tensor([src, dst], dtype=torch.long)  # degree 5 > 2

    with torch.no_grad():
        h_base, pos_base, _ = base(h, pos, edge_index)
        h_norm, pos_norm, _ = overridden(h, pos, edge_index)
    assert torch.isfinite(h_norm).all() and torch.isfinite(pos_norm).all()
    assert not torch.allclose(h_norm, h_base)
    assert not torch.allclose(pos_norm, pos_base)


# ------------------------------------------------------------------ Fix 2: egnn reset
class _ConstantModel(nn.Module):
    """Stub LEFTNet-like model returning caller-specified h/pos outputs."""

    def __init__(self, h_out, pos_out):
        super().__init__()
        self.h_out = h_out
        self.pos_out = pos_out

    def forward(self, h, pos, edge_index, edge_attr, **kwargs):
        return self.h_out, self.pos_out, None


def _tiny_dynamics(h_out=None, pos_out=None, node_nfs=(8, 8, 8)):
    from oa_reactdiff.dynamics import EGNNDynamics
    from oa_reactdiff.model import LEFTNet

    model_config = _tiny_leftnet_kwargs(in_node_nf=8)
    dyn = EGNNDynamics(
        model_config=model_config,
        node_nfs=list(node_nfs),
        edge_nf=0,
        condition_nf=1,
        fragment_names=["R", "TS", "P"],
        pos_dim=3,
        update_pocket_coords=True,
        condition_time=True,
        edge_cutoff=None,
        model=LEFTNet,
    )
    if h_out is not None or pos_out is not None:
        dyn.model = _ConstantModel(h_out, pos_out)
    return dyn


def _egnn_inputs():
    n = 3
    xh = [torch.randn(n, 8, generator=torch.Generator().manual_seed(i)) for i in range(3)]
    n_frag_switch = torch.tensor([0] * n + [1] * n + [2] * n)
    combined_mask = torch.zeros(3 * n, dtype=torch.long)
    edge_index = torch.tensor(
        [
            [],
            [],
        ],
        dtype=torch.long,
    ).reshape(2, 0)
    t = torch.tensor([0.5])
    conditions = torch.zeros(1, 1)
    return xh, edge_index, t, conditions, n_frag_switch, combined_mask


@pytest.mark.parametrize("bad_h", [True, False])
def test_egnn_dynamics_nonfinite_reset_paths(bad_h):
    """Non-finite vel -> randn; non-finite h_final -> zeros (was NaN-poisoned)."""
    xh, edge_index, t, conditions, n_frag_switch, combined_mask = _egnn_inputs()
    total = 3 * 3
    pos = torch.randn(total, 3, generator=torch.Generator().manual_seed(0))
    h_full = torch.randn(total, 8, generator=torch.Generator().manual_seed(2))

    if bad_h:
        h_bad = h_full.clone()
        h_bad[4, 0] = float("nan")
        pos_out = pos + 0.1  # finite vel
        dyn_bad = _tiny_dynamics(h_bad, pos_out)
        dyn_good = _tiny_dynamics(h_full, pos_out)
    else:
        pos_bad = pos.clone()
        pos_bad[4, 0] = float("inf")
        dyn_bad = _tiny_dynamics(h_full, pos_bad)
        dyn_good = _tiny_dynamics(h_full, pos + 0.1)

    out_bad, _ = dyn_bad(
        xh, edge_index, t, conditions, n_frag_switch, combined_mask
    )
    out_good, edge_good = dyn_good(
        xh, edge_index, t, conditions, n_frag_switch, combined_mask
    )
    assert edge_good is None
    for o in out_bad:
        assert torch.isfinite(o).all()
    if bad_h:
        # h_final was reset to zeros BEFORE the decoders: every node inside a
        # fragment gets the same (finite) decoder tail from all-zero features.
        # (Each fragment has its own decoder MLP, so fragments may differ.)
        for o in out_bad:
            tails = o[:, 3:]
            assert torch.allclose(tails, tails[0:1].expand_as(tails))
        # pos path identical to the clean run (finite vel untouched).
        for a, b in zip(out_bad, out_good):
            assert torch.equal(a[:, :3], b[:, :3])
    else:
        # Non-finite vel: replaced by a finite randn-like vector, while h_final was
        # finite so its decoder tail is UNTOUCHED by the reset (same weights, same
        # inputs => identical tails as the clean run).
        for a, b in zip(out_bad, out_good):
            assert torch.isfinite(a[:, :3]).all()
            assert not torch.equal(a[:, :3], b[:, :3])  # vel was replaced
    # In the finite-vel case the clean and bad runs share model weights: compare
    # against the exact same model for h tails (out_good used a separate model with
    # random init, so re-run a single model and inject the poison in between).
    torch.manual_seed(123)
    dyn = _tiny_dynamics(h_full.clone(), pos + 0.1)
    # (1) finite reference
    ref, _ = dyn(xh, edge_index, t, conditions, n_frag_switch, combined_mask)
    # (2) non-finite pos path
    dyn.model.pos_out = pos.clone()
    dyn.model.pos_out[4, 0] = float("inf")
    bad_pos, _ = dyn(xh, edge_index, t, conditions, n_frag_switch, combined_mask)
    # (3) non-finite h path
    dyn.model.pos_out = pos + 0.1
    dyn.model.h_out = h_full.clone()
    dyn.model.h_out[4, 0] = float("nan")
    bad_h_out, _ = dyn(xh, edge_index, t, conditions, n_frag_switch, combined_mask)
    for r, bp, bh in zip(ref, bad_pos, bad_h_out):
        assert torch.equal(bp[:, 3:], r[:, 3:])       # h untouched by vel reset
        assert torch.equal(bh[:, :3], r[:, :3])       # pos untouched by h reset
        assert torch.isfinite(bp[:, :3]).all() and torch.isfinite(bh[:, 3:]).all()
        assert not torch.equal(bp[:, :3], r[:, :3])   # vel replaced
    # non-finite h -> zeros fed to decoder: tail is finite and identical across nodes
    for o in bad_h_out:
        assert torch.allclose(o[:, 3:], o[0:1, 3:].expand_as(o[:, 3:]))


# ------------------------------------------------------------------ Fix 3: pos_only cat
class _PoisonDecoder(nn.Module):
    """Lightning-style stub dynamics returning a poisoned (NaN) h channel.

    The decoder output `xh_final` has finite pos columns (`finite_pos + 0*x`) and
    NaN h columns that still carry the autograd graph to the encoder weight.
    """

    def __init__(self, node_nfs, finite_pos=0.25, poison="nan"):
        super().__init__()
        self.pos_dim = 3
        self.node_nfs = list(node_nfs)
        self.fragment_names = ["R", "TS", "P"]
        self.finite_pos = finite_pos
        self.poison = poison
        self.enc = nn.Linear(4, 4)  # input h tail (node_nf - pos_dim = 4)

    def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
        outs = []
        for x in xh:
            h_tail = x[:, 3:]
            g = self.enc(h_tail)
            # finite pos part: depends on the encoder so grad must remain finite
            pos_part = self.finite_pos * g[:, :3]
            bad = torch.full_like(g[:, :1], float("nan"))
            if self.poison == "nan":
                h_part = torch.cat([bad, g[:, :3]], dim=-1)
            else:
                h_part = torch.cat([g[:, 3:4], g[:, :3]], dim=-1)
            outs.append(torch.cat([pos_part, h_part], dim=-1))
        return outs, None


def _make_diffusion_with_dynamics(dynamics, node_nfs=(7, 7, 7), pos_only=True, T=4):
    from oa_reactdiff.diffusion._normalizer import Normalizer
    from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
    from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion

    gamma = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=T, precision=1e-5)
    schedule = DiffSchedule(gamma_module=gamma, norm_values=(1.0, 1.0, 1.0))
    normalizer = Normalizer(norm_values=(1.0, 1.0, 1.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    return EnVariationalDiffusion(
        dynamics=dynamics,
        schdule=schedule,
        normalizer=normalizer,
        pos_only=pos_only,
        graph_mode="dense",
    )


def _repr_batch(node_nfs=(7, 7, 7)):
    """Build a representations/conditions batch matching BaseDataset.collate_fn."""
    n = 3
    reps = []
    for ii, nf in enumerate(node_nfs):
        size = torch.tensor([n], dtype=torch.long)
        mask = torch.zeros(n, dtype=torch.long)  # sample index per node (torch_scatter)
        mask[:] = 0
        x = torch.randn(n, 3, generator=torch.Generator().manual_seed(10 + ii))
        one_hot = torch.eye(nf - 4)[:n]
        charge = torch.randn(n, 1, generator=torch.Generator().manual_seed(20 + ii)) * 0.1 + 0.1
        reps.append(
            dict(
                pos=x,
                one_hot=one_hot,
                charge=charge,
                mask=mask,
                size=size,
            )
        )
    conditions = torch.zeros(1, 1)
    return reps, conditions


def test_pos_only_out_of_place_cat_matches_forward_and_is_finite_under_poisoned_decoder():
    from oa_reactdiff.trainer.pl_trainer import DDPMModule  # noqa: F401  (import check)

    # Poisoned h columns; pos columns finite.  With pos_only=True the loss must be
    # finite AND the backward must not produce NaN in the encoder weight grad.
    for poison in ("nan", "finite"):
        torch.manual_seed(0)
        dyn = _PoisonDecoder((7, 7, 7), poison=poison)
        diff = _make_diffusion_with_dynamics(dyn, pos_only=True)
        diff.train()
        reps, conditions = _repr_batch()
        terms = diff.forward(reps, conditions)
        err = sum(terms["error_t"])
        assert torch.isfinite(err).all()
        err.backward()
        assert dyn.enc.weight.grad is not None
        assert torch.isfinite(dyn.enc.weight.grad).all(), (poison, dyn.enc.weight.grad)
        if poison == "nan":
            # NaN h columns are discarded by the out-of-place cat, so the backward
            # equals the finite pos-only path.  With the old in-place CopySlices
            # overwrite this grad was NaN (0.0 * NaN).
            grads_nan_case = dyn.enc.weight.grad.detach().clone()
        else:
            assert torch.allclose(grads_nan_case, dyn.enc.weight.grad, atol=1e-6)

    # Forward values: out-of-place cat equals the old semantics (pos kept, h zeroed).
    torch.manual_seed(0)
    dyn = _PoisonDecoder((7, 7, 7), poison="finite")
    diff = _make_diffusion_with_dynamics(dyn, pos_only=True)
    diff.eval()
    reps, conditions = _repr_batch()
    with torch.no_grad():
        terms = diff.forward(reps, conditions)
        net_eps = terms["net_eps_xh"]
        for x in net_eps:
            assert torch.equal(x[:, 3:], torch.zeros_like(x[:, 3:]))
            assert torch.isfinite(x[:, :3]).all()


# ------------------------------------------------------------------ Fix 4: grad guard
class _TinyGradModule(nn.Module):
    """Minimal LightningModule-compatible object for configure_gradient_clipping."""

    def __init__(self):
        super().__init__()
        from oa_reactdiff.trainer.pl_trainer import DDPMModule

        self._skip_optimizer_step = False
        self.clip_grad = True
        from oa_reactdiff.utils import training_tools as utils

        self.gradnorm_queue = utils.Queue()
        self.gradnorm_queue.add(3000)
        self.clip_calls = []
        # Bind the real methods so we exercise the production code.
        self.configure = DDPMModule.configure_gradient_clipping.__get__(self, type(self))

    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        self.clip_calls.append((gradient_clip_val, gradient_clip_algorithm))


def _opt_with_grads(grad_value):
    p = nn.Parameter(torch.tensor([1.0, 2.0]))
    opt = torch.optim.AdamW([p], lr=1e-2)
    p.grad = torch.full_like(p, grad_value)
    return p, opt


def test_configure_gradient_clipping_nonfinite_zeros_grads_and_skips_step(capsys):
    mod = _TinyGradModule()
    p, opt = _opt_with_grads(float("nan"))
    p_before = p.detach().clone()
    mod.configure(opt, gradient_clip_val=None, gradient_clip_algorithm=None)
    assert mod._skip_optimizer_step is True
    assert all(pp.grad is None for g in opt.param_groups for pp in g["params"])
    assert mod.clip_calls == []  # never rounded off to a finite norm and clipped
    out = capsys.readouterr().out
    assert "non-finite grad_norm" in out
    # Zeroed gradients make the pending optimizer.step() a no-op: weights unchanged.
    opt.step()
    assert torch.equal(p.detach(), p_before)

    # Inf grad behaves the same.
    mod = _TinyGradModule()
    p, opt = _opt_with_grads(float("inf"))
    mod.configure(opt, gradient_clip_val=None, gradient_clip_algorithm=None)
    assert mod._skip_optimizer_step is True
    assert all(pp.grad is None for g in opt.param_groups for pp in g["params"])


def test_configure_gradient_clipping_finite_path_unchanged():
    mod = _TinyGradModule()
    p, opt = _opt_with_grads(3.0)
    p_before = p.detach().clone()
    mod.configure(opt, gradient_clip_val=None, gradient_clip_algorithm=None)
    assert mod._skip_optimizer_step is False
    assert len(mod.clip_calls) == 1
    assert p.grad is not None and torch.isfinite(p.grad).all()
    assert len(mod.gradnorm_queue) == 2  # 3000 sentinel + this step
    opt.step()
    assert not torch.equal(p.detach(), p_before)


def test_backward_clears_guard_flag_and_ema_skips_only_guarded_step():
    from oa_reactdiff.trainer.ema import EMACallback
    from oa_reactdiff.trainer.pl_trainer import DDPMModule

    class _Stub(DDPMModule):
        def __init__(self):
            nn.Module.__init__(self)
            self._skip_optimizer_step = False
            self._fabric = None  # LightningModule._fabric sentinel set by PL Trainer

    stub = _Stub()
    # configure_gradient_clipping sets the flag on a guarded step...

    class _FakeOpt:
        def __init__(self, params):
            self.param_groups = [{"params": params}]

        def zero_grad(self, set_to_none=True):
            for p in self.param_groups[0]["params"]:
                p.grad = None

    p1 = nn.Parameter(torch.tensor([1.0]))
    stub.clip_grad = True
    from oa_reactdiff.utils import training_tools as utils

    stub.gradnorm_queue = utils.Queue()
    stub.gradnorm_queue.add(3000)
    stub._skip_optimizer_step = True  # simulated guard from configure_gradient_clipping

    # EMA callback must skip that guarded step's update.
    class _Ema:
        def __init__(self):
            self.calls = 0

        def update(self, module):
            self.calls += 1

    cb = EMACallback(decay=0.999)
    cb.ema = _Ema()
    cb.on_train_batch_end(None, stub, None, None, 0)
    assert cb.ema.calls == 0

    # The next backward() clears the flag; that step's EMA update runs normally.
    loss = torch.tensor(2.0, requires_grad=True)
    DDPMModule.backward(stub, loss)
    assert stub._skip_optimizer_step is False
    assert loss.grad is not None
    cb.on_train_batch_end(None, stub, None, None, 0)
    assert cb.ema.calls == 1


# ------------------------------------------------------------------ Fix 5: resume/chunk
def test_arm_b_and_arm_c_configs_plumb_modifiers():
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

    b = BhPilotConfig.from_file(REPO_ROOT / "configs/bh_pilot/arm_b_pretrained_transfer.yaml")
    c = BhPilotConfig.from_file(REPO_ROOT / "configs/bh_pilot/arm_c_compact_sparse_scratch.yaml")
    assert b.model.deg_norm_ref == 12.0
    assert b.model.pos_prjt_max_radius == 3.0
    assert c.model.deg_norm_ref is None and c.model.pos_prjt_max_radius is None
    # Defaults (single source: ModelConfig) stay None.
    assert BhPilotConfig().model.deg_norm_ref is None
    assert BhPilotConfig().model.pos_prjt_max_radius is None
    # Chunked-resume defaults: unit/audited behavior unchanged.
    assert BhPilotConfig().training.resume_from_checkpoint is None
    assert BhPilotConfig().training.max_time is None

    mb = _build_ddpm_module(b).ddpm.dynamics.model
    mc = _build_ddpm_module(c).ddpm.dynamics.model
    assert mb.deg_norm_ref == 12.0 and mb.pos_prjt_max_radius == 3.0
    assert mc.deg_norm_ref is None and mc.pos_prjt_max_radius is None
    # No new state_dict keys in either arm.
    c = BhPilotConfig.from_file(REPO_ROOT / "configs/bh_pilot/arm_c_compact_sparse_scratch.yaml")

    def _ref_model(model_cfg):
        r = BhPilotConfig()
        r.model.num_layers = model_cfg.num_layers
        r.model.hidden_channels = model_cfg.hidden_channels
        r.model.num_radial = model_cfg.num_radial
        return _build_ddpm_module(r).ddpm.dynamics.model

    assert list(mb.state_dict().keys()) == list(_ref_model(b.model).state_dict().keys())
    assert list(mc.state_dict().keys()) == list(_ref_model(c.model).state_dict().keys())


def test_surgery_counts_unchanged_with_scale_normalizers():
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.checkpoint_surgery import (
        build_target_state_dict,
        summary_counts,
    )
    from oa_reactdiff.trainer.train_bh_pilot import _model_config_dict, _build_ddpm_module
    from oa_reactdiff.dataset.elements import BH_NODE_NFS

    cfg = BhPilotConfig()
    cfg.model.num_layers = 2
    cfg.model.hidden_channels = 16
    cfg.model.num_radial = 8
    cfg.model.deg_norm_ref = 12.0
    cfg.model.pos_prjt_max_radius = 3.0
    mod = _build_ddpm_module(cfg)
    # Pretend the untrained module IS the "pretrained" checkpoint (same key inventory).
    sd = dict(mod.state_dict())
    _, report = build_target_state_dict(
        pretrained_state_dict=sd,
        in_hidden_channels=cfg.model.in_hidden_channels,
        num_layers=cfg.model.num_layers,
        hidden_channels=cfg.model.hidden_channels,
        num_radial=cfg.model.num_radial,
        condition_nf=cfg.data.condition_nf,
        condition_time=True,
        pos_dim=3,
        node_nfs=list(BH_NODE_NFS),
        leftnet_kwargs=_model_config_dict(cfg),
        charge_mode=cfg.data.charge_mode,
        strict=True,
    )
    counts = summary_counts(report)
    assert counts["resized"] == 24
    assert counts["missing"] == 0 and counts["unexpected"] == 0
    assert counts["matched"] == len(sd) - 24


def test_resume_and_max_time_cli_and_config_plumbing(tmp_path):
    from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig
    from oa_reactdiff.trainer.train_bh_pilot import (
        _resolve_resume_and_max_time,
        parse_args,
    )

    cfg_path = REPO_ROOT / "configs/bh_pilot/arm_b_pretrained_transfer.yaml"
    # Defaults: unset -> None (Trainer receives None -> audited behavior).
    args = parse_args(["--config", str(cfg_path)])
    assert args.resume_from_checkpoint is None and args.max_time is None
    cfg = BhPilotConfig.from_file(cfg_path)
    assert _resolve_resume_and_max_time(cfg, args) == (None, None)

    # CLI overrides.
    args = parse_args(
        [
            "--config", str(cfg_path),
            "--resume-from-checkpoint", "/tmp/run/last.ckpt",
            "--max-time", "00:12:00:00",
            "--max-epochs", "200",
        ]
    )
    cfg = BhPilotConfig.from_file(cfg_path)
    cfg.training.max_epochs = args.max_epochs
    assert _resolve_resume_and_max_time(cfg, args) == ("/tmp/run/last.ckpt", "00:12:00:00")
    assert cfg.training.max_epochs == 200

    # Config fields (single source) when CLI unset; CLI wins when both set.
    cfg = BhPilotConfig.from_file(cfg_path)
    cfg.training.resume_from_checkpoint = "model_path/last.ckpt"
    cfg.training.max_time = "00:12:00:00"
    args = parse_args(["--config", str(cfg_path)])
    assert _resolve_resume_and_max_time(cfg, args) == (
        "model_path/last.ckpt",
        "00:12:00:00",
    )
    args = parse_args(["--config", str(cfg_path), "--max-time", "00:01:00:00"])
    assert _resolve_resume_and_max_time(cfg, args) == (
        "model_path/last.ckpt",
        "00:01:00:00",
    )
    # Invalid (HH:MM:SS) form is rejected with a clear message up front.
    args = parse_args(["--config", str(cfg_path), "--max-time", "12:00:00"])
    with pytest.raises(ValueError, match="DD:HH:MM:SS"):
        _resolve_resume_and_max_time(cfg, args)

    # YAML round-trip preserves the new keys.
    yaml_path = tmp_path / "arm_b.yaml"
    yaml_path.write_text(cfg.to_yaml_text(), encoding="utf-8")
    loaded = BhPilotConfig.from_file(yaml_path)
    assert loaded.training.resume_from_checkpoint == "model_path/last.ckpt"
    assert loaded.training.max_time == "00:12:00:00"
    assert loaded.model.deg_norm_ref == 12.0
    assert loaded.model.pos_prjt_max_radius == 3.0


def test_lightning_trainer_accepts_max_time_and_ckpt_path():
    """PL 2.4 Trainer accepts `max_time` (DD:HH:MM:SS) and `fit(ckpt_path=...)` resumes."""
    pytest.importorskip("pytorch_lightning")
    from pytorch_lightning import Trainer

    # Trainer pushes a Timer onto its callbacks when max_time is set.
    from pytorch_lightning.callbacks import Timer

    t = Trainer(max_time="00:12:00:00", accelerator="cpu", devices=1, logger=False)
    timers = [cb for cb in t.callbacks if isinstance(cb, Timer)]
    assert len(timers) == 1 and timers[0]._duration == 12 * 3600
    t2 = Trainer(max_time=None, accelerator="cpu", devices=1, logger=False)
    assert not [cb for cb in t2.callbacks if isinstance(cb, Timer)]
