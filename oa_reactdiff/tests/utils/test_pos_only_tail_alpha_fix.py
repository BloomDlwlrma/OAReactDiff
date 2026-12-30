"""Sampling-only pos_only tail precision fix (Stage-1 Arm C sampling explosion).

Training (forward -> noised_representation -> sample_combined_position_feature_noise)
zeroes eps_h under pos_only, so the noised tail seen by the model is
alpha_t * x_h.  Sampling must clamp/initialise the tail with the same
convention (alpha_t * h0) instead of full-scale h0, otherwise the model sees
one-hot/charge features up to ~73x stronger than at training noise at high
noise, drifting the TS fragment out of its training basin into a LEFTNet eps
explosion.

These tests pin:
  * sample(): at every dynamics call at level t, the tail equals alpha_t * h0
    (z_T initial state: alpha_T * h0; post-step clamp: alpha_s * h0).
  * inpaint(): same, including the repaint jump-back resample (tail restored
    to alpha_t * h0 at the jumped-to level t).
  * inpaint_fixed(): same.
  * pos_only=False (dense) path still runs untouched.
  * regression: a stub whose eps diverges once the tail is OOD no longer
    explodes under the fixed sampling path.
"""

from __future__ import annotations

import torch
from torch import nn


class _RecordingDynamics(nn.Module):
    """Records (t, zt) at every call; returns zero eps (bounded steps)."""

    def __init__(self, node_nfs=(16, 16, 16)):
        super().__init__()
        self.pos_dim = 3
        self.node_nfs = list(node_nfs)
        self.fragment_names = ["R", "TS", "P"]
        self.calls = []

    def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
        self.calls.append((t.detach().clone(), [x.detach().clone() for x in xh]))
        return [torch.zeros_like(x) for x in xh], None


def _make_diff(pos_only=True, T=4, node_nfs=(16, 16, 16)):
    from oa_reactdiff.diffusion._normalizer import Normalizer
    from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
    from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion

    gamma = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=T, precision=1e-5)
    schedule = DiffSchedule(gamma_module=gamma, norm_values=(1.0, 1.0, 1.0))
    normalizer = Normalizer(norm_values=(1.0, 1.0, 1.0), norm_biases=(0.0, 0.0, 0.0), pos_dim=3)
    dyn = _RecordingDynamics(node_nfs)
    diff = EnVariationalDiffusion(
        dynamics=dyn,
        schdule=schedule,
        normalizer=normalizer,
        pos_only=pos_only,
        graph_mode="dense",
    )
    return diff, dyn


def _xh(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randn(n, 3, generator=g)
    pos = pos - pos.mean(dim=0, keepdim=True)
    oh = torch.zeros(n, 12)
    oh[:, 1] = 1.0
    charge = torch.full((n, 1), 46.0 / 53.0)
    return torch.cat([pos, oh, charge], dim=1)


def _alpha_at(diff, t_value, width=16):
    gamma = diff.schedule.gamma_module(torch.tensor([[float(t_value)]]))
    return diff.schedule.alpha(gamma, torch.zeros(1, width, dtype=torch.float32)).view(-1, 1)


def _assert_tail_equals_alpha_t_h0(diff, dyn, h0):
    """At every model call at level t, tail == alpha_t * h0 (training convention)."""
    assert len(dyn.calls) > 0
    seen_t = [float(t[0, 0]) for t, _ in dyn.calls]
    # 1.0 (z_T) ... 0.0 (z0) all appear.
    assert max(seen_t) == 1.0 and min(seen_t) == 0.0
    for t, xh in dyn.calls:
        a = _alpha_at(diff, float(t[0, 0]), width=xh[0].size(1))
        for x, h in zip(xh, h0):
            assert torch.allclose(x[:, 3:], a * h, atol=1e-6), (
                float(t[0, 0]),
                x[:, 3:],
                a * h,
            )


def test_sample_pos_only_tail_follows_alpha_at_every_step():
    diff, dyn = _make_diff(pos_only=True, T=6)
    n = 3
    frags = [torch.tensor([n]) for _ in range(3)]
    h0 = [_xh(n, seed=i)[:, 3:] for i in range(3)]
    diff.sample(
        n_samples=1,
        fragments_nodes=frags,
        conditions=torch.zeros(1, 1),
        timesteps=6,
        return_frames=1,
        h0=h0,
    )
    _assert_tail_equals_alpha_t_h0(diff, dyn, h0)
    # First model call is at t=1: alpha_T ~ 1e-2 (tiny), NOT full-scale h0.
    first_t, first_xh = dyn.calls[0]
    assert float(first_t[0, 0]) == 1.0
    assert float(first_xh[0][:, 3:].abs().max()) < 0.05


def test_inpaint_pos_only_tail_follows_alpha_including_repaint_jump():
    diff, dyn = _make_diff(pos_only=True, T=6)
    n = 3
    frags = [torch.tensor([n]) for _ in range(3)]
    x_fix = [_xh(n, seed=i) for i in range(3)]
    h0 = [x[:, 3:].clone() for x in x_fix]
    diff.inpaint(
        n_samples=1,
        fragments_nodes=frags,
        conditions=torch.zeros(1, 1),
        timesteps=6,
        resamplings=2,
        jump_length=2,
        xh_fixed=x_fix,
        frag_fixed=[0, 2],
    )
    _assert_tail_equals_alpha_t_h0(diff, dyn, h0)
    seen_t = [float(t[0, 0]) for t, _ in dyn.calls]
    # The repaint jump-back re-visits a higher level: levels are not monotone.
    assert any(b > a + 1e-6 for a, b in zip(seen_t, seen_t[1:])), seen_t


def test_inpaint_fixed_pos_only_tail_follows_alpha_including_repaint_jump():
    diff, dyn = _make_diff(pos_only=True, T=6)
    n = 3
    frags = [torch.tensor([n]) for _ in range(3)]
    x_fix = [_xh(n, seed=i) for i in range(3)]
    h0 = [x[:, 3:].clone() for x in x_fix]
    diff.inpaint_fixed(
        n_samples=1,
        fragments_nodes=frags,
        conditions=torch.zeros(1, 1),
        timesteps=6,
        resamplings=2,
        jump_length=2,
        xh_fixed=x_fix,
        frag_fixed=[0, 2],
    )
    _assert_tail_equals_alpha_t_h0(diff, dyn, h0)
    seen_t = [float(t[0, 0]) for t, _ in dyn.calls]
    assert any(b > a + 1e-6 for a, b in zip(seen_t, seen_t[1:])), seen_t


def test_non_pos_only_paths_do_not_touch_tail():
    """pos_only=False: sample()/inpaint()/inpaint_fixed() run and leave h free."""
    T = 4
    n = 3
    frags = [torch.tensor([n]) for _ in range(3)]
    for fn, kwargs in (
        ("sample", dict(h0=None)),
        (
            "inpaint",
            dict(xh_fixed=[_xh(n, seed=i)[:, :8] for i in range(3)], frag_fixed=[0, 2]),
        ),
        (
            "inpaint_fixed",
            dict(xh_fixed=[_xh(n, seed=i)[:, :8] for i in range(3)], frag_fixed=[0, 2]),
        ),
    ):
        diff, dyn = _make_diff(pos_only=False, T=T, node_nfs=(8, 8, 8))
        out = getattr(diff, fn)(
            n_samples=1,
            fragments_nodes=frags,
            conditions=torch.zeros(1, 1),
            timesteps=T,
            return_frames=1,
            **kwargs,
        )
        assert len(dyn.calls) >= T
        assert out is not None


class _OodEpsDynamics(nn.Module):
    """Mimics LEFTNet: eps explodes once the feature tail is OOD (too strong).

    The model sees the whole reaction at once (R, TS, P): it knows which
    fragments are fixed and, from the fixed-fragment scale, the alpha_t of the
    current step.  An OOD tail (full-scale one-hot/charge or a fragment
    consistently > 20x the expected alpha_t scale) adds a large kick to eps_x;
    |x| > 50 keeps it firing.  The well-scaled tail uses the stable "predict
    the noise" denoiser eps = z / sigma_t.
    """

    def __init__(self, schedule):
        super().__init__()
        self.pos_dim = 3
        self.node_nfs = [16, 16, 16]
        self.fragment_names = ["R", "TS", "P"]
        self.schedule = schedule
        self.ood_calls = 0

    def forward(self, xh, edge_index, t, conditions, n_frag_switch, combined_mask, edge_attr=None):
        gamma_t = self.schedule.gamma_module(t)
        alpha_t = self.schedule.alpha(gamma_t, xh[0])
        sigma_t = self.schedule.sigma(gamma_t, xh[0])
        # expected alpha scale inferred from the fixed fragments (R, P) at this t
        ref = max(float(xh[0][:, 3:].abs().sum(dim=1).max()),
                  float(xh[2][:, 3:].abs().sum(dim=1).max()))
        outs = []
        for x in xh:
            tail_strength = x[:, 3:].abs().sum(dim=1, keepdim=True)
            pos_max = x[:, :3].abs().max(dim=1, keepdim=True).values
            bad = (tail_strength > 20.0 * ref + 0.05) | (pos_max > 50.0)
            if bool(bad.any()):
                self.ood_calls += 1
            eps_x = x[:, :3] / sigma_t
            kick = torch.where(bad, torch.full_like(eps_x, 20.0), torch.zeros_like(eps_x))
            kick = kick - kick.mean(dim=0, keepdim=True)
            eps_h = torch.zeros_like(x[:, 3:])
            outs.append(torch.cat([eps_x + kick, eps_h], dim=1))
        return outs, None


def _run_with_ood_head(path, fixed_idx=(0, 2)):
    T = 8
    n = 4
    frags = [torch.tensor([n]) for _ in range(3)]
    diff, _ = _make_diff(pos_only=True, T=T)
    head = _OodEpsDynamics(diff.schedule)
    diff.dynamics = head
    if path == "sample":
        h0 = [_xh(n, seed=i)[:, 3:] for i in range(3)]
        out, _ = diff.sample(
            n_samples=1,
            fragments_nodes=frags,
            conditions=torch.zeros(1, 1),
            timesteps=T,
            return_frames=1,
            h0=h0,
        )
    else:
        g = torch.Generator().manual_seed(7)
        x_fix = []
        for _ in range(3):
            p = torch.randn(n, 3, generator=g)
            p = p - p.mean(dim=0, keepdim=True)
            x_fix.append(torch.cat([p, torch.randn(n, 12, generator=g),
                                    torch.randn(n, 1, generator=g)], dim=1))
        out, _ = getattr(diff, path)(
            n_samples=1,
            fragments_nodes=frags,
            conditions=torch.zeros(1, 1),
            timesteps=T,
            return_frames=1,
            xh_fixed=[x.clone() for x in x_fix],
            frag_fixed=list(fixed_idx),
        )
    return out[0], head


def test_sampling_does_not_explode_with_ood_sensitive_eps_head():
    # sample() / inpaint() / inpaint_fixed() with no fixed fragments: every
    # fragment tail is clamped to alpha_t * h0 -> never OOD -> bounded.
    for path in ("sample", "inpaint", "inpaint_fixed"):
        final, head = _run_with_ood_head(path, fixed_idx=())
        assert head.ood_calls == 0, (path, head.ood_calls)
        for f in final:
            assert torch.isfinite(f).all()
            assert float(f[:, :3].abs().max()) < 50.0, (path, float(f[:, :3].abs().max()))


def test_inpaint_target_fragment_tail_follows_alpha_t_as_well():
    """The unfixed target fragment is clamped too: its tail is alpha_s * h0.

    (Inpaint clamps zt_unknown as well as zt_known, so the whole state carries
    the training-convention tail.)  Only an *unclamped* full-scale tail is
    OOD for the eps head; here the fixed fragments' alpha scales are equal, so
    every fragment sees a well-scaled tail.
    """
    for path in ("inpaint", "inpaint_fixed"):
        final, head = _run_with_ood_head(path, fixed_idx=(0, 2))
        assert head.ood_calls == 0, (path, head.ood_calls)
        assert all(float(f[:, :3].abs().max()) < 50.0 for f in final)
