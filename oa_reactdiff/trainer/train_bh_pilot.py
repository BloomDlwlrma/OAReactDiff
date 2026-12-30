"""Two-arm ``bh-pilot`` training entry point for OAReactDiff.

Arms (locked in ticket #6/#8):

* ``pretrained_transfer`` (Arm B): load ``pretrained-ts1x-diff.ckpt`` with
  ``weights_only=False``, resize the ``24`` vocab-dependent encoder/decoder tensors
  (preserving H/C/N/O/F rows and applying the configured ``charge_mode``), exact-match
  the ``224`` vocab-independent ``LEFTNet`` tensors with strict shape logging, start a
  fresh ``AdamW`` + fixed EMA, then run ``encoder_warmup_epochs`` with the ``LEFTNet``
  backbone frozen before full fine-tuning with a separate encoder LR group.
* ``compact_sparse_scratch`` (Arm C): clean compact sparse ``LEFTNet``
  (``num_layers=4, hidden_channels=128``) trained from scratch on the exact same
  ``bh_rtp.v1`` split, graph pruning, and loss.

Usage::

    python -m oa_reactdiff.trainer.train_bh_pilot --config configs/bh_pilot/arm_c_compact_sparse_scratch.yaml
    python -m oa_reactdiff.trainer.train_bh_pilot --config configs/bh_pilot/arm_b_pretrained_transfer.yaml

All paths are repo-relative / CLI-configurable; no absolute local paths are hardcoded.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from pytorch_lightning.callbacks import Timer

from oa_reactdiff.dataset.bh_rtp import ProcessedBHReaction
from oa_reactdiff.dataset.elements import BH_NODE_NFS
from oa_reactdiff.trainer.bh_pilot_config import BhPilotConfig, load_config
from oa_reactdiff.trainer.checkpoint_surgery import (
    CheckpointSurgeryError,
    build_target_state_dict,
    load_legacy_checkpoint,
    summary_counts,
)
from oa_reactdiff.trainer.ema import EMACallback
from oa_reactdiff.trainer.pl_trainer import DDPMModule

logger = logging.getLogger(__name__)


class _PerChunkTimer(Timer):
    """Lightning ``Timer`` that gives every chunk invocation a fresh budget.

    PL 2.4 persists the cumulative ``time_elapsed`` in the checkpoint and its
    ``Timer.load_state_dict`` restores it into ``_offset``.  A resumed chunk
    (e.g. chunk 2 of min(50 epochs, 12h)) would therefore already be over its
    budget and stop at 0 steps (``Timer.on_fit_start`` -> ``_check_time_remaining``).
    For resumable chunked training each invocation gets the full ``duration``
    budget, so we deliberately ignore the loaded elapsed time.
    """

    def load_state_dict(self, state_dict) -> None:  # noqa: ARG002 - ignore elapsed
        # Fresh budget per chunk: do not restore cumulative time_elapsed.
        self._offset = 0


def _model_config_dict(cfg: BhPilotConfig) -> Dict[str, Any]:
    m = cfg.model
    return dict(
        pos_require_grad=m.pos_require_grad,
        cutoff=m.cutoff_angstrom,
        num_layers=m.num_layers,
        hidden_channels=m.hidden_channels,
        num_radial=m.num_radial,
        in_hidden_channels=m.in_hidden_channels,
        reflect_equiv=m.reflect_equivariant,
        legacy=m.legacy,
        update=m.update,
        pos_grad=m.pos_grad,
        single_layer_output=m.single_layer_output,
        object_aware=m.object_aware,
        deg_norm_ref=m.deg_norm_ref,
        pos_prjt_max_radius=m.pos_prjt_max_radius,
    )


def _build_ddpm_module(cfg: BhPilotConfig) -> DDPMModule:
    training_config = dict(
        datadir=cfg.data.data_directory,
        split_layout=cfg.data.split_layout,
        charge_mode=cfg.data.charge_mode,
        remove_h=False,
        bz=cfg.training.batch_size,
        num_workers=cfg.training.num_workers,
        clip_grad=cfg.training.gradient_clip,
        gradient_clip_val=cfg.training.gradient_clip_value,
        ema=cfg.training.use_ema,
        ema_decay=cfg.training.ema_decay,
        swapping_react_prod=False,
        append_frag=False,
        use_by_ind=False,
        reflection=False,
        single_frag_only=False,
        only_ts=False,
        lr_schedule_type=cfg.training.lr_schedule_type,
        lr_schedule_config=dict(cfg.training.lr_schedule_config),
        encoder_warmup_epochs=cfg.training.encoder_warmup_epochs,
        encoders_learning_rate_multiplier=cfg.training.encoders_learning_rate_multiplier,
        backbone_learning_rate_multiplier=cfg.training.backbone_learning_rate_multiplier,
    )
    optimizer_config = dict(
        lr=cfg.optimizer.learning_rate,
        betas=list(cfg.optimizer.betas),
        weight_decay=cfg.optimizer.weight_decay,
        amsgrad=cfg.optimizer.amsgrad,
    )
    model_config = _model_config_dict(cfg)
    return DDPMModule(
        model_config=model_config,
        optimizer_config=optimizer_config,
        training_config=training_config,
        node_nfs=list(cfg.data.node_nfs) or list(BH_NODE_NFS),
        edge_nf=0,
        condition_nf=cfg.data.condition_nf,
        fragment_names=list(cfg.data.fragment_names),
        pos_dim=3,
        update_pocket_coords=True,
        condition_time=True,
        edge_cutoff=None,
        norm_values=(1.0, 1.0, 1.0),
        norm_biases=(0.0, 0.0, 0.0),
        noise_schedule=cfg.data.noise_schedule,
        timesteps=cfg.data.timesteps,
        precision=cfg.data.precision,
        loss_type="l2",
        pos_only=cfg.data.pos_only,
        process_type="BHReaction",
        model="leftnet",
        enforce_same_encoding=None,
        scales=[1.0, 2.0, 1.0],
        eval_epochs=cfg.training.eval_epochs,
        source=None,
        fixed_idx=None,
        graph_mode=cfg.data.graph_mode,
        intra_cutoff_angstrom=cfg.data.intra_cutoff_angstrom,
        eval_inplaint_during_training=cfg.training.eval_inplaint_during_training,
    )


def apply_pretrained_surgery(ddpm_module: DDPMModule, cfg: BhPilotConfig) -> Dict[str, Any]:
    """Arm B: load legacy checkpoint, resize vocab tensors, load into ``ddpm_module``."""
    ckpt_path = cfg.training.pretrained_checkpoint_path
    if not ckpt_path:
        raise CheckpointSurgeryError("pretrained_transfer arm requires pretrained_checkpoint_path")
    checkpoint = load_legacy_checkpoint(ckpt_path, map_location="cpu")
    pretrained_sd = checkpoint.get("state_dict", checkpoint)
    model_config = _model_config_dict(cfg)
    new_sd, report = build_target_state_dict(
        pretrained_state_dict=pretrained_sd,
        in_hidden_channels=model_config["in_hidden_channels"],
        num_layers=model_config["num_layers"],
        hidden_channels=model_config["hidden_channels"],
        num_radial=model_config["num_radial"],
        condition_nf=cfg.data.condition_nf,
        condition_time=True,
        pos_dim=3,
        node_nfs=list(cfg.data.node_nfs) or list(BH_NODE_NFS),
        leftnet_kwargs=model_config,
        charge_mode=cfg.data.charge_mode,
        strict=True,
    )
    counts = summary_counts(report)
    logger.info("checkpoint surgery: %s", json.dumps(counts))
    print("checkpoint surgery:", json.dumps(counts))
    # Load the resized state dict into the DDPMModule (dynamics model/encoders/decoders).
    dynamics = ddpm_module.ddpm.dynamics
    model_sd = {
        k.replace("ddpm.dynamics.model.", ""): v
        for k, v in new_sd.items()
        if k.startswith("ddpm.dynamics.model.")
    }
    enc_sd = {
        k.replace("ddpm.dynamics.encoders.", ""): v
        for k, v in new_sd.items()
        if k.startswith("ddpm.dynamics.encoders.")
    }
    dec_sd = {
        k.replace("ddpm.dynamics.decoders.", ""): v
        for k, v in new_sd.items()
        if k.startswith("ddpm.dynamics.decoders.")
    }
    dynamics.model.load_state_dict(model_sd, strict=True)
    dynamics.encoders.load_state_dict(enc_sd, strict=True)
    dynamics.decoders.load_state_dict(dec_sd, strict=True)
    return counts


def set_backbone_frozen(ddpm_module: DDPMModule, frozen: bool) -> None:
    """Freeze/unfreeze the LEFTNet backbone for Arm B encoder warmup."""
    for name, param in ddpm_module.ddpm.dynamics.model.named_parameters():
        param.requires_grad = not frozen


def build_data_module(cfg: BhPilotConfig):
    """Return lightweight train/val/test dataset factories bound to ``cfg``."""
    data_dir = Path(cfg.data.data_directory)

    def _make(split: str) -> ProcessedBHReaction:
        return ProcessedBHReaction(
            data_dir=data_dir,
            split=split,
            split_layout=cfg.data.split_layout,
            charge_mode=cfg.data.charge_mode,
            center=True,
            strict_sha256=True,
            device="cpu",
        )

    return _make


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="bh-pilot OAReactDiff two-arm training")
    parser.add_argument("--config", required=True, type=str, help="YAML/JSON config path")
    parser.add_argument("--dry-run", action="store_true", help="build model/config only")
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Resume a resumable chunk from a PL 2.4 last.ckpt (epoch/optimizer/global_step "
        "continue; max_epochs counts total epochs from the original run).",
    )
    parser.add_argument(
        "--max-time",
        type=str,
        default=None,
        help="Optional wall-clock cap in Lightning's DD:HH:MM:SS format (e.g. '00:12:00:00' "
        "for 12h); stops cleanly and saves last.ckpt at the next checkpoint boundary.",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args(argv)


def _resolve_resume_and_max_time(
    cfg: BhPilotConfig, args: argparse.Namespace
) -> tuple[Optional[str], Optional[str]]:
    """CLI flags override the config fields (single source: TrainingConfig).

    `max_time`: PL 2.4's `Trainer(max_time=...)` requires the ``DD:HH:MM:SS``
    string form (e.g. ``"00:12:00:00"`` for 12h); ``HH:MM:SS`` raises a
    Lightning ``MisconfigurationException`` -- we validate early with a clear
    message instead of letting it surface deep inside Trainer setup.
    """
    resume = (
        args.resume_from_checkpoint
        if getattr(args, "resume_from_checkpoint", None) is not None
        else cfg.training.resume_from_checkpoint
    )
    max_time = (
        args.max_time if getattr(args, "max_time", None) is not None else cfg.training.max_time
    )
    if max_time is not None:
        import re

        if not re.fullmatch(r"\d+:\d\d:\d\d:\d\d", str(max_time).strip()):
            raise ValueError(
                f"max_time={max_time!r} must use Lightning's DD:HH:MM:SS format "
                "(e.g. '00:12:00:00' for 12 hours)."
            )
    return resume, max_time


def _build_callbacks(cfg: BhPilotConfig, max_time: Optional[str]) -> List[Any]:
    """Training callbacks; ``max_time`` becomes a fresh-budget ``_PerChunkTimer``."""
    from pytorch_lightning.callbacks import (
        EarlyStopping,
        LearningRateMonitor,
        ModelCheckpoint,
    )

    callbacks: List[Any] = [
        EarlyStopping(
            monitor="val-totloss",
            patience=cfg.training.early_stopping_patience,
            verbose=True,
            log_rank_zero_only=True,
        ),
        ModelCheckpoint(
            monitor="val-totloss",
            dirpath=cfg.training.output_directory,
            filename="ddpm-{epoch:03d}-{val-totloss:.2f}",
            every_n_epochs=1,
            save_top_k=cfg.training.save_top_k,
            save_last=True,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]
    if cfg.training.use_ema:
        callbacks.append(EMACallback(decay=cfg.training.ema_decay))
    if max_time is not None:
        # Per-chunk timer: a resumed chunk gets a fresh wall-clock budget
        # (the stock Trainer(max_time=...) Timer persists cumulative elapsed).
        callbacks.append(_PerChunkTimer(duration=max_time, interval="step"))
    return callbacks


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.max_epochs is not None:
        cfg.training.max_epochs = args.max_epochs
    resume_from_checkpoint, max_time = _resolve_resume_and_max_time(cfg, args)
    cfg.training.resume_from_checkpoint = resume_from_checkpoint
    cfg.training.max_time = max_time

    os.makedirs(cfg.training.output_directory, exist_ok=True)
    with open(Path(cfg.training.output_directory) / "resolved_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    ddpm = _build_ddpm_module(cfg)
    surgery_counts = None
    if cfg.training.is_transfer_arm and not resume_from_checkpoint:
        # Fresh Arm B start: pretrained surgery.  On a resume chunk the
        # checkpoint already carries the (possibly fine-tuned) weights, so skip
        # the redundant surgery (and the pretrained ckpt path need not exist).
        surgery_counts = apply_pretrained_surgery(ddpm, cfg)

    # The arm-B warmup schedule is stored on the module itself.
    ddpm.training_config["encoder_warmup_epochs"] = cfg.training.encoder_warmup_epochs
    ddpm.encoder_warmup_epochs = int(cfg.training.encoder_warmup_epochs or 0)
    ddpm.encoders_learning_rate_multiplier = float(cfg.training.encoders_learning_rate_multiplier)
    ddpm.backbone_learning_rate_multiplier = float(cfg.training.backbone_learning_rate_multiplier)
    if ddpm.encoder_warmup_epochs > 0:
        set_backbone_frozen(ddpm, True)

    if args.dry_run:
        total_params = sum(p.numel() for p in ddpm.parameters())
        info = {
            "arm": cfg.training.arm,
            "total_params": total_params,
            "surgery_counts": surgery_counts,
        }
        print(json.dumps(info, indent=2))
        return 0

    # Full training loop uses PyTorch Lightning 2.4 `Trainer` and the
    # ProcessedBHReaction datasets.
    from pytorch_lightning import Trainer, seed_everything

    seed_everything(cfg.training.seed, workers=True)
    device = args.device
    if device == "auto":
        device = "gpu" if torch.cuda.is_available() else "cpu"

    callbacks = _build_callbacks(cfg, max_time)

    # Keep Lightning's CSV logger out of the repository root (gitignored dir).
    os.makedirs(cfg.training.lightning_log_directory, exist_ok=True)
    from pytorch_lightning.loggers import CSVLogger

    csv_logger = CSVLogger(
        save_dir=cfg.training.lightning_log_directory, name=cfg.training.arm
    )

    trainer = Trainer(
        max_epochs=cfg.training.max_epochs,
        accelerator=device,
        devices=1,
        strategy="auto",
        log_every_n_steps=cfg.training.log_every_n_steps,
        callbacks=callbacks,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        gradient_clip_val=cfg.training.gradient_clip_value,
        limit_train_batches=cfg.training.limit_train_batches,
        limit_val_batches=cfg.training.limit_val_batches,
        precision=cfg.training.precision,
        logger=csv_logger,
        default_root_dir=cfg.training.lightning_log_directory,
    )
    trainer.fit(ddpm, ckpt_path=resume_from_checkpoint)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
