from typing import Dict, List, Optional, Tuple

from pathlib import Path
import torch
import copy
from torch import nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import (
    CosineAnnealingWarmRestarts,
    ReduceLROnPlateau,
    StepLR,
)
from pytorch_lightning import LightningModule
from torchmetrics.classification import (
    BinaryAccuracy,
    BinaryAUROC,
    BinaryF1Score,
    BinaryPrecision,
    BinaryCohenKappa,
)
from torchmetrics import PearsonCorrCoef, SpearmanCorrCoef, MeanAbsoluteError

from oa_reactdiff.dataset import (
    ProcessedQM9,
    ProcessedDoubleQM9,
    ProcessedTripleQM9,
    ProcessedTS1x,
)
from oa_reactdiff.dataset.bh_rtp import ProcessedBHReaction
from oa_reactdiff.dynamics import EGNNDynamics, Confidence
from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
from oa_reactdiff.diffusion._normalizer import Normalizer, FEATURE_MAPPING
from oa_reactdiff.diffusion.en_diffusion import EnVariationalDiffusion
from oa_reactdiff.trainer._metrics import average_over_batch_metrics, pretty_print
import oa_reactdiff.utils.training_tools as utils
from oa_reactdiff.analyze.rmsd import batch_rmsd

PROCESS_FUNC = {
    "QM9": ProcessedQM9,
    "DoubleQM9": ProcessedDoubleQM9,
    "TripleQM9": ProcessedTripleQM9,
    "TS1x": ProcessedTS1x,
    "BHReaction": ProcessedBHReaction,
}
FILE_TYPE = {
    "QM9": ".npz",
    "DoubleQM9": ".npz",
    "TripleQM9": ".npz",
    "TS1x": ".pkl",
    "BHReaction": ".npz",
}
LR_SCHEDULER = {
    "cos": CosineAnnealingWarmRestarts,
    "step": StepLR,
}
PLATEAU_MONITOR = "val-totloss"

# String key stored in `hyper_parameters["model"]`.
MODEL_KEY_LEFTNET = "leftnet"
MODEL_KEY_EGNN = "egnn"


def resolve_model_module(model):
    """Map a model class/string key to the ``nn.Module`` class to instantiate.

    Newly saved checkpoints store a *string* key (e.g. ``"leftnet"``) in
    ``hyper_parameters["model"]`` so ``torch.load(..., weights_only=True)`` works;
    legacy checkpoints may still carry the class object itself.
    """
    if isinstance(model, str):
        if model.lower() == MODEL_KEY_LEFTNET:
            from oa_reactdiff.model import LEFTNet

            return LEFTNet
        if model.lower() == MODEL_KEY_EGNN:
            from oa_reactdiff.model import EGNN

            return EGNN
        raise KeyError(f"Unknown model key {model!r}")
    return model


def model_key_for(model) -> str:
    """Canonical string key stored in hyper_parameters for a model class/string."""
    if isinstance(model, str):
        return model.lower()
    name = getattr(model, "__name__", str(model)).lower()
    if "leftnet" in name:
        return MODEL_KEY_LEFTNET
    if "egnn" in name:
        return MODEL_KEY_EGNN
    return name


class DDPMModule(LightningModule):
    def __init__(
        self,
        model_config: Dict,
        optimizer_config: Dict,
        training_config: Dict,
        node_nfs: List[int] = [9] * 3,
        edge_nf: int = 4,
        condition_nf: int = 3,
        fragment_names: List[str] = ["inorg_node", "org_edge", "org_node"],
        pos_dim: int = 3,
        update_pocket_coords: bool = True,
        condition_time: bool = True,
        edge_cutoff: Optional[float] = None,
        norm_values: Tuple = (1.0, 1.0, 1.0),
        norm_biases: Tuple = (0.0, 0.0, 0.0),
        noise_schedule: str = "polynomial_2",
        timesteps: int = 1000,
        precision: float = 1e-5,
        loss_type: str = "l2",
        pos_only: bool = False,
        process_type: Optional[str] = None,
        model: nn.Module = None,
        enforce_same_encoding: Optional[List] = None,
        scales: List[float] = [1.0, 1.0, 1.0],
        eval_epochs: int = 20,
        source: Optional[Dict] = None,
        fixed_idx: Optional[List] = None,
        graph_mode: str = "dense",
        intra_cutoff_angstrom: float = 10.0,
        eval_inplaint_during_training: bool = False,
    ) -> None:
        super().__init__()
        from oa_reactdiff.model import LEFTNet

        model = resolve_model_module(model) if model is not None else LEFTNet
        self.model_key = model_key_for(model)
        egnn_dynamics = EGNNDynamics(
            model_config=model_config,
            node_nfs=node_nfs,
            edge_nf=edge_nf,
            condition_nf=condition_nf,
            fragment_names=fragment_names,
            pos_dim=pos_dim,
            update_pocket_coords=update_pocket_coords,
            condition_time=condition_time,
            edge_cutoff=edge_cutoff,
            model=model,
            enforce_same_encoding=enforce_same_encoding,
            source=source,
        )

        normalizer = Normalizer(
            norm_values=norm_values,
            norm_biases=norm_biases,
            pos_dim=pos_dim,
        )

        gamma_module = PredefinedNoiseSchedule(
            noise_schedule=noise_schedule,
            timesteps=timesteps,
            precision=precision,
        )
        schedule = DiffSchedule(gamma_module=gamma_module, norm_values=norm_values)

        self.ddpm = EnVariationalDiffusion(
            dynamics=egnn_dynamics,
            schdule=schedule,
            normalizer=normalizer,
            size_histogram=None,
            loss_type=loss_type,
            pos_only=pos_only,
            fixed_idx=fixed_idx,
            graph_mode=graph_mode,
            intra_cutoff_angstrom=intra_cutoff_angstrom,
        )
        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.training_config = training_config
        self.loss_type = loss_type
        self.n_fragments = len(fragment_names)
        self.remove_h = training_config.get("remove_h", False)
        self.pos_only = pos_only
        self.process_type = process_type or "QM9"
        self.scales = scales

        sampling_gamma_module = PredefinedNoiseSchedule(
            noise_schedule="polynomial_2",
            timesteps=150,
            precision=precision,
        )
        self.sampling_schedule = DiffSchedule(
            gamma_module=sampling_gamma_module,
            norm_values=norm_values,
        )
        self.eval_epochs = eval_epochs
        self.eval_inplaint_during_training = eval_inplaint_during_training
        # Arm B encoder warmup: freeze the LEFTNet backbone for the first
        # `encoder_warmup_epochs` epochs, then unfreeze.  Optional LR multipliers
        # create separate encoder/backbone param groups.
        self.encoder_warmup_epochs = int(training_config.get("encoder_warmup_epochs", 0) or 0)
        self.encoders_learning_rate_multiplier = float(
            training_config.get("encoders_learning_rate_multiplier", 1.0) or 1.0
        )
        self.backbone_learning_rate_multiplier = float(
            training_config.get("backbone_learning_rate_multiplier", 1.0) or 1.0
        )
        if self.encoder_warmup_epochs > 0:
            self._set_backbone_frozen(True)

        self.clip_grad = training_config.get("clip_grad", False)
        if self.clip_grad:
            self.gradnorm_queue = utils.Queue()
            self.gradnorm_queue.add(3000)

        # NaN step guard state: set by configure_gradient_clipping when it sees a
        # non-finite grad_norm (grads zeroed -> the pending optimizer.step() is a
        # no-op); read by EMACallback.on_train_batch_end (skip that step's EMA
        # update); cleared at the start of the next backward pass.  Plain Python
        # attr: not in state_dict/hparams.
        self._skip_optimizer_step = False

        # Accumulators for PL 2.x `*_epoch_end` hooks (PL 1.x passed the list of
        # step outputs as an argument; PL 2.x passes none).
        self._val_step_outputs: List[Dict] = []
        self._train_rmsd_outputs: List[Dict] = []
        # Store a *string* model key (not the LEFTNet class object) so newly saved
        # checkpoints load with torch.load(..., weights_only=True).
        hparams = dict(
            model_config=model_config,
            optimizer_config=optimizer_config,
            training_config=training_config,
            node_nfs=node_nfs,
            edge_nf=edge_nf,
            condition_nf=condition_nf,
            fragment_names=fragment_names,
            pos_dim=pos_dim,
            update_pocket_coords=update_pocket_coords,
            condition_time=condition_time,
            edge_cutoff=edge_cutoff,
            norm_values=norm_values,
            norm_biases=norm_biases,
            noise_schedule=noise_schedule,
            timesteps=timesteps,
            precision=precision,
            loss_type=loss_type,
            pos_only=pos_only,
            process_type=process_type,
            model=self.model_key,
            enforce_same_encoding=enforce_same_encoding,
            scales=scales,
            eval_epochs=eval_epochs,
            source=None,
            fixed_idx=fixed_idx,
            graph_mode=graph_mode,
            intra_cutoff_angstrom=intra_cutoff_angstrom,
            eval_inplaint_during_training=eval_inplaint_during_training,
        )
        self.save_hyperparameters(hparams)

    def _set_backbone_frozen(self, frozen: bool) -> None:
        for param in self.ddpm.dynamics.model.parameters():
            param.requires_grad = not frozen

    def _is_warmup_epoch(self, epoch: Optional[int] = None) -> bool:
        epoch = self.current_epoch if epoch is None else epoch
        return self.encoder_warmup_epochs > 0 and epoch < self.encoder_warmup_epochs

    def backward(self, loss, *args, **kwargs) -> None:
        """Clear the previous step's NaN-guard flag, then run the normal backward.

        PL 2.4 runs, per optimizer step (and per accumulation batch for
        `backward`): `training_step` -> `backward` -> `on_before_optimizer_step`
        -> `configure_gradient_clipping` -> `optimizer.step` ->
        `on_train_batch_end`.  Clearing `_skip_optimizer_step` here (before the
        new step's `configure_gradient_clipping` can set it again) means the
        flag stays visible to that step's `on_train_batch_end` (EMA skip) and is
        never stale on the following step.
        """
        self._skip_optimizer_step = False
        super().backward(loss, *args, **kwargs)

    def on_train_epoch_start(self) -> None:
        """Arm B encoder warmup: freeze backbone during warmup, then unfreeze."""
        if self.encoder_warmup_epochs <= 0:
            return
        should_freeze = self._is_warmup_epoch()
        self._set_backbone_frozen(should_freeze)
        if self.trainer is not None and self.trainer.is_global_zero:
            print(
                f"Epoch {self.current_epoch}: backbone "
                f"{'frozen (encoder warmup)' if should_freeze else 'unfrozen (full fine-tune)'}"
            )

    def configure_optimizers(self):
        # All parameters stay in the optimizer; during encoder warmup the backbone
        # has requires_grad=False, so AdamW sees grad=None and leaves it untouched
        # until `on_train_epoch_start` unfreezes it.
        parameters = list(self.ddpm.parameters())
        base_lr = self.optimizer_config.get("lr", self.optimizer_config.get("learning_rate"))
        optimizer_kwargs = {
            k: v for k, v in self.optimizer_config.items() if k not in ("lr", "learning_rate")
        }
        if (
            self.encoders_learning_rate_multiplier != 1.0
            or self.backbone_learning_rate_multiplier != 1.0
        ):
            enc_ids = {id(p) for p in self.ddpm.dynamics.encoders.parameters()}
            enc_params = [p for p in parameters if id(p) in enc_ids]
            backbone_params = [p for p in parameters if id(p) not in enc_ids]
            param_groups = [
                {"params": enc_params, "lr": base_lr * self.encoders_learning_rate_multiplier},
                {"params": backbone_params, "lr": base_lr * self.backbone_learning_rate_multiplier},
            ]
            optimizer = torch.optim.AdamW(param_groups, **optimizer_kwargs)
        else:
            optimizer = torch.optim.AdamW(parameters, lr=base_lr, **optimizer_kwargs)
        schedule_type = self.training_config.get("lr_schedule_type")
        if schedule_type is None:
            return optimizer
        schedule_config = dict(self.training_config.get("lr_schedule_config") or {})
        if schedule_type == "plateau":
            # ReduceLROnPlateau must be returned as a Lightning scheduler dict with
            # an explicit monitor (`val-totloss`, logged on the full validation set).
            scheduler = ReduceLROnPlateau(optimizer, **schedule_config)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": PLATEAU_MONITOR,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        scheduler_func = LR_SCHEDULER[schedule_type]
        scheduler = scheduler_func(optimizer=optimizer, **schedule_config)
        return [optimizer], [scheduler]

    def setup(self, stage: Optional[str] = None):
        func = PROCESS_FUNC[self.process_type]
        ft = FILE_TYPE[self.process_type]
        if self.process_type == "BHReaction":
            # bh_rtp.v1: configurable data_directory + split; no hardcoded filenames.
            data_dir = Path(self.training_config["datadir"])
            common = dict(
                data_dir=data_dir,
                split_layout=self.training_config.get("split_layout", "auto"),
                charge_mode=self.training_config.get("charge_mode", "drop"),
                center=True,
                strict_sha256=True,
                device="cpu",
            )
            if stage == "fit":
                self.train_dataset = func(split="train", **common)
                self.val_dataset = func(split="val", **common)
            elif stage in ("test", "validate"):
                self.val_dataset = func(split="val", **common)
                if stage == "test":
                    self.test_dataset = func(split="test", **common)
            elif stage == "predict":
                self.test_dataset = func(split="test", **common)
            else:
                raise NotImplementedError
            return
        if stage == "fit":
            self.train_dataset = func(
                Path(self.training_config["datadir"], f"train_addprop{ft}"),
                **self.training_config,
            )
            self.training_config["reflection"] = False  # Turn off reflection in val.
            self.val_dataset = func(
                Path(self.training_config["datadir"], f"valid_addprop{ft}"),
                **self.training_config,
            )
        elif stage == "test":
            self.test_dataset = func(
                Path(self.training_config["datadir"], f"test{ft}"),
                **self.training_config,
            )
        else:
            raise NotImplementedError

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            self.training_config["bz"],
            shuffle=True,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.train_dataset.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            self.training_config["bz"],
            shuffle=False,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.val_dataset.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            self.training_config["bz"],
            shuffle=False,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.test_dataset.collate_fn,
        )

    def compute_loss(self, batch):
        representations, conditions = batch
        loss_terms = self.ddpm.forward(
            representations,
            conditions,
        )
        info = {}
        if not self.pos_only:
            denoms = [
                (self.ddpm.pos_dim + self.ddpm.node_nfs[ii])
                * representations[ii]["size"]
                for ii in range(self.n_fragments)
            ]
        else:
            denoms = [
                self.ddpm.pos_dim * representations[ii]["size"]
                for ii in range(self.n_fragments)
            ]
        error_t_normalized = [
            loss_terms["error_t"][ii] / denoms[ii] * self.scales[ii]
            for ii in range(self.n_fragments)
        ]
        if self.loss_type == "l2" and self.training:
            # normalize loss_t
            loss_t = torch.stack(error_t_normalized, dim=0).sum(dim=0)

            # normalize loss_0
            loss_0_x = [
                loss_terms["loss_0_x"][ii]
                * self.scales[ii]
                / (self.ddpm.pos_dim * representations[ii]["size"])
                for ii in range(self.n_fragments)
            ]
            loss_0_x = torch.stack(loss_0_x, dim=0).sum(dim=0)
            loss_0_cat = torch.stack(loss_terms["loss_0_cat"], dim=0).sum(dim=0)
            loss_0_charge = torch.stack(loss_terms["loss_0_charge"], dim=0).sum(dim=0)
            loss_0 = loss_0_x + loss_0_cat + loss_0_charge

        # VLB objective or evaluation step
        else:
            # Note: SNR_weight should be negative
            error_t = [
                -self.ddpm.T * 0.5 * loss_terms["SNR_weight"] * _error_t
                for _error_t in loss_terms["error_t"]
            ]
            loss_t = torch.stack(error_t, dim=0).sum(dim=0)

            loss_0_x = torch.stack(loss_terms["loss_0_x"], dim=0).sum(dim=0)
            loss_0_cat = torch.stack(loss_terms["loss_0_cat"], dim=0).sum(dim=0)
            loss_0_charge = torch.stack(loss_terms["loss_0_charge"], dim=0).sum(dim=0)
            loss_0 = (
                loss_0_x + loss_0_cat + loss_0_charge + loss_terms["neg_log_constants"]
            )

        nll = loss_t + loss_0 + loss_terms["kl_prior"]

        for ii in range(self.n_fragments):
            info[f"error_t_{ii}"] = error_t_normalized[ii].mean().item() / (
                self.scales[ii] + 1e-4
            )
            info[f"unorm_error_t_{ii}"] = loss_terms["error_t"][ii].mean().item()

        # Correct for normalization on x.
        if not (self.loss_type == "l2" and self.training):
            nll = nll - loss_terms["delta_log_px"]

            # Transform conditional nll into joint nll
            # Note:
            # loss = -log p(x,h|N) and log p(x,h,N) = log p(x,h|N) + log p(N)
            # Therefore, log p(x,h|N) = -loss + log p(N)
            # => loss_new = -log p(x,h,N) = loss - log p(N)
            nll = nll - loss_terms["log_pN"]

        return nll, info

    def eval_inplaint_batch(
        self,
        batch: List,
        resamplings: int = 5,
        jump_length: int = 5,
        frag_fixed: List = [0, 2],
    ):
        sampling_ddpm = copy.deepcopy(self.ddpm)
        sampling_ddpm.schedule = self.sampling_schedule
        sampling_ddpm.T = self.sampling_schedule.gamma_module.timesteps
        sampling_ddpm.eval()

        representations, conditions = batch
        xh_fixed = [
            torch.cat(
                [repre[feature_type] for feature_type in FEATURE_MAPPING],
                dim=1,
            )
            for repre in representations
        ]
        n_samples = representations[0]["size"].size(0)
        fragments_nodes = [repre["size"] for repre in representations]
        with torch.no_grad():
            out_samples, _ = sampling_ddpm.inpaint(
                n_samples=n_samples,
                fragments_nodes=fragments_nodes,
                conditions=conditions,
                return_frames=1,
                resamplings=resamplings,
                jump_length=jump_length,
                timesteps=None,
                xh_fixed=xh_fixed,
                frag_fixed=frag_fixed,
            )
        rmsds = batch_rmsd(
            fragments_nodes,
            out_samples[0],
            xh_fixed,
            idx=1,
            threshold=0.5,
            same_order=True,
        )
        return np.mean(rmsds), np.median(rmsds)

    def _maybe_eval_inplaint(self, batch, batch_idx, prefix):
        if (
            not self.eval_inplaint_during_training
            or self.eval_epochs <= 0
            or (self.current_epoch + 1) % self.eval_epochs != 0
            or batch_idx != 0
        ):
            return np.nan, np.nan
        if batch_idx == 0:
            if self.trainer.is_global_zero:
                print(
                    f"evaluation on samping for {prefix} batch...",
                    batch[1].shape,
                    batch_idx,
                )
            return self.eval_inplaint_batch(batch)
        return np.nan, np.nan

    def training_step(self, batch, batch_idx):
        nll, info = self.compute_loss(batch)
        loss = nll.mean(0)

        self.log("train-totloss", loss, rank_zero_only=True)
        for k, v in info.items():
            self.log(f"train-{k}", v, rank_zero_only=True)

        rmsd_mean, rmsd_median = self._maybe_eval_inplaint(batch, batch_idx, "training")
        info["rmsd"], info["rmsd-median"] = rmsd_mean, rmsd_median
        info["loss"] = loss
        self._train_rmsd_outputs.append(
            {"rmsd": rmsd_mean, "rmsd-median": rmsd_median}
        )
        return loss

    def _shared_eval(self, batch, batch_idx, prefix, *args):
        nll, info = self.compute_loss(batch)
        loss = nll.mean(0)
        info["totloss"] = loss.item()

        rmsd_mean, rmsd_median = self._maybe_eval_inplaint(batch, batch_idx, "validation")
        info["rmsd"], info["rmsd-median"] = rmsd_mean, rmsd_median

        info_prefix = {}
        for k, v in info.items():
            info_prefix[f"{prefix}-{k}"] = v
        return info_prefix

    def validation_step(self, batch, batch_idx, *args):
        out = self._shared_eval(batch, batch_idx, "val", *args)
        self._val_step_outputs.append(out)
        return out

    def test_step(self, batch, batch_idx, *args):
        out = self._shared_eval(batch, batch_idx, "test", *args)
        self._val_step_outputs.append(out)
        return out

    def on_validation_epoch_end(self):
        """PL 2.x replacement for removed `validation_epoch_end`."""
        val_step_outputs = self._val_step_outputs
        self._val_step_outputs = []
        if not val_step_outputs:
            return
        val_epoch_metrics = average_over_batch_metrics(val_step_outputs)
        if self.trainer is not None and self.trainer.is_global_zero:
            pretty_print(self.current_epoch, val_epoch_metrics, prefix="val")
        val_epoch_metrics.update({"epoch": self.current_epoch})
        for k, v in val_epoch_metrics.items():
            self.log(k, v, sync_dist=True)

    def on_train_epoch_end(self) -> None:
        """PL 2.x replacement for removed `training_epoch_end`."""
        outputs = self._train_rmsd_outputs
        self._train_rmsd_outputs = []
        if not outputs:
            return
        epoch_metrics = average_over_batch_metrics(
            outputs, allowed=["rmsd", "rmsd-median"]
        )
        for k, v in epoch_metrics.items():
            self.log(f"train-{k}", v, sync_dist=True)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        """PL 2.x signature (the `optimizer_idx` argument was removed)."""
        if not self.clip_grad:
            return

        # Allow gradient norm to be 150% + 1.5 * stdev of the recent history.
        max_grad_norm = 1.5 * self.gradnorm_queue.mean() + 3 * self.gradnorm_queue.std()

        # Get current grad_norm
        params = [p for g in optimizer.param_groups for p in g["params"]]
        grad_norm = utils.get_grad_norm(params)

        # NaN/Inf guard: `float('nan') > max_grad_norm` is False, so without this
        # guard NaN grads reach AdamW (and EMACallback), permanently poisoning the
        # weights.  Zero the grads and flag the step so the EMA update is skipped
        # too; the pending `optimizer.step()` then sees grads None and is a no-op.
        if not torch.isfinite(grad_norm):
            n_params = sum(1 for p in params if p.grad is not None)
            n_nonfinite = sum(
                1
                for p in params
                if p.grad is not None and not torch.isfinite(p.grad).all()
            )
            optimizer.zero_grad(set_to_none=True)
            self._skip_optimizer_step = True
            print(
                f"Warning: non-finite grad_norm ({float(grad_norm)}); zeroing gradients and "
                f"skipping this optimizer step ({n_nonfinite}/{n_params} params non-finite)."
            )
            return

        # Lightning will handle the gradient clipping
        self.clip_gradients(
            optimizer, gradient_clip_val=max_grad_norm, gradient_clip_algorithm="norm"
        )

        if float(grad_norm) > max_grad_norm:
            self.gradnorm_queue.add(float(max_grad_norm))
        else:
            self.gradnorm_queue.add(float(grad_norm))

        if float(grad_norm) > max_grad_norm:
            print(
                f"Clipped gradient with value {grad_norm:.1f} "
                f"while allowed {max_grad_norm:.1f}"
            )


class ConfModule(LightningModule):
    def __init__(
        self,
        model_config: Dict,
        optimizer_config: Dict,
        training_config: Dict,
        node_nfs: List[int] = [9] * 3,
        edge_nf: int = 4,
        condition_nf: int = 1,
        fragment_names: List[str] = ["inorg_node", "org_edge", "org_node"],
        pos_dim: int = 3,
        edge_cutoff: Optional[float] = None,
        process_type: Optional[str] = None,
        model: nn.Module = None,
        enforce_same_encoding: Optional[List] = None,
        source: Optional[Dict] = None,
        classification: bool = True,
        name_temp: str = "conf_hold",
        target_key: str = "rmsd",
    ) -> None:
        super().__init__()
        from oa_reactdiff.model import LEFTNet

        model = resolve_model_module(model) if model is not None else LEFTNet
        self.model_key = model_key_for(model)
        self.confidence = Confidence(
            model_config=model_config,
            node_nfs=node_nfs,
            edge_nf=edge_nf,
            condition_nf=condition_nf,
            fragment_names=fragment_names,
            pos_dim=pos_dim,
            edge_cutoff=edge_cutoff,
            model=model,
            enforce_same_encoding=enforce_same_encoding,
            source=source,
        )

        self.model_config = model_config
        self.optimizer_config = optimizer_config
        self.training_config = training_config
        self.n_fragments = len(fragment_names)
        self.remove_h = training_config.get("remove_h", False)
        self.process_type = process_type or "QM9"
        self.classification = classification
        self.name_temp = name_temp
        self.target_key = target_key

        self.clip_grad = training_config.get("clip_grad", False)
        if self.clip_grad:
            self.gradnorm_queue = utils.Queue()
            self.gradnorm_queue.add(3000)
        self._val_step_outputs: List[Dict] = []
        hparams = dict(
            model_config=model_config,
            optimizer_config=optimizer_config,
            training_config=training_config,
            node_nfs=node_nfs,
            edge_nf=edge_nf,
            condition_nf=condition_nf,
            fragment_names=fragment_names,
            pos_dim=pos_dim,
            edge_cutoff=edge_cutoff,
            process_type=process_type,
            model=self.model_key,
            enforce_same_encoding=enforce_same_encoding,
            source=None,
            classification=classification,
            name_temp=name_temp,
            target_key=target_key,
        )
        self.save_hyperparameters(hparams)

        if classification:
            self.AccEval = BinaryAccuracy(
                threshold=0.5,
            )
            self.AUCEval = BinaryAUROC()
            self.PrecisionEval = BinaryPrecision(
                threshold=0.5,
            )
            self.F1Eval = BinaryF1Score(threshold=0.5)
            self.KappaEval = BinaryCohenKappa(threshold=0.5)
            self.loss_fn = nn.BCELoss()
        else:
            self.loss_fn = nn.MSELoss()
            self.MAEEval = MeanAbsoluteError()
            self.PearsonEval = PearsonCorrCoef()
            self.SpearmanEval = SpearmanCorrCoef()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.confidence.parameters(), **self.optimizer_config
        )
        schedule_type = self.training_config.get("lr_schedule_type")
        if schedule_type is None:
            return optimizer
        schedule_config = dict(self.training_config.get("lr_schedule_config") or {})
        if schedule_type == "plateau":
            scheduler = ReduceLROnPlateau(optimizer, **schedule_config)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": PLATEAU_MONITOR,
                    "interval": "epoch",
                    "frequency": 1,
                },
            }
        scheduler_func = LR_SCHEDULER[schedule_type]
        scheduler = scheduler_func(optimizer=optimizer, **schedule_config)
        return [optimizer], [scheduler]

    def setup(self, stage: Optional[str] = None):
        func = PROCESS_FUNC[self.process_type]
        ft = FILE_TYPE[self.process_type]
        if stage == "fit":
            tr_name = self.name_temp.replace("hold", "train")
            val_name = self.name_temp.replace("hold", "valid")
            self.train_dataset = func(
                Path(self.training_config["datadir"], f"{tr_name}{ft}"),
                **self.training_config,
            )
            self.training_config["reflection"] = False  # Turn off reflection in val.
            self.val_dataset = func(
                Path(self.training_config["datadir"], f"{val_name}{ft}"),
                **self.training_config,
            )
            print("# of training data: ", len(self.train_dataset))
            print("# of validation data: ", len(self.val_dataset))
        elif stage == "test":
            te_name = self.name_temp.replace("hold", "test")
            self.test_dataset = func(
                Path(self.training_config["datadir"], f"{te_name}{ft}"),
                **self.training_config,
            )
        else:
            raise NotImplementedError

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            self.training_config["bz"],
            shuffle=True,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.train_dataset.collate_fn,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            self.training_config["bz"],
            shuffle=False,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.val_dataset.collate_fn,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            self.training_config["bz"],
            shuffle=False,
            num_workers=self.training_config["num_workers"],
            collate_fn=self.test_dataset.collate_fn,
        )

    def compute_loss(self, batch):
        representations, res = batch
        conditions = res["condition"]
        # targets = res["target"] if self.classification else res["rmsd"]
        targets = res[self.target_key]
        preds = self.confidence.forward(
            representations,
            conditions,
        ).to(targets.device)

        if self.classification:
            preds = torch.sigmoid(preds)
            info = {
                "acc": self.AccEval(preds, targets).item(),
                "AUC": self.AUCEval(preds, targets).item(),
                "mean": torch.mean(preds.round()).item(),
                "precision": self.PrecisionEval(preds, targets).item(),
                "F1": self.F1Eval(preds, targets).item(),
                # "Kappa": self.KappaEval(preds, targets).item(),
            }
        else:
            # preds = torch.log10(torch.clamp(preds, min=1e-4))
            # targets = torch.log10(torch.clamp(targets, min=1e-4))
            info = {
                "MAE": self.MAEEval(preds, targets).item(),
                "Pearson": self.PearsonEval(preds, targets).item(),
                "mean": torch.mean(preds).item(),
                "Spearman": self.SpearmanEval(preds, targets).item(),
            }

        loss = self.loss_fn(preds, targets.float())
        return loss, info

    @torch.no_grad()
    def predict_output_df(self, batch, batch_idx, key=None):
        representations, res = batch
        conditions = res["condition"]
        targets = res["target"].cpu().numpy()
        rmsds = res["rmsd"].cpu().numpy()
        preds = self.confidence.forward(
            representations,
            conditions,
        )

        if self.classification:
            preds = torch.sigmoid(preds)
        else:
            preds = 1 - preds
        preds = preds.cpu().numpy()

        key = batch_idx or key
        names = [f"{batch_idx}_{idx}" for idx in range(targets.shape[0])]
        zipped = zip(names, preds, rmsds, targets)
        columns = ["name", "confidence", "rmsd", "target"]
        df = pd.DataFrame(zipped, columns=columns)
        return df

    def training_step(self, batch, batch_idx):
        loss, info = self.compute_loss(batch)
        self.log("train-totloss", loss, rank_zero_only=True)

        for k, v in info.items():
            self.log(f"train-{k}", v, rank_zero_only=True)
        return loss

    def _shared_eval(self, batch, batch_idx, prefix, *args):
        loss, info = self.compute_loss(batch)
        info["totloss"] = loss.item()

        info_prefix = {}
        for k, v in info.items():
            info_prefix[f"{prefix}-{k}"] = v
        return info_prefix

    def validation_step(self, batch, batch_idx, *args):
        out = self._shared_eval(batch, batch_idx, "val", *args)
        self._val_step_outputs.append(out)
        return out

    def test_step(self, batch, batch_idx, *args):
        out = self._shared_eval(batch, batch_idx, "test", *args)
        self._val_step_outputs.append(out)
        return out

    def on_validation_epoch_end(self):
        """PL 2.x replacement for removed `validation_epoch_end`."""
        val_step_outputs = self._val_step_outputs
        self._val_step_outputs = []
        if not val_step_outputs:
            return
        val_epoch_metrics = average_over_batch_metrics(val_step_outputs)
        if self.trainer is not None and self.trainer.is_global_zero:
            pretty_print(self.current_epoch, val_epoch_metrics, prefix="val")
        val_epoch_metrics.update({"epoch": self.current_epoch})
        for k, v in val_epoch_metrics.items():
            self.log(k, v, sync_dist=True)

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        """PL 2.x signature (the `optimizer_idx` argument was removed)."""
        if not self.clip_grad:
            return

        # Allow gradient norm to be 150% + 1.5 * stdev of the recent history.
        max_grad_norm = 2.5 * self.gradnorm_queue.mean() + 3 * self.gradnorm_queue.std()

        # Get current grad_norm
        params = [p for g in optimizer.param_groups for p in g["params"]]
        grad_norm = utils.get_grad_norm(params)

        # Lightning will handle the gradient clipping
        self.clip_gradients(
            optimizer, gradient_clip_val=max_grad_norm, gradient_clip_algorithm="norm"
        )

        if float(grad_norm) > max_grad_norm:
            self.gradnorm_queue.add(float(max_grad_norm))
        else:
            self.gradnorm_queue.add(float(grad_norm))

        if float(grad_norm) > max_grad_norm:
            print(
                f"Clipped gradient with value {grad_norm:.1f} "
                f"while allowed {max_grad_norm:.1f}"
            )
