"""Single-source configuration for the ``bh-pilot`` two-arm training/evaluation pipeline.

Every default lives here exactly once; the YAML configs under ``configs/bh_pilot/``
only override keys that differ per arm.  All paths are repo-relative (never absolute
local/home paths).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from oa_reactdiff.dataset.elements import (
    BH_NODE_NFS,
    DEFAULT_CHARGE_MODE,
)
from oa_reactdiff.utils._graph_tools import (
    DEFAULT_INTRA_CUTOFF_ANGSTROM,
    GRAPH_MODE_DENSE,
)


@dataclass
class ModelConfig:
    architecture: str = "leftnet"
    cutoff_angstrom: float = 10.0
    num_layers: int = 6
    hidden_channels: int = 196
    num_radial: int = 96
    in_hidden_channels: int = 8
    reflect_equivariant: bool = True
    legacy: bool = True
    update: bool = True
    pos_require_grad: bool = False
    pos_grad: bool = False
    single_layer_output: bool = True
    object_aware: bool = True
    # Transfer-time scale stabilizers (post-RCA Arm B NaN fix).  None is the
    # exact identity: Arm C / Transition1x stay untouched.  Arm B sets
    # deg_norm_ref=12.0 and pos_prjt_max_radius=3.0 (see arm_b_pretrained_transfer.yaml).
    deg_norm_ref: Optional[float] = None
    pos_prjt_max_radius: Optional[float] = None


@dataclass
class DataConfig:
    data_directory: str = "data/bh_pilot_rtp_v1"
    split_layout: str = "auto"
    charge_mode: str = DEFAULT_CHARGE_MODE
    graph_mode: str = GRAPH_MODE_DENSE
    intra_cutoff_angstrom: float = DEFAULT_INTRA_CUTOFF_ANGSTROM
    condition_nf: int = 1
    pos_only: bool = True
    fragment_names: List[str] = field(default_factory=lambda: ["R", "TS", "P"])
    node_nfs: List[int] = field(default_factory=lambda: list(BH_NODE_NFS))
    noise_schedule: str = "cosine"
    timesteps: int = 5000
    sampling_timesteps: int = 150
    precision: float = 1e-5


@dataclass
class OptimizerConfig:
    learning_rate: float = 2.5e-4
    betas: List[float] = field(default_factory=lambda: [0.9, 0.999])
    weight_decay: float = 0.0
    amsgrad: bool = True


@dataclass
class TrainingConfig:
    arm: str = "compact_sparse_scratch"  # or "pretrained_transfer"
    max_epochs: int = 2000
    # Resumable chunked training (owner policy: 200-epoch ceiling in chunks of
    # min(50 epochs, 12h) with a convergence check between chunks).  Both default
    # to None, which leaves the audited single-run behavior unchanged.
    resume_from_checkpoint: Optional[str] = None
    max_time: Optional[str] = None  # Lightning wall-clock cap, e.g. "00:12:00:00" (12h)
    batch_size: int = 1
    num_workers: int = 0
    gradient_clip: bool = True
    gradient_clip_value: Optional[float] = None
    accumulate_grad_batches: int = 4
    limit_train_batches: float = 1.0
    limit_val_batches: float = 1.0
    ema_decay: float = 0.999
    use_ema: bool = True
    lr_schedule_type: Optional[str] = None  # None | "cos" | "step" | "plateau"
    lr_schedule_config: Dict[str, Any] = field(default_factory=dict)
    precision: str = "32-true"
    seed: int = 42
    eval_epochs: int = 0
    eval_inplaint_during_training: bool = False
    # Arm B specific
    pretrained_checkpoint_path: Optional[str] = None
    encoder_warmup_epochs: int = 0
    encoders_learning_rate_multiplier: float = 10.0
    backbone_learning_rate_multiplier: float = 1.0
    # Arm C compact architecture is expressed via the model section overrides
    output_directory: str = "model_path/oareactdiff_bh_pilot_runs"
    # Checkpoint/log retention (see SF6): keep only the best few checkpoints per
    # run, stop early well before max_epochs, and keep Lightning logs out of the
    # repo root.
    save_top_k: int = 3
    early_stopping_patience: int = 200
    log_every_n_steps: int = 1
    lightning_log_directory: str = "lightning_logs"

    @property
    def is_transfer_arm(self) -> bool:
        return self.arm == "pretrained_transfer"


@dataclass
class BhPilotConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BhPilotConfig":
        raw = dict(raw or {})
        unknown = set(raw) - {"model", "data", "optimizer", "training"}
        if unknown:
            raise ValueError(f"Unknown top-level config sections: {sorted(unknown)}")
        # `(raw.get(section) or {})` treats explicit `section: null` as an empty
        # section; the previous `raw.pop(section, None)` form raised TypeError on
        # the null sections emitted by `to_yaml_text()`/`asdict`.
        model = ModelConfig(**(raw.get("model") or {}))
        data = DataConfig(**(raw.get("data") or {}))
        optimizer = OptimizerConfig(**(raw.get("optimizer") or {}))
        training = TrainingConfig(**(raw.get("training") or {}))
        return cls(model=model, data=data, optimizer=optimizer, training=training)

    @classmethod
    def from_file(cls, path: str | Path) -> "BhPilotConfig":
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            try:
                import yaml
            except ImportError as exc:  # pragma: no cover
                raise ImportError("PyYAML is required to load YAML configs") from exc
            raw = yaml.safe_load(text) or {}
        else:
            raw = json.loads(text)
        return cls.from_dict(raw)

    def to_yaml_text(self) -> str:
        def _clean(obj):
            if isinstance(obj, dict):
                return {k: _clean(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_clean(v) for v in obj]
            return obj

        data = _clean(self.to_dict())
        try:
            import yaml

            return yaml.safe_dump(data, sort_keys=False)
        except ImportError:  # pragma: no cover
            return json.dumps(data, indent=2)


def load_config(path: Optional[str | Path] = None) -> BhPilotConfig:
    if path is None:
        return BhPilotConfig()
    return BhPilotConfig.from_file(path)
