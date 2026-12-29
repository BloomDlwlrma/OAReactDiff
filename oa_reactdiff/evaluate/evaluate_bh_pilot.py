"""Stochastic inpainting evaluation CLI for ``bh-pilot`` (OAReactDiff).

Evaluates a trained checkpoint on the held-out ``bh_rtp.v1`` test split (the locked
``250`` test TS seeds across 11 ligands) by fixing reactant + product fragments and
inpainting the transition-state fragment (``frag_fixed=[0, 2]``).

For every sampled TS structure it reports:

* **1:1 Kabsch RMSD** (no atom-permutation search, proper rotation) overall and per
  ``ts_class``, plus a reaction-core RMSD restricted to ``reactive_mask`` atoms.
* **Metal-aware chemistry gates** (:mod:`oa_reactdiff.evaluate.bh_chemistry_gates`):
  Pd coordination sphere, Pd clash, minimum interatomic clash, reactive-core distance
  window, and ``dative_edges_json`` geometry -- replacing the organic-only
  ``bond_analyze.py`` / ``xyz2mol.py`` checks.

Outputs (all under ``--output-directory``, which is gitignored)::

    <out>/
      samples/<split>/<reaction_id>/sample_<k>_ts.xyz   # raw sampled XYZ (gitignored)
      samples/.../sample_<k>_fixed_ts.xyz               # fixed reference TS XYZ
      summary.json            # structured loss / RMSD / gates summary + sha256 manifest
      per_reaction.jsonl      # one row per reaction/sample
      summary_table.csv       # flat metrics table for PRs
      summary_table.md        # markdown table for PRs
      sha256_manifest.json    # sha256 of every generated artifact

Promotion helper (:func:`promote_checkpoint`) copies a winning checkpoint + resolved
config into the gitignored native inference layout
``model_path/oareactdiff_bh_pilot/`` (``checkpoint.ckpt`` + ``config.json``), where
``oa_reactdiff.evaluate.evaluate_bh_pilot`` and ``demo.py``-style loaders find it.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from oa_reactdiff.analyze.rmsd import kabsch_rmsd_same_order
from oa_reactdiff.dataset.bh_rtp import (
    BH_TS_CLASSES,
    ProcessedBHReaction,
    sha256_file,
)
from oa_reactdiff.dataset.elements import BH_C2A
from oa_reactdiff.diffusion._normalizer import FEATURE_MAPPING
from oa_reactdiff.evaluate.bh_chemistry_gates import (
    evaluate_geometry_gates,
    summarize_gate_rows,
)
from oa_reactdiff.evaluate.utils import set_new_schedule
from oa_reactdiff.trainer.bh_pilot_config import load_config
from oa_reactdiff.trainer.pl_trainer import DDPMModule

DEFAULT_OUTPUT_DIRECTORY = "results/bh_pilot_eval"
DEFAULT_PROMOTE_DIRECTORY = "model_path/oareactdiff_bh_pilot"
# Gitignored directory that holds generated evaluation artifacts.
GITIGNORED_OUTPUT_ROOT = "results/bh_pilot_eval"


def _write_xyz(path: Path, coords: np.ndarray, atomic_numbers: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"{len(coords)}\n\n")
        for (x, y, z), znum in zip(coords, atomic_numbers):
            sym = BH_C2A.get(int(znum), f"X{int(znum)}")
            f.write(f"{sym} {x:.6f} {y:.6f} {z:.6f}\n")


def _extract_fragment_arrays(
    representations: List[Dict[str, torch.Tensor]],
    fragment_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(coords (N,3), atomic_numbers_from_charge_or_onehot)`` for one sample."""
    # One-hot columns are the authoritative element identity for BH vocabulary.
    one_hot = representations[fragment_idx]["one_hot"].detach().cpu().numpy()
    atomic_numbers = one_hot.argmax(axis=1)
    # Map vocabulary index -> atomic number via BH_ATOM_MAPPING inverse.
    from oa_reactdiff.dataset.elements import BH_ATOMIC_NUMBERS

    z = np.asarray([BH_ATOMIC_NUMBERS[int(i)] for i in atomic_numbers], dtype=np.int64)
    pos = representations[fragment_idx]["pos"].detach().cpu().numpy().astype(np.float64)
    return pos, z


def _split_by_sizes(array: np.ndarray, sizes: np.ndarray) -> List[np.ndarray]:
    return list(np.split(array, np.cumsum(sizes)[:-1]))


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def build_eval_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="bh-pilot stochastic inpainting evaluation")
    parser.add_argument("--checkpoint", required=True, type=str, help="checkpoint .ckpt path")
    parser.add_argument(
        "--config",
        default=None,
        type=str,
        help="bh_pilot YAML/JSON config used to rebuild the module (optional if hparams suffice)",
    )
    parser.add_argument("--data-directory", default="data/bh_pilot_rtp_v1", type=str)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--split-layout", default="auto", type=str)
    parser.add_argument("--charge-mode", default=None, type=str)
    parser.add_argument("--graph-mode", default=None, type=str)
    parser.add_argument("--intra-cutoff-angstrom", default=None, type=float)
    parser.add_argument("--diffusion-steps", default=150, type=int)
    parser.add_argument("--resamplings", default=1, type=int)
    parser.add_argument("--jump-length", default=None, type=int)
    parser.add_argument("--num-samples", default=1, type=int, help="samples per reaction (shots)")
    parser.add_argument("--max-reactions", default=-1, type=int)
    parser.add_argument("--batch-size", default=1, type=int, help="batch size for loss + sampling")
    parser.add_argument("--loss-stride", default=1, type=int, help="evaluate val-totloss every Nth test sample")
    parser.add_argument("--skip-loss", action="store_true", help="skip val-totloss computation")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--device", default="auto", type=str)
    parser.add_argument(
        "--output-directory", default=DEFAULT_OUTPUT_DIRECTORY, type=str,
        help="gitignored output dir for raw XYZ, summary JSON/CSV/MD, sha256 manifest",
    )
    parser.add_argument("--write-xyz", action="store_true", default=True)
    parser.add_argument("--no-write-xyz", dest="write_xyz", action="store_false")
    return parser


def _load_model(
    checkpoint_path: str,
    config_path: Optional[str],
    args: argparse.Namespace,
    device: torch.device,
) -> Tuple[DDPMModule, Any]:
    """Load the checkpoint; legacy PL 1.8 ckpts use weights_only=False."""
    cfg = load_config(config_path) if config_path else None
    if cfg is not None:
        from oa_reactdiff.trainer.train_bh_pilot import _build_ddpm_module

        module = _build_ddpm_module(cfg)
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        module.load_state_dict(ckpt["state_dict"], strict=True)
        charge_mode = cfg.data.charge_mode
        graph_mode = cfg.data.graph_mode
        intra_cutoff = cfg.data.intra_cutoff_angstrom
    else:
        module = DDPMModule.load_from_checkpoint(
            checkpoint_path=checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        # Default from the checkpoint's own hparams (the trained charge_mode /
        # graph_mode / intra cutoff) before falling back; explicit CLI flags still
        # override below.
        hparams = getattr(module, "hparams", None)
        training_hparams = {}
        if hparams is not None:
            training_hparams = hparams.get("training_config", {}) or {}
        charge_mode = (
            args.charge_mode
            or training_hparams.get("charge_mode")
            or "drop"
        )
        graph_mode = (
            args.graph_mode
            or (hparams.get("graph_mode") if hparams is not None else None)
            or training_hparams.get("graph_mode")
            or getattr(module.ddpm, "graph_mode", None)
            or "dense"
        )
        intra_cutoff = (
            args.intra_cutoff_angstrom
            if args.intra_cutoff_angstrom is not None
            else (
                (hparams.get("intra_cutoff_angstrom") if hparams is not None else None)
                or training_hparams.get("intra_cutoff_angstrom")
                or getattr(module.ddpm, "intra_cutoff_angstrom", None)
                or 10.0
            )
        )
    if args.charge_mode:
        charge_mode = args.charge_mode
    if args.graph_mode:
        graph_mode = args.graph_mode
    if args.intra_cutoff_angstrom is not None:
        intra_cutoff = args.intra_cutoff_angstrom
    module.ddpm.graph_mode = graph_mode
    module.ddpm.intra_cutoff_angstrom = float(intra_cutoff)
    module = set_new_schedule(
        module, timesteps=args.diffusion_steps, device=device,
        noise_schedule="polynomial_2",
    )
    module.eval()
    return module, (charge_mode, graph_mode, float(intra_cutoff))


def generate_ts_inpaintions(
    module: DDPMModule,
    dataset: ProcessedBHReaction,
    indices: Sequence[int],
    diffusion_steps: int,
    resamplings: int,
    jump_length: int,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> List[Dict[str, Any]]:
    """Run RePaint inpainting fixing R and P and sampling TS for each reaction."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    results: List[Dict[str, Any]] = []
    for local_i in indices:
        sample = dataset[local_i]
        batch = [sample]
        representations, conditions = ProcessedBHReaction.collate_fn(batch)
        # Move collated inputs to the model device (dataset tensors live on CPU).
        xh_fixed = [
            torch.cat([repre[ft] for ft in FEATURE_MAPPING], dim=1).to(device)
            for repre in representations
        ]
        fragments_nodes = [repre["size"].to(device) for repre in representations]
        conditions = conditions.to(device)
        record = dataset.records[local_i]
        # Reference TS structure (atom-mapped, Kabsch frame).
        ref_ts_pos, ref_ts_z = _extract_fragment_arrays(representations, 1)
        reactive_mask = record.reactive_mask
        dative_edges = record.dative_edges
        for shot in range(num_samples):
            with torch.no_grad():
                out_samples, _ = module.ddpm.inpaint(
                    n_samples=1,
                    fragments_nodes=fragments_nodes,
                    conditions=conditions,
                    return_frames=1,
                    resamplings=resamplings,
                    jump_length=jump_length,
                    timesteps=diffusion_steps,
                    xh_fixed=[x.clone() for x in xh_fixed],
                    frag_fixed=[0, 2],
                )
            gen_ts_pos = out_samples[0][1][:, :3].detach().cpu().numpy().astype(np.float64)
            # Kabsch RMSD (1:1, no permutation search) overall + reactive core.
            rmsd = kabsch_rmsd_same_order(gen_ts_pos, ref_ts_pos)
            if any(reactive_mask):
                mask = np.asarray(reactive_mask, dtype=bool)
                core_rmsd = kabsch_rmsd_same_order(gen_ts_pos[mask], ref_ts_pos[mask])
            else:
                core_rmsd = None
            gates = evaluate_geometry_gates(
                gen_ts_pos,
                ref_ts_z,
                reactive_mask=reactive_mask,
                dative_edges=dative_edges,
                active_bond_pairs=record.active_bond_pairs,
            )
            results.append(
                {
                    "reaction_id": record.reaction_id,
                    "ts_class": record.ts_class,
                    "ts_class_id": record.ts_class_id,
                    "endpoint_tier": record.endpoint_tier,
                    "is_double_ended_complete": record.is_double_ended_complete,
                    "shot": shot,
                    "rmsd": rmsd,
                    "reactive_core_rmsd": core_rmsd,
                    "gates": gates.to_dict(),
                    "generated_ts_pos": gen_ts_pos,
                    "reference_ts_pos": ref_ts_pos,
                    "atomic_numbers": ref_ts_z,
                    "_reactive_mask": reactive_mask,
                }
            )
    return results


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    def _stats(values: List[float]) -> Dict[str, float]:
        vals = [float(v) for v in values if v is not None]
        if not vals:
            return {"mean": None, "median": None, "std": None, "n": 0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": float(arr.mean()),
            "median": float(np.median(arr)),
            "std": float(arr.std()),
            "n": int(arr.size),
        }

    overall = _stats([r["rmsd"] for r in results])
    core = _stats([r["reactive_core_rmsd"] for r in results if r["reactive_core_rmsd"] is not None])
    per_class: Dict[str, Any] = {}
    for cls in BH_TS_CLASSES:
        rows = [r for r in results if r["ts_class"] == cls]
        if rows:
            per_class[cls] = {
                "rmsd": _stats([r["rmsd"] for r in rows]),
                "reactive_core_rmsd": _stats(
                    [r["reactive_core_rmsd"] for r in rows if r["reactive_core_rmsd"] is not None]
                ),
                "gates": summarize_gate_rows([r["gates"] for r in rows]),
            }
    gate_summary = summarize_gate_rows([r["gates"] for r in results])
    return {
        "n_samples": len(results),
        "n_reactions": len({r["reaction_id"] for r in results}),
        "rmsd": overall,
        "reactive_core_rmsd": core,
        "per_ts_class": per_class,
        "gates": gate_summary,
    }


def write_outputs(
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    output_directory: Path,
    write_xyz: bool = True,
) -> Dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    sample_root = output_directory / "samples"
    rows_for_files: List[Dict[str, Any]] = []
    for r in results:
        row = {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
        if write_xyz:
            sub = sample_root / r["reaction_id"]
            gen_path = sub / f"sample_{r['shot']}_ts.xyz"
            ref_path = sub / f"sample_{r['shot']}_fixed_ts.xyz"
            _write_xyz(gen_path, r["generated_ts_pos"], r["atomic_numbers"])
            _write_xyz(ref_path, r["reference_ts_pos"], r["atomic_numbers"])
            row["generated_xyz"] = str(gen_path)
            row["reference_xyz"] = str(ref_path)
        rows_for_files.append(_json_safe(row))

    per_reaction_path = output_directory / "per_reaction.jsonl"
    with open(per_reaction_path, "w", encoding="utf-8") as f:
        for row in rows_for_files:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    # CSV table (flat summary rows per reaction/sample).
    csv_path = output_directory / "summary_table.csv"
    fieldnames = [
        "reaction_id", "ts_class", "shot", "rmsd", "reactive_core_rmsd",
        "gates_passed", "pd_coordination_pass", "clash_pass", "reactive_core_pass",
        "dative_pass", "generated_xyz",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            g = r["gates"]
            writer.writerow(
                {
                    "reaction_id": r["reaction_id"],
                    "ts_class": r["ts_class"],
                    "shot": r["shot"],
                    "rmsd": r["rmsd"],
                    "reactive_core_rmsd": r["reactive_core_rmsd"],
                    "gates_passed": g["passed"],
                    "pd_coordination_pass": g["pd_coordination_pass"],
                    "clash_pass": g["clash_pass"],
                    "reactive_core_pass": g["reactive_core_pass"],
                    "dative_pass": g["dative_pass"],
                    "generated_xyz": next(
                        (row.get("generated_xyz") for row in rows_for_files
                         if row["reaction_id"] == r["reaction_id"] and row["shot"] == r["shot"]),
                        "",
                    ),
                }
            )

    # Markdown summary table.
    md_path = output_directory / "summary_table.md"
    lines = [
        "# bh-pilot evaluation summary",
        "",
        f"- Reactions: {summary['n_reactions']}",
        f"- Samples: {summary['n_samples']}",
        f"- Overall 1:1 Kabsch RMSD mean/median/std: "
        f"{summary['rmsd']['mean']:.4f} / {summary['rmsd']['median']:.4f} / {summary['rmsd']['std']:.4f}",
        f"- Reactive-core RMSD mean: {summary['reactive_core_rmsd']['mean']}",
        f"- Gate pass rate: {summary['gates'].get('pass_rate')}",
        "",
        "| TS class | n | RMSD mean | RMSD median | Pd coord pass | Clash pass |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cls, block in summary.get("per_ts_class", {}).items():
        lines.append(
            f"| {cls} | {block['rmsd']['n']} | {block['rmsd']['mean']:.4f} | "
            f"{block['rmsd']['median']:.4f} | "
            f"{block['gates'].get('pd_coordination_pass_rate'):.3f} | "
            f"{block['gates'].get('clash_pass_rate'):.3f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # sha256 manifest over every produced artifact.
    manifest: Dict[str, str] = {}
    for path in sorted(output_directory.rglob("*")):
        if path.is_file() and path.name != "sha256_manifest.json":
            manifest[str(path.relative_to(output_directory)).replace(os.sep, "/")] = sha256_file(path)
    manifest_path = output_directory / "sha256_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    summary_path = output_directory / "summary.json"
    summary_with_manifest = dict(summary)
    summary_with_manifest["sha256_manifest"] = manifest
    summary_path.write_text(
        json.dumps(_json_safe(summary_with_manifest), indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary_with_manifest


def promote_checkpoint(
    checkpoint_path: str | Path,
    config_path: Optional[str | Path] = None,
    target_directory: str | Path = DEFAULT_PROMOTE_DIRECTORY,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Copy a winning checkpoint + config into the gitignored native inference layout.

    Produces ``<target>/checkpoint.ckpt`` and ``<target>/config.json`` (plus a
    ``manifest.json`` with sha256).  The target directory is gitignored.
    """
    import shutil

    target = Path(target_directory)
    target.mkdir(parents=True, exist_ok=True)
    src = Path(checkpoint_path)
    if not src.is_file():
        raise FileNotFoundError(f"checkpoint not found: {src}")
    dst_ckpt = target / "checkpoint.ckpt"
    shutil.copy2(src, dst_ckpt)
    cfg_payload: Dict[str, Any] = {}
    if config_path is not None:
        cfg_payload = load_config(config_path).to_dict()
        (target / "config.json").write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    if extra_metadata:
        (target / "metrics.json").write_text(
            json.dumps(_json_safe(extra_metadata), indent=2), encoding="utf-8"
        )
    manifest = {
        "checkpoint": {"path": "checkpoint.ckpt", "sha256": sha256_file(dst_ckpt)},
        "config": {"present": bool(cfg_payload)},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_diffusion_loss(
    module: DDPMModule,
    dataset: ProcessedBHReaction,
    indices: Sequence[int],
    batch_size: int = 1,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Compute the full-split ``val-totloss`` (evaluation-mode DDPM loss).

    Uses ``DDPMModule.compute_loss`` in ``eval()`` mode (VLB objective with the
    deterministic t=0 pass), averaged over all batches.  Mirrors the Lightning
    ``val-totloss`` metric logged on the full validation set.
    """
    was_training = module.training
    module.eval()
    losses: List[float] = []
    use_device = device if device is not None else next(module.parameters()).device
    with torch.no_grad():
        for start in range(0, len(indices), max(1, batch_size)):
            chunk = indices[start : start + max(1, batch_size)]
            batch = [dataset[i] for i in chunk]
            representations, conditions = ProcessedBHReaction.collate_fn(batch)
            representations = [
                {
                    k: (v.to(use_device) if torch.is_tensor(v) else v)
                    for k, v in repre.items()
                }
                for repre in representations
            ]
            conditions = conditions.to(use_device)
            nll, _info = module.compute_loss((representations, conditions))
            losses.extend(float(x) for x in nll.detach().cpu().reshape(-1).tolist())
    if was_training:
        module.train()
    if not losses:
        return {"val_totloss": None, "n_batches": 0, "n_samples": 0}
    arr = np.asarray(losses, dtype=np.float64)
    return {
        "val_totloss": float(arr.mean()),
        "val_totloss_std": float(arr.std()),
        "n_batches": int(arr.size),
        "n_samples": int(len(indices)),
        "objective": "eval-mode VLB (l2, t=0 deterministic pass)",
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = build_eval_parser().parse_args(argv)
    if args.jump_length is None:
        args.jump_length = args.resamplings  # r=1 -> jump 1; r=5 -> jump 5
    device = torch.device(
        args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    module, (charge_mode, graph_mode, intra_cutoff) = _load_model(
        args.checkpoint, args.config, args, device
    )
    dataset = ProcessedBHReaction(
        data_dir=args.data_directory,
        split=args.split,
        split_layout=args.split_layout,
        charge_mode=charge_mode,
        center=True,
        strict_sha256=True,
        device="cpu",
    )
    n = len(dataset) if args.max_reactions < 0 else min(len(dataset), args.max_reactions)
    indices = list(range(n))
    start = time.time()
    results = generate_ts_inpaintions(
        module=module,
        dataset=dataset,
        indices=indices,
        diffusion_steps=args.diffusion_steps,
        resamplings=args.resamplings,
        jump_length=args.jump_length,
        num_samples=args.num_samples,
        seed=args.seed,
        device=device,
    )
    # Strip large arrays before aggregation/output JSON (XYZ written separately).
    summary = aggregate_results(results)
    loss_summary = None
    if not getattr(args, "skip_loss", False):
        loss_indices = list(range(0, len(dataset), max(1, args.loss_stride)))
        loss_summary = evaluate_diffusion_loss(
            module, dataset, loss_indices, batch_size=args.batch_size, device=device
        )
    summary.update(
        {
            "checkpoint": args.checkpoint,
            "split": args.split,
            "diffusion_steps": args.diffusion_steps,
            "resamplings": args.resamplings,
            "jump_length": args.jump_length,
            "num_samples": args.num_samples,
            "charge_mode": charge_mode,
            "graph_mode": graph_mode,
            "intra_cutoff_angstrom": intra_cutoff,
            "loss": loss_summary,
            "wall_time_seconds": round(time.time() - start, 3),
        }
    )
    output_directory = Path(args.output_directory)
    write_outputs(results, summary, output_directory, write_xyz=args.write_xyz)
    # Print compact JSON to stdout.
    printable = {k: v for k, v in summary.items() if k != "sha256_manifest"}
    print(json.dumps(_json_safe(printable), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
