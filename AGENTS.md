# AGENTS.md

Agent guide for `BloomDlwlrma/OAReactDiff` — a fork of the upstream `chenruduan/OAReactDiff` project: an object-aware SE(3)-equivariant diffusion model that jointly generates reactant, transition-state (TS), and product 3D structures for elementary chemical reactions.

## Scope and repository posture

- **Fork, not upstream.** Remote `origin` is `BloomDlwlrma/OAReactDiff`. The GitHub parent is `chenruduan/OAReactDiff`. Every `gh` command must pass `--repo BloomDlwlrma/OAReactDiff`; never open issues or PRs against the upstream repository unless explicitly asked.
- **`main` is upstream.** Do not commit directly to `main`; keep it a clean mirror of the upstream release.
- **`dev` is the integration branch** (an unmodified snapshot of `main` when created). Feature work branches off `main` or `dev` and merges back into `dev`.
- **`feat/bh-pilot` is the baseline research/integration branch** for the Buchwald–Hartwig pilot. It carries the agent-skill docs and is where the pilot work lands.
- **No PRs from automation** unless a ticket explicitly asks for one.

## Core methodology (upstream OA-ReactDiff)

- **Object-wise SE(3) symmetry.** A reaction is three objects — reactant, TS, and product — each carrying `pos` and atom features `h`. The diffusion/equivariance machinery enforces an *object-wise* SE(3) symmetry (each object can be transformed independently) rather than system-wise SE(3).
- **LEFTNet backbone.** The default denoising score model is `LEFTNet` (`oa_reactdiff/model/leftnet.py`), built from vector/scalar blocks in `oa_reactdiff/model/block.py`; an `EGNN` implementation also exists (`oa_reactdiff/model/egnn.py`). Both live behind `DDPMModule` in `oa_reactdiff/trainer/pl_trainer.py`.
- **Diffusion core.** `oa_reactdiff/diffusion/en_diffusion.py` implements the equivariant diffusion process over `pos` and `h`; `_schedule.py` provides noise schedules (`polynomial_2` is the default in the demo), `_normalizer.py` the feature normalization, and `_node_dist.py` the node prior.
- **Dataset: Transition1x.** `oa_reactdiff/dataset/transition1x.py` (`ProcessedTS1x`) reads preprocessed Transition1x pickles shipped in `oa_reactdiff/data/transition1x/`; `qm9.py` provides molecule-only datasets for sanity checks.
- **Evaluation.** `oa_reactdiff/evaluate/` contains scripts for RMSD vs. energy-difference, TS generation quality, and confidence sampling; `oa_reactdiff/analyze/` holds geometry-optimization and RMSD helpers.

## Execution split and hardware

- **Local**: pure-Python checks, docs edits, and small unit tests. This checkout lives on a single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31) when running anything that touches the GPU.
- **Training / large sampling**: intended for a single GPU with PyTorch 1.12.1 and a PyG stack (see `env.yaml`). Ask for HITL approval before launching long training or generation runs.
- **Integrity**: never commit this fork's local artifacts — checkpoints (`*.ckpt`), datasets, `wandb/` logs, or environment dumps. The upstream repo uses Git LFS for `*.ckpt` (see `.gitattributes`).

## Repository conventions

- **Python**: >= 3.10 (see `pyproject.toml`), setuptools build with `versioningit`; `setup.cfg` pins a 119-column flake8/yapf limit. Install editable with `pip install -e .`; run `pytest oa_reactdiff/tests/`.
- **Code style**: keep comments/docstrings in the style of the file being edited; the upstream code is a mix of English and Chinese comments and docstrings.
- **Absolute paths in upstream scripts**: several evaluation/training scripts hard-code a remote absolute path prefix for their checkpoints (e.g. a training-checkpoint directory). Never copy those paths into new files, docs, or issues — describe them as upstream, machine-specific defaults and use repo-relative paths instead.
- **Privacy**: no personal usernames, internal hostnames, or absolute local/home paths in commits, markdown, or GitHub comments. Describe environments generically (`single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31)`).
- **Size limit**: never commit files larger than 100 MiB or binary checkpoints. Check `git ls-tree -r -l` before staging large data.

## Agent skills

### Issue tracker

GitHub Issues on `BloomDlwlrma/OAReactDiff` via the `gh` CLI (fork: always pass `--repo BloomDlwlrma/OAReactDiff`; PRs as a request surface: no). See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` + `docs/adr/` at repo root). See `docs/agents/domain.md`.
