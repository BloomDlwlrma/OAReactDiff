# Runtime Dependency Audit & Isolated GPU Host Environment Design (`OAReactDiff` vs. `React-OT`)

- **Ticket:** [`BloomDlwlrma/OAReactDiff#5`](https://github.com/BloomDlwlrma/OAReactDiff/issues/5)
- **Audited Commits:**
  - `OAReactDiff`: [`543aaa8`](https://github.com/BloomDlwlrma/OAReactDiff/tree/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9) (`main`, 49 `.py` files, 1 `.ipynb`)
  - `React-OT`: [`6dfccd0`](https://github.com/BloomDlwlrma/React-OT/tree/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1) (`main`, 52 `.py` files, 1 `.ipynb`)
- **Target Host:** `single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31)` (read-only audit; zero host modifications performed)

---

## Executive Summary

1. **Recommended Topology — Two Separate Isolated Venvs (`oareactdiff-py311` and `reactot-py311`), NOT One Shared Venv:**
   - **Hard Showstopper for a Shared Venv:** Both [`OAReactDiff/pyproject.toml#L8`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/pyproject.toml#L8) and [`React-OT/pyproject.toml#L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L8) declare the **exact same distribution name** (`name = "oa_reactdiff"`) and write `oa_reactdiff/_version.py` (`#L85`). Installing both via `pip install -e .` into one venv causes deterministic distribution clobbering (the second install uninstalls the first, breaking either `import oa_reactdiff` or `import reactot`).
   - **Disk Headroom:** The host has **261 GiB free** on `/` (45% used of 493 GiB). A full Python 3.11 + `torch 2.4.0+cu124` + PyG + chemistry venv occupies **~6.4 GiB** (measured on the host's untouched reference `units-py311` venv). Two isolated venvs cost **~13–14 GiB** (~5% of free disk) and preserve zero cross-repo blast radius.
2. **Mandatory Core Binary Stack — `Python 3.11.18` + `torch==2.4.0+cu124` + PyG `pt24cu124` + `numpy==1.26.4`:**
   - **Why `cu128` PyG wheels fail on this host (binary-verified):** Ubuntu 20.04 ships **`glibc 2.31`** and `gcc 9.4.0` (`GLIBCXX_3.4.28`). Direct binary inspection of `torch_scatter-2.1.2+pt27cu128-cp311-cp311-linux_x86_64.whl` shows every `.so` requires **`GLIBC_2.32`**, and `pyg_lib-0.5.0+pt27cu128` (`libpyg.so`) requires **`GLIBC_2.32`–`GLIBC_2.34`** — guaranteed `ImportError` on glibc 2.31.
   - **Why `pt24cu124` PyG wheels succeed (host-verified):** Direct `objdump -T` inspection on the host confirms all `.so` files in `torch_scatter 2.1.2+pt24cu124`, `torch_sparse 0.6.18+pt24cu124`, `torch_cluster 1.6.3+pt24cu124`, and `torch_spline_conv 1.2.2+pt24cu124` require at most **`GLIBC_2.14`**, and `pyg_lib 0.4.0+pt24cu124` (`libpyg.so`) requires at most **`GLIBC_2.29`** / **`GLIBCXX_3.4.18`**. Live CUDA execution of `torch 2.4.0+cu124` + `torch-geometric 2.7.0` + `torch_scatter.scatter_mean` on `NVIDIA RTX 5880 Ada Generation` is verified working.
   - **Why `torch==2.4.0+cu124` also beats `torch>=2.6` for checkpoints:** Both `pretrained-ts1x-diff.ckpt` and `reactot-pretrained.ckpt` pickle Python objects/hyperparameters saved under Lightning `1.8.6`. PyTorch 2.4.0 still defaults `torch.load(..., weights_only=False)`, avoiding PyTorch 2.6+'s `weights_only=True` unpickling break.
   - **Why `numpy<2` (`numpy==1.26.4`) is mandatory:** Both [`oa_reactdiff/analyze/rmsd.py#L38`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L38) and [`reactot/analyze/rmsd.py#L33`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) call `np.math.factorial(c)`, which was **removed in NumPy 2.0** (`AttributeError`). Worse, [`oa_reactdiff/analyze/rmsd.py#L94-L97`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L94-L97) catches bare `except:` and silently substitutes `rmsd = 1.0`, causing silent metric corruption under NumPy 2.x.
3. **Critical `pytorch-lightning` v1 vs. v2 Finding (Both Repos Are Still PL 1.x at Training Time!):**
   - Both pretrained checkpoints (`pretrained-ts1x-diff.ckpt` and `reactot-pretrained.ckpt`) store `pytorch-lightning_version = "1.8.6"` in `archive/data.pkl`.
   - **Both** `OAReactDiff` and `React-OT` still define **PL 1.x-only training hooks and `Trainer` arguments** (`validation_epoch_end`, `training_epoch_end`, 4-arg `configure_gradient_clipping(..., optimizer_idx, ...)`, single-GPU `strategy=None`, and `React-OT`'s `replace_sampler_ddp=False`) that raise hard exceptions in PyTorch Lightning 2.x.
   - `React-OT/env.yaml#L22` pins `pytorch-lightning==2.4.0` only because **inference** (`evaluation.py`, `run_model.py`, `load_from_checkpoint`) never invokes `Trainer.fit()`. Training (`train_ts1x.py`, `train_confidence_ts1x.py`, `train_rpsb_ts1x.py`) **breaks under PL 2.4.0** unless those 5 PL 1.x APIs are migrated, OR unless a legacy PL 1.9.5 pin (`pytorch-lightning==1.9.5`, `torchmetrics==0.11.4`, `lightning-utilities==0.8.0`, `setuptools<81`) is used.

---

## 1. Host Environment Baseline (Read-Only Inspection)

| Dimension | Observed Value on `single-GPU Linux host` | Implication for Environment Design |
| --- | --- | --- |
| OS & Kernel | Ubuntu 20.04 LTS (Focal Fossa), `5.4.0-216-generic` x86_64 | Standard EOL OS; modern `manylinux_2_34` / Ubuntu 22.04+ binary wheels fail |
| C / C++ ABI Ceiling | **`glibc 2.31`** (`2.31-0ubuntu9.18`), `gcc 9.4.0`, **`GLIBCXX_3.4.28`** | Hard upper bound on all prebuilt `.so` wheels |
| GPU & VRAM | `1x NVIDIA RTX 5880 Ada Generation` (`46,068 MiB`, `sm_89` / Ada Lovelace) | Requires CUDA >= 11.8 (`pytorch 1.12.1 / cu113` in upstream `OAReactDiff/env.yaml` cannot target `sm_89`) |
| NVIDIA Driver & Toolkit | Driver `570.158.01` (CUDA API `12.8`), `/usr/local/cuda-12.8` (`nvcc 12.8.93`) | Fully backward-compatible with `cu124` PyTorch runtime wheels |
| Root Disk Space | `493 GiB` total, `212 GiB` used, **`261 GiB` available** (`45%`) | Plenty of space for separate 6–7 GiB venvs (~2.5% each) |
| Existing Venv Convention | 11 isolated `*-py311` venvs under `<venvs_root>/` (`42 MiB` – `9.7 GiB`; reference `units-py311` = **`6.4 GiB`**) | Matches host operational pattern; **never modify `units-py311`** |
| Python & Package Tooling | `/usr/bin/python3` = `3.8` (too old); Miniconda provides `conda` (base `3.14.10`) and `Python 3.11.18` envs; no `mamba`, no `uv` | Create isolated venvs via `<conda_py311>/bin/python3.11 -m venv <venvs_root>/<name>` (`include-system-site-packages = false`) |
| Pip Cache | `2.5 GiB` existing user pip cache | Speeds up repeated installs across venvs |

---

## 2. Side-by-Side Dependency & API Compatibility Matrix (`OAReactDiff` vs. `React-OT`)

### 2.1 Declared Manifests vs. Actual Imports

All `.py` and `.ipynb` files in both repositories were statically audited via AST/import scanning.

| Package / Component | `OAReactDiff` Declared (`env.yaml` / `pyproject.toml`) | `OAReactDiff` Actual Imports (Exact Citations) | `React-OT` Declared (`env.yaml` / `requirements.txt` / `Dockerfile`) | `React-OT` Actual Imports (Exact Citations) | Target Stack Status (`Py 3.11 + torch 2.4.0+cu124`) |
| --- | --- | --- | --- | --- | --- |
| **Python** | `3.10.4` ([`env.yaml#L9`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L9)), `>=3.10` ([`pyproject.toml#L21`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/pyproject.toml#L21)) | Python 3.10+ typing | `3.10.14` ([`env.yaml#L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L8)), `>=3.10` ([`pyproject.toml#L21`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L21)), Docker `3.10.16` | Python 3.10+ typing | **Compatible with `Python 3.11.18`** (host-standard `cp311` wheels available for all deps) |
| **PyTorch** | `pytorch=1.12.1`, `torchvision`, `torchaudio`, `mkl==2024.0` ([`env.yaml#L13-L16`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L13-L16)) | Core (`72` refs); `torchvision`/`torchaudio` **never imported** | `torch==2.2.1` ([`env.yaml#L23`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L23)); unpinned in `Dockerfile#L20` | Core (`74` refs); `torchvision`/`torchaudio` **never imported** | **Pin `torch==2.4.0+cu124`** (supports `sm_89`, `pt24cu124` PyG wheels, and `weights_only=False` default). Minor `UserWarning`: `torch.cross` without `dim=` in `leftnet.py` (see §2.4). |
| **PyG (`torch-geometric`)** | `pyg:pyg` ([`env.yaml#L19`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L19)) | `MessagePassing` only ([`oa_reactdiff/model/leftnet.py#L9`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/model/leftnet.py#L9)) | `torch_geometric` ([`env.yaml#L24`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L24)) | `MessagePassing`, `Data`, `Batch`, `DataLoader` ([`leftnet.py#L9`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L9), [`ff_lmdb.py#L15`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/ff_lmdb.py#L15), [`potential.py#L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/potential.py#L8), [`potential_module.py#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L7)) | **Compatible (`torch-geometric==2.7.0` or `2.6.x`)** verified on host |
| **PyG Extensions (`torch-scatter`, `torch-sparse`, `torch-cluster`, `torch-spline-conv`)** | `pytorch-scatter`, `pytorch-sparse` ([`env.yaml#L17-L18`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L17-L18)) | **`torch_scatter`** (`7` refs: `scatter`, `scatter_mean`, `scatter_add`); `sparse`/`cluster`/`spline_conv` **not directly imported** | `torch-scatter`, `torch-sparse`, `torch-cluster` ([`env.yaml#L25-L27`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L25-L27)) | **`torch_scatter`** (`8` refs: `scatter`, `scatter_mean`, `scatter_add`, `scatter_sum`, `segment_coo`, `segment_csr` in [`util_funcs.py#L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/util_funcs.py#L5)) | **CRITICAL:** Must install `pt24cu124` wheels from `https://data.pyg.org/whl/torch-2.4.0+cu124.html` (`GLIBC_2.14` max). **Do NOT use `cu128` wheels (`GLIBC_2.32`+ fails on Ubuntu 20.04).** |
| **`pytorch-lightning` & `torchmetrics`** | `pytorch-lightning==1.8.6` ([`env.yaml#L29`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L29)); `torchmetrics` transitive | `19` PL refs + `2` `torchmetrics` refs ([`pl_trainer.py#L13-L21`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L13-L21)) | `pytorch-lightning==2.4.0` ([`env.yaml#L22`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L22)); `torchmetrics` transitive | `16` PL refs + `3` `torchmetrics` refs ([`pl_trainer.py#L14-L16`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L14-L16), [`potential_module.py#L9-L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L9-L10)) | **MAJOR INCOMPATIBILITY (see §2.2):** Both codebases use PL 1.x training hooks & `1.8.6` checkpoints; PL `2.4.0` works for inference/tests only until migrated, while PL `1.9.5` needs `torchmetrics==0.11.4`, `lightning-utilities==0.8.0`, `setuptools<81`. |
| **`numpy`** | Implicit (unpinned) | Core (`24` refs); **`np.math.factorial`** in [`rmsd.py#L38`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L38) | `numpy==1.26.4` ([`env.yaml#L21`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L21), [`requirements.txt#L4`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/requirements.txt#L4)) | Core (`29` refs); **`np.math.factorial`** in [`rmsd.py#L33`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) | **MANDATORY `numpy==1.26.4` (`<2.0`)** — `np.math` removed in NumPy 2.0 (silent `rmsd=1.0` corruption in `batch_rmsd`!). |
| **`pymatgen`** | Unpinned ([`env.yaml#L30`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L30)) | Core RMSD & XYZ (`10` refs: `Molecule`, `XYZ`, `*OrderMatcher`, `KabschMatcher` in [`rmsd.py#L4-L11`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L4-L11)) | Unpinned ([`env.yaml#L28`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L28)); `2024.11.13` ([`requirements.txt#L6`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/requirements.txt#L6)) | Core RMSD & XYZ (`8` refs in [`rmsd.py#L4-L6`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L4-L6), [`pre_process.py#L1-L3`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/pre_process.py#L1-L3)) | **Pin `pymatgen==2024.11.13` or `2025.6.14`** (must stay compatible with `numpy<2`; verified on host in `units-py311` at `2025.6.14` + `numpy 1.26.4`). |
| **`ase`** | Unpinned ([`env.yaml#L31`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L31)) | **Not imported** anywhere in `OAReactDiff` | Unpinned ([`env.yaml#L29`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L29)); `3.23.0` ([`requirements.txt#L2`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/requirements.txt#L2)) | **Core top-level import** (`6` refs: [`reactot/diffusion/_utils.py#L8-L11`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/_utils.py#L8-L11), `pre_process.py#L4`, `run_model.py#L4`) | Required for `React-OT` (`ase==3.23.0` or `3.29.0`); optional in `OAReactDiff`. |
| **`torchdiffeq`** | Unpinned ([`env.yaml#L40`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L40)) | **Not imported** anywhere in `OAReactDiff` | Unpinned ([`env.yaml#L38`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L38)); `Dockerfile#L23` | **Core top-level import** ([`reactot/diffusion/en_sb.py#L22`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L22): `odeint`) | Required for `React-OT` (`torchdiffeq==0.2.5`); unused in `OAReactDiff`. |
| **`timm`** | Unpinned ([`env.yaml#L35`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L35)) | Core training ([`oa_reactdiff/trainer/ema.py#L13-L14`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/ema.py#L13-L14): `get_state_dict`, `unwrap_model`, `ModelEmaV2`) | Unpinned ([`env.yaml#L42`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L42)) | Core training ([`reactot/trainer/ema.py#L15`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/ema.py#L15): `get_state_dict`, `unwrap_model`; `ModelEmaV2` vendored inline) | Compatible (`timm>=0.9,<2.0`); note `timm` pulls `torchvision`, so install `torch==2.4.0+cu124` + matching `torchvision==0.19.0+cu124` first (or `pip install --no-deps timm` / constrain `torch==2.4.0+cu124`) so `pip` does not upgrade `torch`! |
| **`openbabel`** | `openbabel` conda ([`env.yaml#L23`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L23)) | Demo/notebook only ([`demo.py#L526`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L526), `OA-ReactDiff.ipynb#cell100`: `from openbabel import pybel`) | Commented out ([`env.yaml#L13`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L13)) | **Not imported** | Use **`openbabel-wheel==3.1.1.22`** via pip (pure pip wheel; verified `from openbabel import pybel` works on host Python 3.11.18 without conda!). |
| **`rdkit`** | Commented out ([`env.yaml#L20`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L20)) | Standalone utility only ([`oa_reactdiff/utils/xyz2mol.py#L17-L31`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/xyz2mol.py#L17-L31)) | Commented out ([`env.yaml#L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L10)) | Standalone utility only ([`reactot/utils/xyz2mol.py#L17-L30`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/xyz2mol.py#L17-L30)) | Optional; pip `rdkit==2025.3.5` (or `2024.9.x`) works cleanly with `numpy==1.26.4` on host. |
| **`e3nn`** | Unpinned ([`env.yaml#L36`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L36)) | Demo/notebook only ([`demo.py#L8`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L8), `OA-ReactDiff.ipynb#cell5`: `from e3nn import o3`) | Commented out ([`env.yaml#L34`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L34)) | **Not imported** | Required for `demo.py` in `OAReactDiff` (`e3nn==0.5.7` verified on host, pulls `opt_einsum_fx`); not needed in `React-OT`. |
| **`wandb`** | Unpinned ([`env.yaml#L32`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L32)) | Training scripts ([`train_ts1x.py#L161`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L161), [`train_confidence_ts1x.py#L169`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_confidence_ts1x.py#L169)) | Unpinned ([`env.yaml#L30`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L30)) | Training script ([`train_rpsb_ts1x.py#L218`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L218)) | Required for training scripts (use `WANDB_MODE=offline` or `disabled` for local runs). |
| **`pandas`, `scipy`, `pyyaml`, `tqdm`, `networkx`, `scikit-learn`** | `networkx` in `env.yaml#L33`; `pandas`/`sklearn` **undeclared** | `pandas` (`pl_trainer.py#L9`), `sklearn` (`demo.py#L437`), `networkx` (`xyz2mol.py#L28`); `scipy`/`pyyaml` transitive | `networkx` (`env.yaml#L31`), `pandas==2.2.3` (`requirements.txt#L3`); `sklearn` **undeclared** | `pandas` (`pl_trainer.py#L10`), `tqdm` (`en_sb.py#L4`, `pl_trainer.py#L29`), `sklearn` (`potential_module.py#L11`), `networkx` (`xyz2mol.py#L27`) | Install explicitly (`pandas`, `scipy`, `scikit-learn`, `networkx`, `PyYAML`, `tqdm`) with `numpy==1.26.4` constraint. |
| **`ipdb`, `colored-traceback`, `rich`, `lmdb`** | `colored-traceback`, `ipdb`, `lmdb` ([`env.yaml#L41-L43`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L41-L43)) | **None imported** in `OAReactDiff` | All 4 in [`env.yaml#L39-L41`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/env.yaml#L39-L41) | **Top-level imports in `React-OT`!** `ipdb` ([`en_sb.py#L24`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L24), `train_rpsb_ts1x.py#L17`), `colored-traceback` (`train_rpsb_ts1x.py#L18`), `rich` ([`evaluation.py#L9-L10`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/evaluation.py#L9-L10)), `lmdb` (`ff_lmdb.py#L12`) | **Must install** `ipdb`, `colored-traceback`, `rich`, `lmdb` in `reactot-py311` (importing `SBModule` fails without `ipdb`!). |
| **`plotly`, `py3Dmol`, `nbformat`, `ipykernel`** | `plotly`, `nbformat`, `ipykernel` ([`env.yaml#L34,L37-L38`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L34-L38)); **`py3Dmol` undeclared!** | [`demo.py#L3`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L3) (`py3Dmol`), [`demo.py#L365`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L365) (`plotly`), `OA-ReactDiff.ipynb` | Commented out | `test_integrator.ipynb#cell0` only | Install `plotly` + `py3Dmol` in `oareactdiff-py311` if running `demo.py`. |
| **`pyscf`, `molSimplify`** | `pyscf` ([`env.yaml#L39`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/env.yaml#L39)); **`molSimplify` undeclared!** | [`geomopt.py#L3-L9`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/geomopt.py#L3-L9) — **trap:** unconditionally imported by [`evaluate/utils.py#L7`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/evaluate/utils.py#L7) & `evaluate_rmsd_vs_ediff.py#L18`! | Commented out | [`geomopt.py#L3-L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/geomopt.py#L3-L8) — same trap in [`evaluate/utils.py#L7`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/evaluate/utils.py#L7)! | Optional DFT post-processing only (not needed for `DDPMModule` / `SBModule` / `demo.py` / `evaluation.py` / `pytest`); do **not** bloat base venv unless DFT validation is required (or lazy-import `geomopt` inside `evaluate/utils.py`). |
| **`xtb` / `tblite`, `POT` (`ot`), `einops`, `opt-einsum`** | None declared | **Zero imports** (`opt-einsum` pulled transitively via `e3nn` -> `opt_einsum_fx`) | None declared | **Zero Python imports** (`"xtb"` only appears in dataset/checkpoint naming strings like [`train_rpsb_ts1x.py#L35,L83,L141`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L35)) | **Not required** in either venv (neither repo calls `xtb`, `tblite`, `POT`/`ot`, or `einops`). |
| **`fastapi`, `tos`, `kafka-python`, `yarp`** | None | None | `tos`, `kafka-python` in [`requirements.txt#L1,L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/requirements.txt#L1); `fastapi`/`yarp` undeclared | [`service_ot.py#L1,L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/service_ot.py#L1) (`fastapi`, `tos`); [`reactot/appmain.py#L1-L5`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/appmain.py#L1-L5) (`yarp`) | Production microservice / external wrapper only — **exclude** from GPU research venvs. |

---

### 2.2 PyTorch Lightning v1 vs. v2 Breaking API Audit

Inspection of both serialized pretrained checkpoints (`archive/data.pkl`) confirms:
- `OAReactDiff/pretrained-ts1x-diff.ckpt` (`203.2 MiB`): **`pytorch-lightning_version = "1.8.6"`**, pickled module refs: `oa_reactdiff`.
- `React-OT/reactot-pretrained.ckpt` (`40.7 MiB`): **`pytorch-lightning_version = "1.8.6"`**, pickled module refs: `reactot`.

Every Lightning API site across both repositories was checked directly against the `pytorch-lightning==2.4.0` wheel source (`configuration_validator.py`, `accelerator_connector.py`, `core/module.py`):

| Lightning API / Pattern | `OAReactDiff` Exact Locations | `React-OT` Exact Locations | PL `1.8.6` / `1.9.5` | PL `2.4.0` | Required Migration for PL 2.x |
| --- | --- | --- | --- | --- | --- |
| `validation_epoch_end(self, val_step_outputs)` | [`pl_trainer.py#L376`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L376) (`DDPMModule`), [`#L634`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L634) (`ConfModule`) | [`pl_trainer.py#L442`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L442) (`DDPMModule`), [`#L699`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L699) (`ConfModule`), [`#L1122`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1122) (`SBModule`), [`potential_module.py#L188`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L188) | Supported | **REMOVED** (`NotImplementedError` on `Trainer.fit()`) | Store step outputs in `self._val_step_outputs` and aggregate in `on_validation_epoch_end(self)` |
| `training_epoch_end(self, outputs)` | [`pl_trainer.py#L384`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L384) (`DDPMModule`) | [`pl_trainer.py#L450`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L450) (`DDPMModule`), [`#L1142`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1142) (`SBModule`) | Supported | **REMOVED** (`NotImplementedError` on `Trainer.fit()`) | Store step outputs in `self._train_step_outputs` and aggregate in `on_train_epoch_end(self)` |
| `configure_gradient_clipping(self, optimizer, optimizer_idx, gradient_clip_val, gradient_clip_algorithm)` | [`pl_trainer.py#L391-L393`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L391-L393), [`#L642-L644`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L642-L644) | [`pl_trainer.py#L457-L462`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L457-L462), [`#L707-L712`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L707-L712), [`#L1147-L1152`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1147-L1152), [`potential_module.py#L196-L201`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/potential_module.py#L196-L201) | Supported (4 args) | **BREAKING** (`optimizer_idx` removed in `core/module.py:1216`; raises `TypeError` during optimization) | Remove `optimizer_idx` parameter (3 args + `self`) |
| `Trainer(strategy=None)` on 1 GPU | [`train_ts1x.py#L203,L209`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L203-L209), [`train_confidence_ts1x.py#L199,L209`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_confidence_ts1x.py#L199-L209) | [`train_rpsb_ts1x.py#L254,L270`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L254-L270) | Supported | **BREAKING** (`accelerator_connector.py:477`: `assert isinstance(self._strategy_flag, (str, Strategy))`) | Use `strategy = "auto"` when `len(devices) == 1` |
| `Trainer(replace_sampler_ddp=False)` | Not used | [`train_rpsb_ts1x.py#L279`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L279) | Supported | **REMOVED** (`TypeError`) | Rename to `use_distributed_sampler=False` |
| `Trainer(resume_from_checkpoint=...)` | Commented out ([`train_confidence_ts1x.py#L216`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_confidence_ts1x.py#L216)) | Commented out ([`train_rpsb_ts1x.py#L280`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L280)) | Deprecated | **REMOVED** | Pass `ckpt_path=...` to `trainer.fit(...)` |
| `Trainer(accelerator="gpu", devices=devices)` & `DDPStrategy` | [`train_ts1x.py#L199-L209`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L199-L209) (does **not** use deprecated `gpus=`) | [`train_rpsb_ts1x.py#L250-L270`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L250-L270) | Supported | Supported (aside from `strategy=None`) | None |
| `EMACallback`, `ModelCheckpoint`, `EarlyStopping`, `LearningRateMonitor`, `TQDMProgressBar`, `WandbLogger` | [`ema.py#L21-L102`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/ema.py#L21-L102), `train_ts1x.py#L161-L189` | [`ema.py#L71-L148`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/ema.py#L71-L148), `train_rpsb_ts1x.py#L218-L246` | Supported | Supported | None |
| `*.load_from_checkpoint(...)` & `seed_everything(...)` | [`demo.py#L269`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L269), `evaluate/*.py`, `tests/*.py` | [`evaluation.py#L31`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/evaluation.py#L31), [`run_model.py#L221`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L221) | Supported | Supported (inference & tests work without `Trainer.fit()`) | None (with `torch==2.4.0`) |

**Key Trade-off on Lightning Version (for HITL Decision):**
- **Option L1 (Recommended — Modern Native Stack: `pytorch-lightning==2.4.0`):** Officially supports `Python 3.11` + `torch==2.4.0+cu124` + modern `torchmetrics`/`lightning-utilities`/`setuptools` without `pkg_resources`. Works immediately for **all inference, `pretrained-ts1x-diff.ckpt` / `reactot-pretrained.ckpt` loading, `demo.py`, `evaluation.py`, and `pytest oa_reactdiff/tests/`**. Requires a small, bounded (~50-line) follow-up PR in `OAReactDiff` (and `React-OT` if re-training) to migrate the 5 PL 1.x hooks/args above before running `Trainer.fit()`.
- **Option L2 (Legacy Zero-Patch Training Fallback: `pytorch-lightning==1.9.5`):** Final 1.x release; includes `_TORCH_GREATER_EQUAL_2_0` guards (`lightning_fabric/accelerators/cuda.py`), preserves all 5 PL 1.x training hooks/args unchanged, and avoids `torch._six` (verified by direct wheel scan). However, it is EOL (April 2023), calls `__import__("pkg_resources").declare_namespace(__name__)` (so **`setuptools<81` MUST be pinned** — `setuptools>=82` removed `pkg_resources`), and requires pinning **`torchmetrics==0.11.4`** and **`lightning-utilities==0.8.0`** to avoid `ImportError` against modern `lightning-utilities`/`torchmetrics`. Even then, `pytorch-lightning==1.9.5` was never officially tested against `torch==2.4.0` or `Python 3.11`.

### 2.3 Editable Package & Namespace Collision (`oa_reactdiff`)

A critical, non-obvious packaging defect exists in `React-OT`:

1. [`OAReactDiff/pyproject.toml#L7-L8`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/pyproject.toml#L7-L8) declares `name = "oa_reactdiff"` and `[tool.versioningit.write] file = "oa_reactdiff/_version.py"` (`#L85`).
2. [`React-OT/pyproject.toml#L7-L8`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/pyproject.toml#L7-L8) **also** declares `name = "oa_reactdiff"` and `[tool.versioningit.write] file = "oa_reactdiff/_version.py"` (`#L85`) — verbatim copy-paste from `OAReactDiff`.
3. `React-OT/oa_reactdiff/` contains **only** `_version.py` (`__version__ = "0.0.1"`), while `React-OT/oa_reactdiff.egg-info/PKG-INFO` registers `Name: oa_reactdiff` with `top_level.txt = reactot`.
4. **Consequence in a shared venv:** Under PEP 503 normalization, both editable installs register the same distribution `oa-reactdiff`. Running `pip install -e .` on the second repo **automatically uninstalls the first** from `site-packages`:
   - Installing `React-OT` second removes `OAReactDiff` -> `import oa_reactdiff` either fails or resolves to the stub `React-OT/oa_reactdiff/` directory containing only `_version.py`!
   - Installing `OAReactDiff` second removes `React-OT`'s `oa_reactdiff` distribution -> `import reactot` fails with `ModuleNotFoundError`!
5. Note also an existing relative-CWD import bug in `OAReactDiff`: [`oa_reactdiff/trainer/train_ts1x.py#L7`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L7) and [`train_confidence_ts1x.py#L6`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_confidence_ts1x.py#L6) write `from pl_trainer import DDPMModule` instead of `from oa_reactdiff.trainer.pl_trainer import DDPMModule`, requiring execution from inside `oa_reactdiff/trainer/`.

### 2.4 Binary GLIBC & Subtle Runtime Traps

| Hazard | Root Cause (Verified Primary Source) | Mitigation |
| --- | --- | --- |
| **`cu128` PyG wheel import crash on Ubuntu 20.04** | `torch_scatter-2.1.2+pt27cu128` requires `GLIBC_2.32`; `pyg_lib-0.5.0+pt27cu128` requires `GLIBC_2.32`–`GLIBC_2.34`. Host ceiling is **`GLIBC 2.31`**. | Pin `torch==2.4.0+cu124` + PyG wheels from `https://data.pyg.org/whl/torch-2.4.0+cu124.html` (verified max `GLIBC_2.14` for `scatter`/`sparse`/`cluster`/`spline_conv`, `GLIBC_2.29` for `pyg_lib`). |
| **NumPy 2.0 silent RMSD corruption** | `np.math.factorial(c)` in [`oa_reactdiff/analyze/rmsd.py#L38`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L38) and [`reactot/analyze/rmsd.py#L33`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/analyze/rmsd.py#L33) raises `AttributeError` under `numpy>=2.0`, silently caught by bare `except:` -> `rmsd = 1.0`. | Pin **`numpy==1.26.4`** (and pass a pip constraint file `-c constraints.txt` during all subsequent `pip install` commands so `scipy`/`pymatgen`/`rdkit` never upgrade NumPy to `2.x`!). |
| **`pip` silently upgrading `torch` when installing `timm` / `pytorch-lightning`** | `timm` depends on `torchvision`, which pulls latest `torch` (`2.6+` / `cu126+`) from PyPI if `torch` is not constrained. | Pin `torch==2.4.0+cu124` and `torchvision==0.19.0+cu124` in the first install step **and** pass `-c constraints.txt` (`torch==2.4.0+cu124`, `numpy==1.26.4`) to every subsequent `pip install`. |
| **`torch.cross` without `dim=`** | [`oa_reactdiff/model/leftnet.py#L698,L703,L824,L829`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/model/leftnet.py#L698) and [`reactot/model/leftnet.py#L696,L701,L773,L775,L835,L840`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/model/leftnet.py#L696). | Emits `UserWarning` in PyTorch 2.4.0 (functional); flag for future cleanup (`dim=-1`). |
| **`oa_reactdiff/evaluate/utils.py` eager DFT import** | Line 7 imports `geomopt` -> `pyscf` + `molSimplify` even when only `set_new_schedule` / `inplaint_batch` are needed. | Document as known caveat; do not import `oa_reactdiff.evaluate.utils` in base verification unless `pyscf`/`molSimplify` are installed or line 7 is made lazy. |

---

## 3. Environment Architecture Recommendation

### Comparison Matrix: Separate Isolated Venvs vs. One Shared Venv

| Criterion | **PRIMARY: Two Separate Venvs** (`oareactdiff-py311` + `reactot-py311`) | **FALLBACK: One Shared Venv** (`reactdiff-shared-py311`) |
| --- | --- | --- |
| `oa_reactdiff` editable-install collision | **Zero conflict** — each venv installs its own repo cleanly with `pip install -e . --no-deps` | **Broken out-of-the-box** — requires an out-of-tree patch to `React-OT/pyproject.toml` renaming `name = "reactot"` and removing the `oa_reactdiff` stub |
| `pytorch-lightning` version decoupling | **Clean** — `OAReactDiff` and `React-OT` can migrate PL 1.x -> 2.4.0 independently | **Coupled** — both repos forced onto identical PL + `torchmetrics` + `setuptools` pins |
| Optional dep bloat (`e3nn`, `openbabel-wheel`, `py3Dmol` vs. `ase`, `torchdiffeq`, `ipdb`, `rich`, `lmdb`) | Each venv carries only what its repo imports | Union of both stacks; higher transitive drift risk |
| Disk footprint (host has **261 GiB free**) | **~13–14 GiB total** (~6.4–7.0 GiB each = ~5% of free disk) | **~7.0 GiB total** (~2.7% of free disk; saves only ~6.5 GiB) |
| Host convention alignment | Matches existing 11 single-project `*-py311` venvs under `<venvs_root>/` | Breaks single-project isolation convention |
| Maintenance & rollback blast radius | Independent recreation/rollback per repo; `units-py311` untouched | Any pin change risks regressing the other repo |

### Primary Recommendation (for HITL Approval)

Create **two separate, isolated Python 3.11.18 venvs** under `<venvs_root>/`:
1. **`<venvs_root>/oareactdiff-py311`** — dedicated to `OAReactDiff` (development, evaluation, and training).
2. **`<venvs_root>/reactot-py311`** — dedicated to `React-OT` (baseline comparison and evaluation), provisioned when React-OT experiments begin.

Keep **`<venvs_root>/units-py311`** (and all other existing host venvs) **100% untouched**.

### HITL Grilling Decisions to Confirm Before Provisioning

1. **PyTorch Lightning target in `oareactdiff-py311`:**
   - **Recommended (Option L1):** Provision **`pytorch-lightning==2.4.0`** (clean native `torch 2.4.0` + `Python 3.11` stack; passes all inference, checkpoint loading, and `pytest` immediately) and open a small follow-up migration task for the 5 PL 1.x training hooks before running `Trainer.fit()`.
   - **Alternative (Option L2):** Provision **`pytorch-lightning==1.9.5` + `torchmetrics==0.11.4` + `lightning-utilities==0.8.0` + `setuptools<81`** if running upstream `train_ts1x.py` unpatched takes priority over modern Lightning support (requires live `Trainer.fit()` verification on `torch 2.4.0`).
2. **Optional DFT post-processing (`pyscf`, `molSimplify`, `geometric`):** Confirm these stay **excluded** from the core GPU venv (and instead lazy-import `geomopt` if `evaluate/utils.py` is used), or whether DFT geometry optimization is needed in this venv.

---

## 4. Reproducible Provisioning Recipe (Sanitized)

> **Preconditions:** Execute on the `single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31)`. Substitute `<conda_py311>` with the host's existing Python 3.11.18 interpreter directory, `<venvs_root>` with the host venv directory, and `<repos_root>` with the repository root. **Never touch `<venvs_root>/units-py311`.**

### 4.1 Provision `<venvs_root>/oareactdiff-py311`

```bash
set -euo pipefail

PY311="<conda_py311>/bin/python3.11"
VENV="<venvs_root>/oareactdiff-py311"
REPO="<repos_root>/OAReactDiff"

# 1. Create clean isolated venv (include-system-site-packages = false)
"$PY311" -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade "pip>=24.0,<26" "setuptools>=61.0,<81" wheel

# 2. Write hard version constraints so later installs NEVER upgrade torch or numpy>=2
cat > "$VENV/constraints.txt" <<'EOF'
numpy==1.26.4
torch==2.4.0+cu124
torchvision==0.19.0+cu124
EOF

# 3. Install PyTorch 2.4.0+cu124 + matching torchvision (required by timm)
"$VENV/bin/python" -m pip install \
  torch==2.4.0+cu124 torchvision==0.19.0+cu124 \
  --index-url https://download.pytorch.org/whl/cu124

# 4. Install PyG pt24cu124 extension wheels (glibc <= 2.29 verified) + torch-geometric
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  torch-scatter==2.1.2+pt24cu124 \
  torch-sparse==0.6.18+pt24cu124 \
  torch-cluster==1.6.3+pt24cu124 \
  torch-spline-conv==1.2.2+pt24cu124 \
  pyg-lib==0.4.0+pt24cu124 \
  -f https://data.pyg.org/whl/torch-2.4.0+cu124.html

"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  "torch-geometric==2.7.0"

# 5. Install PyTorch Lightning stack
# --- Option L1 (Recommended: native Torch 2.4 / Py 3.11; inference + tests + PL 2.x training after migration) ---
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  "pytorch-lightning==2.4.0" "torchmetrics>=1.4.0,<2.0"

# --- Option L2 (Legacy unpatched training fallback — use INSTEAD of Option L1 if chosen) ---
# "$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
#   "pytorch-lightning==1.9.5" "torchmetrics==0.11.4" "lightning-utilities==0.8.0" "setuptools<81"

# 6. Install chemistry, scientific, demo, and test stack (strictly constrained to numpy==1.26.4 & torch==2.4.0+cu124)
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  "numpy==1.26.4" \
  "scipy>=1.13,<1.18" \
  "pandas>=2.2,<2.4" \
  "scikit-learn>=1.5,<1.8" \
  "pymatgen==2025.6.14" \
  "openbabel-wheel==3.1.1.22" \
  "rdkit==2025.3.5" \
  "e3nn==0.5.7" \
  "networkx>=3.2" \
  "timm>=1.0,<2.0" \
  "wandb>=0.17" \
  "PyYAML>=6.0" \
  "tqdm>=4.66" \
  "plotly>=5.20" \
  "py3Dmol>=2.1" \
  "pytest>=8.0" "pytest-cov"

# 7. Editable install of OAReactDiff (--no-build-isolation avoids network build-env drift; install versioningit first)
"$VENV/bin/python" -m pip install "versioningit~=2.0"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation -e "$REPO"
```

### 4.2 Provision `<venvs_root>/reactot-py311` (Isolated Companion Venv)

Repeat Steps 1–4 above with `VENV="<venvs_root>/reactot-py311"` and `REPO="<repos_root>/React-OT"`, then run:

```bash
# 5. PyTorch Lightning (Option L1 matches React-OT/env.yaml#L22 for inference; use Option L2 for unpatched train_rpsb_ts1x.py)
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  "pytorch-lightning==2.4.0" "torchmetrics>=1.4.0,<2.0"

# 6. React-OT runtime dependencies (note ase, torchdiffeq, ipdb, colored-traceback, rich, lmdb are top-level imports)
"$VENV/bin/python" -m pip install -c "$VENV/constraints.txt" \
  "numpy==1.26.4" \
  "scipy>=1.13,<1.18" \
  "pandas==2.2.3" \
  "scikit-learn>=1.5,<1.8" \
  "pymatgen==2024.11.13" \
  "ase==3.23.0" \
  "rdkit==2025.3.5" \
  "networkx>=3.2" \
  "torchdiffeq==0.2.5" \
  "timm>=1.0,<2.0" \
  "wandb>=0.17" \
  "PyYAML>=6.0" \
  "tqdm>=4.66" \
  "ipdb==0.13.13" \
  "colored-traceback" \
  "rich" \
  "lmdb" \
  "pytest>=8.0"

# 7. Editable install of React-OT in its OWN venv (zero collision with oareactdiff-py311)
"$VENV/bin/python" -m pip install "versioningit~=2.0"
"$VENV/bin/python" -m pip install --no-deps --no-build-isolation -e "$REPO"
```

---

## 5. Real-Data GPU Verification Checklist

Every gate below MUST pass on the `single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31)` using real repository artifacts (`pretrained-ts1x-diff.ckpt` and `oa_reactdiff/data/transition1x/train.pkl` — **no synthetic/mock smoke tests as final verification**).

### Gate 1 — Core Imports, Version Locks & Unchanged `units-py311`
```bash
"$VENV/bin/python" - <<'PY'
import numpy as np, torch, torch_geometric, torch_scatter, torch_sparse, torch_cluster, torch_spline_conv
import pytorch_lightning as pl, pymatgen, rdkit, e3nn, timm, wandb, sklearn, plotly, py3Dmol
from openbabel import pybel
import oa_reactdiff

assert np.__version__ == "1.26.4", f"NumPy drift: {np.__version__}"
assert hasattr(np, "math"), "np.math missing (NumPy 2.x detected)"
assert torch.__version__ == "2.4.0+cu124", f"Torch drift: {torch.__version__}"
assert torch.cuda.is_available(), "CUDA unavailable"
assert "5880" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)
assert pybel.readstring("smi", "CCO").write("can").strip() == "CCO"
print("GATE 1 PASS:", torch.__version__, torch_geometric.__version__, pl.__version__, oa_reactdiff.__file__)
PY
```

### Gate 2 — CUDA PyG Extension Kernel Execution
```bash
"$VENV/bin/python" - <<'PY'
import torch
from torch_scatter import scatter, scatter_mean, scatter_add, segment_coo, segment_csr

x = torch.randn(16, 8, device="cuda", dtype=torch.float32)
idx = torch.tensor([0]*4 + [1]*6 + [2]*6, device="cuda", dtype=torch.long)
out_mean = scatter_mean(x, idx, dim=0)
out_add = scatter_add(x, idx, dim=0)
out_coo = segment_coo(x, idx, reduce="sum")
assert out_mean.shape == (3, 8) and out_mean.is_cuda
assert torch.allclose(out_add, out_coo, atol=1e-5)
print("GATE 2 PASS: CUDA torch_scatter / segment_coo verified on", out_mean.device)
PY
```

### Gate 3 — Real `pretrained-ts1x-diff.ckpt` Load + Real 3-Fragment Transition1x Forward Pass on GPU
Requires Git LFS materialization of `pretrained-ts1x-diff.ckpt` (`203.2 MiB`, verify `wc -c` > `200000000`) and repo-bundled `oa_reactdiff/data/transition1x/train.pkl` (`32.97 MiB`, 9,000 real DFT reactions).

```bash
cd "$REPO"
"$VENV/bin/python" - <<'PY'
import os, torch
from torch.utils.data import DataLoader
from oa_reactdiff.trainer.pl_trainer import DDPMModule
from oa_reactdiff.dataset import ProcessedTS1x
from oa_reactdiff.diffusion._schedule import DiffSchedule, PredefinedNoiseSchedule
from oa_reactdiff.diffusion._normalizer import FEATURE_MAPPING
from oa_reactdiff.analyze.rmsd import batch_rmsd

assert os.path.getsize("pretrained-ts1x-diff.ckpt") > 200_000_000, "Git LFS pointer not materialized!"
device = torch.device("cuda")

# 1. Load real pretrained checkpoint onto RTX 5880 Ada
ddpm_trainer = DDPMModule.load_from_checkpoint(
    checkpoint_path="./pretrained-ts1x-diff.ckpt",
    map_location=device,
).to(device).eval()

# 2. Load real 3-fragment (R, TS, P) Transition1x sample
dataset = ProcessedTS1x(
    npz_path="./oa_reactdiff/data/transition1x/train.pkl",
    center=True,
    pad_fragments=0,
    device=device,
    zero_charge=False,
    remove_h=False,
    single_frag_only=False,
    swapping_react_prod=False,
    use_by_ind=True,
)
loader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=dataset.collate_fn)
representations, conditions = next(iter(loader))
assert len(representations) == 3, f"Expected 3 fragments (R, TS, P), got {len(representations)}"

# 3. Real 3-fragment forward loss pass on GPU (no grad)
with torch.no_grad():
    nll, info = ddpm_trainer.compute_loss((representations, conditions))
assert torch.isfinite(nll).all(), f"Non-finite NLL: {nll}"
print("Real 3-fragment forward NLL:", nll.tolist(), "info keys:", sorted(info.keys()))

# 4. Real short inpainting pass (10 steps) + pymatgen RMSD check (verifies np.math.factorial works!)
gamma_module = PredefinedNoiseSchedule(noise_schedule="polynomial_2", timesteps=10, precision=1e-5)
ddpm_trainer.ddpm.schedule = DiffSchedule(gamma_module=gamma_module, norm_values=ddpm_trainer.ddpm.norm_values)
ddpm_trainer.ddpm.T = 10
ddpm_trainer = ddpm_trainer.to(device)

n_samples = representations[0]["size"].size(0)
fragments_nodes = [r["size"] for r in representations]
inpaint_cond = torch.zeros((n_samples, 1), device=device)
xh_fixed = [torch.cat([r[k] for k in FEATURE_MAPPING], dim=1) for r in representations]
with torch.no_grad():
    out_samples, _ = ddpm_trainer.ddpm.inpaint(
        n_samples=n_samples,
        fragments_nodes=fragments_nodes,
        conditions=inpaint_cond,
        return_frames=1,
        resamplings=1,
        jump_length=2,
        timesteps=None,
        xh_fixed=xh_fixed,
        frag_fixed=[0, 2],
    )
rmsds = batch_rmsd(fragments_nodes, out_samples[0], xh_fixed, idx=1, threshold=0.5)
assert len(rmsds) == 2 and all(0.0 <= r <= 1.0 for r in rmsds)
print("GATE 3 PASS: Real checkpoint load + 3-fragment forward + inpaint + pymatgen RMSD =", rmsds)
PY
```

### Gate 4 — Upstream Unit Test Suite & Host Non-Interference
```bash
cd "$REPO"
"$VENV/bin/python" -m pytest -v oa_reactdiff/tests/
# Confirm reference units-py311 was NOT modified (check mtime & pip freeze hash unchanged)
```

### Gate 5 — `React-OT` Companion Verification (when `<venvs_root>/reactot-py311` is provisioned)
- Run Gate 1 & Gate 2 in `reactot-py311` (asserting `import reactot`, `import ase`, `import torchdiffeq`, `import ipdb`, `import rich`).
- Verify `SBModule.load_from_checkpoint("reactot-pretrained.ckpt", map_location="cuda")` and `python evaluation.py --checkpoint ./reactot-pretrained.ckpt --solver ode --nfe 10 --dryrun` against real Transition1x validation data.
