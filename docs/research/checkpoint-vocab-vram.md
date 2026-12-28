# Pretrained Checkpoint Transferability, Organometallic Vocabulary, and 46 GB VRAM / Inpainting Audit

- **Wayfinder ticket:** [BloomDlwlrma/OAReactDiff#4](https://github.com/BloomDlwlrma/OAReactDiff/issues/4)
- **Target repository / baseline commit:** `BloomDlwlrma/OAReactDiff` @ [`543aaa8`](https://github.com/BloomDlwlrma/OAReactDiff/commit/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9) (`origin/main`)
- **Target hardware:** single-GPU Linux host (`1x NVIDIA RTX 5880 Ada Generation`, `46,068 MiB` / `44.40 GiB` VRAM, Driver `570.158.01`, `Ubuntu 20.04 / glibc 2.31`, Python `3.11.18`, PyTorch `2.4.0+cu124`, PyG `2.7.0`, `bf16` supported; `pytorch-lightning`, `torch-scatter`, `torch-cluster`, `torch-sparse`, `wandb` not installed in the existing environment)
- **Target dataset audited:** `bh-pilot` (`units_dataset_pilot_full_clean`, `4,117` records: `3,092` train / `553` val / `472` test)

---

## Executive Summary

1. **Checkpoint provenance & transferability (`pretrained-ts1x-diff.ckpt`):**
   - Already committed in-repo via Git LFS at [`pretrained-ts1x-diff.ckpt`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/pretrained-ts1x-diff.ckpt) (`213,078,375` bytes / `203.21 MiB`, SHA256 `b02106f36a8033118e3de3c7bc3ba1d769f677e4d47c714a3eea20e6b6c787cb`), **not cached** on the single-GPU Linux host.
   - Contains **10,651,063** total `state_dict` elements across **248** `fp32` tensors (`40.63 MiB`): **10,645,719** trainable parameters (`ddpm.dynamics`), **192** `RBFEmb` buffers, and **5,152** frozen noise-schedule gamma entries. The remaining `162.58 MiB` is a byte-identical `EMACallback` copy (`40.63 MiB`, 248/248 tensors identical) and `AdamW(amsgrad=True)` optimizer state (`121.50 MiB`).
   - **Architecturally, `99.991%` (`10,644,747` / `10,645,719`) of trainable parameters are vocabulary-size-independent:** `LEFTNet` never consumes raw `node_nfs`; it only sees `in_hidden_channels = 8` (`embed_dim=6` + `time=1` + `condition_nf=1`). Only the 3 tiny fragment encoders (`486` params) and 3 decoders (`486` params, unused under `pos_only=True`) depend on the element vocabulary size.
2. **Hardcoded vocabulary, charge, and schema blockers on `bh-pilot`:**
   - **Verified real `bh-pilot` element set = 12 elements, NOT 13:** `{H, C, N, O, F, Si, P, S, Cl, Br, Pd, I}`. **Boron (`B`) has `0` atoms across all `4,117` records** (verified in both `units_records.jsonl` `symbols` and all `4,117` RDKit SDFs).
   - Upstream hardcodes a 5-element QM9/TS1x vocabulary (`H, C, N, O, F`) in [`base_dataset.py:8-15`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/base_dataset.py#L8-L15), [`en_diffusion.py:365`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L365) (`[:, : 3 + 5 + 1]`), and [`sampling_tools.py:66-125`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/sampling_tools.py#L66-L125).
   - Upstream's `"charge"` column actually stores **nuclear charge (atomic number `Z`)**, not formal charge. `bh-pilot` has non-zero molecular total charges (`-1` in `372`, `+1` in `128` records) and per-atom formal charges (`Pd +2` in `3,876`, `C -1` in `3,876`, `N -1/+1`, `O -1`, `Cl/Br/I -1`).
   - **Dataset schema gap:** `bh-pilot` stores **single-structure complexes** (`2,193` TS + `1,924` intermediates across 10 `ts_class` categories; `paired_graph_id` links `961` pairs with non-matching atom counts/formulas), not stoichiometric `(R, TS, P)` triples. Using OA-ReactDiff in 3-fragment `(R, TS, P)` mode requires external triple assembly; single-fragment `only_ts=True` works directly on single complexes.
3. **46 GB VRAM wall & stochastic inpainting cost (measured on real RTX 5880 Ada + `bh-pilot` 3D geometries):**
   - `bh-pilot` complexes reach **`N = 224` atoms (`3N = 672` nodes/triple)** in train and **`N = 186` (`3N = 558`)** in test (median `N = 110`, p95 `N = 164`), larger than the `~170`-atom estimate.
   - Upstream builds a **100% dense all-pairs directed graph** across all 3 fragments (`E = 3N(3N-1)`: `108,570` edges at median, `241,572` at p95, `310,806` at test max, `450,912` at train max) and **never prunes `edge_index` by `cutoff=10.0 Å`** inside `LEFTNet.forward()`.
   - **Measured activation VRAM scales linearly with `E`:** `~367 KiB/edge` (`fp32` train), `~204 KiB/edge` (`bf16` train), `~130 KiB/edge` (`bf16` + per-layer checkpointing), `~46.5 KiB/edge` (`fp32` inference). **Unmodified dense training OOMs at `bz=1` in both `fp32` (limit `N <= 112`) and `bf16` (limit `N <= 154`) — failing on p95, `N=170`, test max, and train max.** Even `bf16` + per-layer checkpointing caps at `N <= 180` dense and OOMs on `N=224`.
   - **Graph pruning (`intra r <= 10 Å + 1-to-1 atom-mapped inter-fragment`)** cuts edges by `3.5–4.8x` and fits even `N = 224` (`E = 94,884`) in `fp32` with `bz=1` (`33.43 GiB` alloc, zero checkpointing).
   - **Inpainting wall time over all 472 test triples (`Σ E_dense = 52.23M` edges):** With the default demo/eval RePaint config (`T=150, resamplings=5, jump_length=5` -> **`731` NFEs**), dense `fp32` takes **~`29.4 hours` (1-shot)**, **~`6.1 days` (5-shot)**, **~`12.3 days` (10-shot)**, and **~`24.5 days` (20-shot)**. Pruning to `r <= 10 Å + 1-to-1 inter` reduces 1-shot to **~`10.2 hours`**; `r <= 5 Å + 1-to-1 inter` reduces 1-shot to **~`3.7 hours`** (or **~`45 min`** at `r=1`).

---

## 1. Checkpoint Provenance, Storage, `hyper_parameters`, and `state_dict` Inventory

### 1.1 Provenance, Location, and File Integrity

| Field | Value | Primary Source |
|---|---|---|
| Repo path | `pretrained-ts1x-diff.ckpt` | [GitHub blob](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/pretrained-ts1x-diff.ckpt) |
| Git LFS commit | `1201993d29fed20971d6ec9c4d4431be8cb1179c` (`2023-10-30`, *"add pretrained checkpoint with lfs and modified README.md"*) | [`.gitattributes`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/.gitattributes) (`*.ckpt filter=lfs`) |
| Direct LFS download URL | `https://media.githubusercontent.com/media/BloomDlwlrma/OAReactDiff/main/pretrained-ts1x-diff.ckpt` (mirrors upstream `chenruduan/OAReactDiff`) | Git LFS pointer (`oid sha256:b02106f3...`) |
| File size | `213,078,375` bytes (`203.21 MiB`) | Verified locally + LFS pointer |
| SHA256 | `b02106f36a8033118e3de3c7bc3ba1d769f677e4d47c714a3eea20e6b6c787cb` | Verified locally via SHA256 hash |
| Cached on single-GPU Linux host? | **No** (`0` `.ckpt` or `*ts1x*` files found under user workspace directories) | Read-only filesystem probe |
| Archive format | PyTorch ZIP serialization `archive/version = 3`, `1,460` entries (`archive/data.pkl` = `205,969` bytes + `1,458` raw storage blobs) | Direct ZIP inspection |
| Lightning version & training state | `pytorch-lightning_version = '1.8.6'`, `epoch = 2075`, `global_step = 147325`, `EarlyStopping.best_score = 515.7097` (`wait_count = 468`, `patience = 2000`), `lr_schedulers = []` | `archive/data.pkl` |

### 1.2 Storage Breakdown (Why a `40.63 MiB` Model Is `203.21 MiB` on Disk)

| Checkpoint Section | Entries / Tensors | Elements | Dtype | Size (MiB) | Share |
|---|---:|---:|---|---:|---:|
| `state_dict` (raw model weights + buffers + gammas) | `248` tensors (`data/0..247`) | `10,651,063` | `float32` | `40.63` | `20.0%` |
| `callbacks['EMACallback']['state_dict_ema']` | `248` tensors (`data/249..496`) | `10,651,063` | `float32` | `40.63` | `20.0%` |
| `optimizer_states[0]` (`AdamW`, `amsgrad=True`) | `240` param states × (`exp_avg`, `exp_avg_sq`, `max_exp_avg_sq`, `step`) | `31,850,958` | `float32` | `121.50` | `59.8%` |
| `archive/data.pkl` + scalar callback tensors + ZIP headers | `data.pkl` + 2 scalars (`data/248, 497`) | — | — | `0.45` | `0.2%` |
| **Total** | **`1,460` ZIP entries** | **`53,153,086`** | `float32` | **`203.21`** | **`100%`** |

### 1.3 Verbatim `hyper_parameters` Dict (and Drift vs. `train_ts1x.py`)

Extracted directly from `pretrained-ts1x-diff.ckpt` (`archive/data.pkl`):

```python
{
    "model_config": {
        "pos_require_grad": False,
        "cutoff": 10.0,
        "num_layers": 6,
        "hidden_channels": 196,
        "num_radial": 96,
        "in_hidden_channels": 8,
        "reflect_equiv": True,
        "legacy": True,
        "update": True,
        "pos_grad": False,
        "single_layer_output": True,
        "object_aware": True,
        "act_fn": "swish",
        "in_node_nf": 8,
    },
    "optimizer_config": {"lr": 1e-06, "betas": [0.9, 0.999], "weight_decay": 0, "amsgrad": True},
    "training_config": {
        "datadir": "../data/transition1x/",
        "remove_h": False,
        "bz": 14,
        "num_workers": 0,
        "clip_grad": True,
        "gradient_clip_val": None,
        "ema": True,
        "ema_decay": 0.999,
        "swapping_react_prod": True,
        "append_frag": False,
        "use_by_ind": True,
        "reflection": False,
        "single_frag_only": True,
        "only_ts": False,
        "lr_schedule_type": None,
        "lr_schedule_config": {"gamma": 0.8, "step_size": 100},
    },
    "node_nfs": [9, 9, 9],
    "edge_nf": 0,
    "condition_nf": 1,
    "fragment_names": ["R", "TS", "P"],
    "pos_dim": 3,
    "update_pocket_coords": True,
    "condition_time": True,
    "edge_cutoff": None,
    "norm_values": (1.0, 1.0, 1.0),
    "norm_biases": (0.0, 0.0, 0.0),
    "noise_schedule": "cosine",
    "timesteps": 5000,
    "precision": 1e-05,
    "loss_type": "l2",
    "pos_only": True,
    "process_type": "TS1x",
    "model": oa_reactdiff.model.leftnet.LEFTNet,  # <-- Python class object!
    "enforce_same_encoding": None,
    "scales": [1.0, 2.0, 1.0],
    "eval_epochs": 10,
    "source": None,
    "fixed_idx": None,
}
```

**Notable config discrepancies between the saved checkpoint and [`oa_reactdiff/trainer/train_ts1x.py`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py):**
- **Learning rate mismatch:** `hyper_parameters["optimizer_config"]["lr"]` is **`1e-6`**, whereas `optimizer_states[0]["param_groups"][0]["lr"]` is **`5e-4`** (`0.0005`), and `train_ts1x.py:67` sets **`2.5e-4`**. The checkpoint was resumed from a `5e-4` run (with `optimizer_states` overriding `optimizer_config["lr"]`).
- **EMA flag mismatch:** `training_config["ema"]` is **`True`** (`ema_decay=0.999`) in the checkpoint, whereas `train_ts1x.py:82` has `ema=False`.
- **Single-fragment filter:** `single_frag_only = True` in the checkpoint (trained only on Transition1x reactions whose reactant and product are each a single connected molecule — whereas `bh-pilot` complexes have `n_fragments` ranging from `1` to `6`).

### 1.4 EMA Keys vs. Raw Model Keys

- `callbacks['EMACallback']['state_dict_ema']` has the **exact same 248 keys** as top-level `state_dict`.
- **SHA256 comparison of all 248 tensor pairs (`data/0..247` vs. `data/249..496`) shows `248 / 248` tensors are byte-for-byte identical.**
- Two interacting code paths explain this:
  1. `EMACallback.on_train_end()` ([`oa_reactdiff/trainer/ema.py:65-69`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/ema.py#L65-L69)) overwrites `pl_module.parameters()` with `self.ema.module.parameters()` before [`train_ts1x.py:222`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py#L222) calls `trainer.save_checkpoint("pretrained-ts1x-diff.ckpt")`.
  2. **EMA decay inversion bug ([`oa_reactdiff/trainer/ema.py:27`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/ema.py#L27)):** `EMACallback.__init__` computes `self.decay = 1.0 - decay` and passes it to `timm.utils.model_ema.ModelEmaV2(pl_module, decay=self.decay)`. Because `train_ts1x.py:188` passes `decay=training_config["ema_decay"]` (`0.999`), `ModelEmaV2` ran with **`decay = 0.001`** (`ema = 0.001 * ema + 0.999 * model`), effectively disabling temporal smoothing.

### 1.5 Full `state_dict` Inventory Grouped by Module

All 248 tensors are `torch.float32`.

| Module Group | Tensors | Key Shapes (Representative / Per-Layer) | Parameters | Size (MiB) | Role & Transfer Status |
|---|---:|---|---:|---:|---|
| `ddpm.dynamics.encoders` (3 fragments) | 12 | `3 × [(12, 6), (12,), (6, 12), (6,)]` | `486` | `0.002` | **Vocab-dependent** — must resize |
| `ddpm.dynamics.decoders` (3 fragments) | 12 | `3 × [(12, 6), (12,), (6, 12), (6,)]` | `486` | `0.002` | **Vocab-dependent** (unused under `pos_only=True`; init weights untouched, 0-grad masked) |
| `ddpm.dynamics.model.embedding` | 2 | `(196, 8), (196,)` | `1,764` | `0.007` | Exact-match if `in_hidden_channels=8` |
| `ddpm.dynamics.model.embedding_out` | 2 | `(8, 196), (8,)` | `1,576` | `0.006` | Exact-match (0-grad masked under `pos_only=True`) |
| `ddpm.dynamics.model.radial_emb` (buffers) | 2 | `means (96,), betas (96,)` | `192` | `0.001` | Non-trainable buffers (`cutoff=10.0`) |
| `ddpm.dynamics.model.neighbor_emb` | 2 | `(196, 8), (196,)` | `1,764` | `0.007` | Exact-match if `in_hidden_channels=8` |
| `ddpm.dynamics.model.s2v` | 2 | `(196, 196), (196,)` | `38,612` | `0.147` | Exact-match |
| `ddpm.dynamics.model.radial_lin` | 4 | `(196, 96), (196,), (196, 196), (196,)` | `57,624` | `0.220` | Exact-match |
| `ddpm.dynamics.model.lin3` | 4 | `(49, 3), (49,), (1, 49), (1,)` | `246` | `0.001` | Exact-match |
| `ddpm.dynamics.model.pos_expansion` | 2 | `(98, 3), (196, 98)` (no bias) | `19,502` | `0.074` | Exact-match |
| `ddpm.dynamics.model.distance_embedding` | 2 | `(98, 96), (196, 98)` (no bias) | `28,616` | `0.109` | **Dead code** (never called in `LEFTNet.forward`; no optimizer state) |
| `ddpm.dynamics.model.gcl_layers.{0..5}` | 84 | `6 ×` (`edge_mlp` `(196,1076),(196,196)`, `node_mlp` `(196,392),(196,196)`, `edge_out_trans` `(684,196)`, `att_mlp` `(1,196)`, `x_layernorm` `(196,)`) = `500,681`/layer | `3,004,086` | `11.460` | Exact-match |
| `ddpm.dynamics.model.message_layers.{0..5}` | 54 | `6 ×` (`dir_proj` `(588,684),(588,588)`, `x_proj` `(196,196),(588,196)`, `rbf_proj` `(588,96)`, `x_layernorm` `(196,)`) = `959,616`/layer | `5,757,696` | `21.964` | Exact-match |
| `ddpm.dynamics.model.update_layers.{0..5}` | 54 | `6 ×` (`vec_proj` `(392,196)`, `xvec_proj` `(196,392),(588,196)`, `lin3` `(48,3),(8,48),(1,8)`) = `269,505`/layer | `1,617,030` | `6.168` | Exact-match |
| `ddpm.dynamics.model.last_layer` | 2 | `(1, 196), (1,)` | `197` | `0.001` | **Dead code** (never called in `LEFTNet.forward`; no optimizer state) |
| `ddpm.dynamics.model.out_pos` | 6 | `vec1_proj (196,196)`, `vec2_proj (1,196)`, `update_net (196,392),(2,196)` | `116,034` | `0.443` | Exact-match |
| `ddpm.schedule.gamma_module.gamma` | 1 | `(5001,)` (`cosine`, `T=5000`, `requires_grad=False`) | `5,001` | `0.019` | Non-trainable schedule lookup |
| `sampling_schedule.gamma_module.gamma` | 1 | `(151,)` (`polynomial_2`, `T=150`, `requires_grad=False`) | `151` | `0.001` | Non-trainable schedule lookup |
| **Total `state_dict`** | **248** | — | **`10,651,063`** | **`40.631`** | **`10,645,719` trainable (`10,616,906` active)** |

**Parameter accounting notes:**
- `ddpm.parameters()` has **245** entries (`248` minus 2 `radial_emb` buffers minus 1 `sampling_schedule.gamma`).
- `optimizer_states[0]` has entries for **240** of the 245 parameters. The **5 parameters with no optimizer state** are `distance_embedding` (2 tensors, `28,616` params), `last_layer` (2 tensors, `197` params), and frozen `ddpm.schedule.gamma_module.gamma` (1 tensor, `5,001` elements). Those 4 unused trainable tensors are why [`train_ts1x.py:197`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py#L197) had to enable `DDPStrategy(find_unused_parameters=True)`.
- Under `pos_only=True`, [`en_diffusion.py:134-138`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L134-L138) overwrites `net_eps_xh[ii][:, 3:]` in-place with zeros before loss calculation. Autograd still writes zero tensors to `.grad` for `decoders` (`486` params) and `embedding_out` (`1,576` params), so AdamW allocated optimizer state for them even though their gradients were identically zero (`decoders.0.mlp.0.linear.weight` remains in Kaiming init bounds `[-0.408, +0.408]`).

### 1.6 Checkpoint-Loading Code & PyTorch 2.4+ / 2.6+ `weights_only` Compatibility

- **All load sites in repo:**
  - `DDPMModule.load_from_checkpoint(...)`: [`demo.py:269`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/demo.py#L269), [`evaluate_ts_w_rp.py:86`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/evaluate_ts_w_rp.py#L86), [`generate_confidence_sample.py:101`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/generate_confidence_sample.py#L101), [`evaluate_rmsd_vs_ediff.py:65`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/evaluate_rmsd_vs_ediff.py#L65), [`train_confidence_ts1x.py:132`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_confidence_ts1x.py#L132).
  - `BaseDynamics` transfer via `source` dict ([`_base.py:66,115-116`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dynamics/_base.py#L66-L116)): calls `self.model.load_state_dict(source["model"])`, `self.encoders.load_state_dict(source["encoders"])`, and `self.decoders.load_state_dict(source["decoders"])` with default **`strict=True`**. Passing `source` with resized `encoders`/`decoders` raises `RuntimeError` unless `encoders`/`decoders` are omitted or resized first.
- **Exact pickle global inventory of `archive/data.pkl`:**
  1. `collections.OrderedDict`
  2. `torch._utils._rebuild_tensor_v2`
  3. `torch.FloatStorage`
  4. **`oa_reactdiff.model.leftnet.LEFTNet`** (saved because [`pl_trainer.py:141`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L141) calls `self.save_hyperparameters()` and `model=LEFTNet` is a class object!)
- **PyTorch 2.4+ / 2.6+ impact:**
  - On `torch 2.4.0+cu124` (installed on the single-GPU Linux host), `torch.load` defaults to `weights_only=False` with a `FutureWarning`; **`weights_only=True` fails** with `pickle.UnpicklingError` on `GLOBAL oa_reactdiff.model.leftnet.LEFTNet` (requiring either `weights_only=False` or `torch.serialization.add_safe_globals([LEFTNet])` on PyTorch 2.6+ where `weights_only=True` became the default).
  - Furthermore, `DDPMModule.load_from_checkpoint` will fail to import `oa_reactdiff.model.leftnet.LEFTNet` unless `oa_reactdiff` is importable on `sys.path`, AND [`pl_trainer.py`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py) uses **PyTorch Lightning 1.8.6 APIs removed in Lightning 2.x** (`validation_epoch_end` at `:369`, `training_epoch_end` at `:377`, `configure_gradient_clipping(self, optimizer, optimizer_idx, ...)` at `:384`).

---

## 2. Hardcoded Vocabulary, Charge, Feature, Fragment, and Graph Assumptions

### 2.1 Verified Real `bh-pilot` Element Set, Formal Charges, and Atom Counts

Verified read-only across all **`4,117` records** in `units_dataset_pilot_full_clean` (`units_records.jsonl` `symbols` + all `4,117` RDKit `.sdf` files; `3,092` train / `553` val / `472` test):

- **Exact element count = `12` (NOT 13 — Boron `B` (`Z=5`) is completely absent, `0` atoms across all splits):**

| Z | Element | Total Atoms | Records (of 4,117) | Split Records (`tr / va / te`) | Per-Atom Formal Charges (from SDFs) | In Pretrained TS1x Vocab? |
|---:|---|---:|---:|---|---|---|
| 1 | `H` | 233,400 | 4,117 | `3,092 / 553 / 472` | `{0: 233,400}` | Yes (`idx 0`) |
| 6 | `C` | 186,030 | 4,117 | `3,092 / 553 / 472` | `{0: 182,154, -1: 3,876}` | Yes (`idx 1`) |
| 7 | `N` | 13,846 | 3,742 | `2,811 / 515 / 416` | `{0: 12,447, -1: 1,385, +1: 14}` | Yes (`idx 2`) |
| 8 | `O` | 7,740 | 3,068 | `2,219 / 464 / 385` | `{0: 7,291, -1: 449}` | Yes (`idx 3`) |
| 9 | `F` | 3,214 | 1,006 | `704 / 153 / 149` | `{0: 3,214}` | Yes (`idx 4`, unused in TS1x) |
| 14 | `Si` | 95 | 87 | `61 / 8 / 18` | `{0: 95}` | **NO** |
| 15 | `P` | 4,437 | 3,867 | `2,898 / 553 / 416` | `{0: 4,437}` | **NO** |
| 16 | `S` | 572 | 533 | `399 / 63 / 71` | `{0: 572}` | **NO** |
| 17 | `Cl` | 1,195 | 1,005 | `742 / 184 / 79` | `{0: 492, -1: 703}` | **NO** |
| 35 | `Br` | 1,485 | 1,477 | `1,154 / 125 / 198` | `{-1: 1,431, 0: 54}` | **NO** |
| 46 | `Pd` | 3,975 | 3,975 | `2,978 / 536 / 461` | `{+2: 3,876, 0: 99}` | **NO** |
| 53 | `I` | 169 | 169 | `128 / 24 / 17` | `{-1: 166, 0: 3}` | **NO** |

- **Molecular total charges & spin multiplicity:**
  - Total charge distribution: `{0: 3,617, -1: 372, +1: 128}` (test split: `{0: 421, -1: 49, +1: 2}`).
  - Spin multiplicity: `{1: 4,117}` (all closed-shell singlets).
  - Per-atom formal charges overall: `{0: 444,258, -1: 8,010, +2: 3,876, +1: 14}` (zwitterionic / ionic Pd(II) representations with `Pd(+2)`, carbanion/NHC/aryl `C(-1)`, anionic halides `Cl/Br/I(-1)`, amido `N(-1)`, alkoxide `O(-1)`).
- **Atom counts (`n_atoms` per single complex):**

| Subset | Count | Min | p25 | Median | Mean | p75 | p90 | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **All `bh-pilot`** | 4,117 | 22 | 90 | **110** | 110.80 | 131 | 151 | **164** | 184 | **224** |
| `train` | 3,092 | 22 | 89 | 109 | 110.38 | 131 | 151 | 164 | 187 | **224** (`DEP-TS-MTBD`) |
| `val` | 553 | 26 | 97 | 114 | 115.51 | 136 | 153 | 163.4 | 177 | **190** |
| `test` | 472 | 52 | 89 | **107** | 107.99 | 125 | 144 | **154** | 173 | **186** (`DEP-TS-MTBD`) |
| TS classes (`is_ts=True`) | 2,193 | 38 | — | 91–140 | — | — | — | 137–184.6 | — | **224** (`OA-TS` max 171, `RE-TS`/`BHE-TS` 196, `DEP-TS-tBuO` 208, `DEP-TS-MTBD` 224) |
| Intermediates (`is_ts=False`) | 1,924 | 22 | — | 65.5–117 | — | — | — | 94–161 | — | **196** (`L` 113, `LPd` 114, `OA` 171, `amine_adduct` 194, `amido` 196) |

- **Critical structural mismatch to note for planning:** `units_dataset_pilot_full_clean` contains **single-structure conformers** (`2,193` TS + `1,924` intermediates; test split `472` = `250` TS + `222` intermediates), NOT balanced `(R, TS, P)` elementary-reaction triples. Even where `paired_graph_id` is populated (`1,092` records; `961` resolved within dataset), `same_natoms` is **`False` on 961 / 961 pairs** (e.g., `amido` paired with `DEP-TS-MTBD` which adds the MTBD base). Multi-fragment `(R, TS, P)` inpainting requires constructing stoichiometric `(R, TS, P)` triples externally; single-complex generation can use `only_ts=True` (1 fragment).

### 2.2 Complete Audit of Hardcoded Codebase Assumptions

| Category | File & Line(s) | Exact Hardcoded Assumption | Failure Mode on `bh-pilot` |
|---|---|---|---|
| **Element vocabulary** | [`oa_reactdiff/dataset/base_dataset.py:8-15,159`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/base_dataset.py#L8-L15) | `ATOM_MAPPING = {1:0, 6:1, 7:2, 8:3, 9:4}`, `n_element = 5` (imported in [`transition1x.py:5-7`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/transition1x.py#L5-L7) & [`qm9.py:4-6`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/qm9.py#L4-L6)) | `KeyError` on all 7 new elements (`Si, P, S, Cl, Br, Pd, I`) |
| **Hardcoded feature slice `3+5+1=9`** | [`oa_reactdiff/diffusion/en_diffusion.py:365-367`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L365-L367) | `z_t = [_z_t[:, : 3 + 5 + 1] for _z_t in z_t]` in `log_pxh_given_z0_without_constants` | **Silent tensor truncation** when `num_elements > 5` (drops elements `>= 5` and reads wrong column as `charge` -> shape mismatch or corrupted VLB/L0 loss) |
| **Hardcoded `node_nfs - 4` decode** | [`oa_reactdiff/diffusion/en_diffusion.py:699`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L699) | `F.one_hot(torch.argmax(cat_0[ii], dim=1), self.node_nfs[ii] - 4)` | Assumes `3 (pos) + 1 (Z) = 4` non-categorical cols; breaks if a separate formal-charge column is added |
| **Hardcoded XYZ decoder & `3+5+1` slice** | [`oa_reactdiff/utils/sampling_tools.py:66-125`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/sampling_tools.py#L66-L125) | `C2A = {1:'H', 6:'C', 7:'N', 8:'O', 9:'F'}`, `ele = ele[: 3 + 5 + 1]`, `assemble_sample_inputs` hardcodes 5-element dicts & `range(3)` | `KeyError` when writing XYZ for any element outside H/C/N/O/F; truncates expanded `xh` |
| **Bond/valence tables** | [`oa_reactdiff/utils/bond_analyze.py:6-231`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/bond_analyze.py#L6-L231), [`sampling_tools.py:39`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/sampling_tools.py#L39) | `bonds1` & `allowed_bonds` lack `Pd`; `check_stability` raises `KeyError("only qm9 is allowed!")` | Unusable for organometallic validation |
| **`charge` = atomic number `Z`, NOT formal charge** | [`base_dataset.py:165-204`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/base_dataset.py#L165-L204), [`rmsd.py:18`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/analyze/rmsd.py#L18), [`evaluate/utils.py:105`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/utils.py#L105) | `"charge"` slot stores integer atomic number `Z` (`1..53`); `xh2pmg` reads `xh[:, -1].long()` as `Molecule(species=...)` | No representation for formal charges (`Pd +2`, `C -1`, halides `-1`) or molecular total charge (`-1, 0, +1`); normalizing `Z` to float breaks `xh[:, -1].long()` and `h0 = _xh_fixed[:, 3:].long()` at [`en_diffusion.py:725`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L725) |
| **`unnormalize` index bug** | [`oa_reactdiff/diffusion/en_diffusion.py:689-695`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L689-L695) | Passes fragment index `ii` (`0,1,2`) instead of feature index `0, 1, 2` to `self.normalizer.unnormalize(..., ii)` | Masked when `norm_values=(1,1,1)`, **silently corrupts outputs** whenever `norm_values` is non-uniform (e.g. scaling `Z` by 53) |
| **`node_nfs` double-counting `pos_dim`** | [`oa_reactdiff/trainer/pl_trainer.py:216-219`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L216-L219) | `(self.ddpm.pos_dim + self.ddpm.node_nfs[ii]) * size` when `not self.pos_only` | `node_nfs[ii]` already includes `pos_dim=3`; denominator is `3 + (3+V+1)` instead of `3+V+1` if `pos_only=False` |
| **`node_nfs`, `in_node_nf`, `embed_dim`** | [`pl_trainer.py:61-65`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L61-L65), [`_base.py:44-112`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dynamics/_base.py#L44-L112), [`train_ts1x.py:99-103`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py#L99-L103) | `node_nfs = [9, 9, 9]` (`3 + 5 + 1`); `in_node_nf = in_hidden_channels = 8`; `embed_dim = 8 - 1 (time) - 1 (cond) = 6`; encoder MLP `D_h -> 2*D_h -> embed_dim` | `embed_dim = 6` compresses a 12-to-15-dim node feature vector through a 6-dim bottleneck if preserving `in_hidden_channels=8` |
| **Fragment count `num_fragments=3`** | [`transition1x.py:85`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/dataset/transition1x.py#L85), [`train_ts1x.py:102`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py#L102), [`sampling_tools.py:106,130`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/sampling_tools.py#L106-L135), [`evaluate/utils.py:92-105`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/utils.py#L92-L105) | `fragment_names = ['R', 'TS', 'P']`, `n_fragments = 3`, `frag_fixed = [0, 2]`, `idx = 1` for TS | `DDPMModule` itself is parameterized by `len(fragment_names)`, but `evaluate/`, `sampling_tools.py`, and `ProcessedTS1x` assume 3 fragments |
| **Unused `edge_cutoff`, no `max_num_neighbors`, fully connected `O(N^2)` edges** | [`en_diffusion.py:70,510,722`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L70), [`_graph_tools.py:8-35`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/_graph_tools.py#L8-L35), [`leftnet.py:748-856`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/model/leftnet.py#L748-L856) | `edge_cutoff` is stored on `BaseDynamics` (`_base.py:59`) and **never passed** to `get_edges_index`; `get_edges_index` builds all `3N(3N-1)` pairs; `LEFTNet.forward()` only masks geometric inputs with `dist < cutoff` (`10.0 Å`) while running all 6 `GCLMessage` and `EquiMessage` layers over **every** edge; no `max_num_neighbors` exists anywhere | **Catastrophic `O(N^2)` VRAM blowup** on `bh-pilot` (`450,912` edges for `N=224` vs. `~2,070` for a 15-atom TS1x triple — **218x more edges**) |
| **Python loop `assemble_nodemask` & `legacy=True` frame** | [`oa_reactdiff/model/leftnet.py:676-690,755-761,813`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/model/leftnet.py#L676-L690) | Sequential `for center in range(pos.size(0)):` with GPU `torch.where` sync on every forward pass; `legacy=True` averages `pos_frame` across all `edge_index` neighbors (including inter-fragment!) in `self.vec(pos_frame, edge_index)` (`:813`) | `4.8–8.5 ms` Python/sync overhead per step; non-trivial multi-component COM drift if a ligand exceeds `cutoff=10 Å` with gaps |
| **RMSD evaluation crashes on NumPy 1.25+ & ignores `same_order`** | [`oa_reactdiff/analyze/rmsd.py:37,64`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/analyze/rmsd.py#L37-L64) | Calls removed `np.math.factorial(c)` (crashes on `numpy 1.26.4` in host env); `pymatgen_rmsd` accepts `same_order` but never forwards it to `rmsd_core` (`:64`) | `batch_rmsd` throws `AttributeError` and silently returns `1.0` (`except: rmsd = 1.0` at `:96-97`!), masking all eval metrics |

---

## 3. 46 GB VRAM, Throughput Scaling, and Stochastic Inpainting Cost

### 3.1 Exact Node and Edge Counts on Real `bh-pilot` 3D Geometries

Measured directly on real 3D coordinates from `units_dataset_pilot_full_clean/xyzs/` for representative complexes across the size distribution (assuming a stoichiometric 3-fragment `(R, TS, P)` triple of `3N` total nodes):

| Representative Complex (`ts_class`) | `N` (1 frag) | `3N` (triple) | Max Diam (Å) | Dense All-Pairs `3N(3N-1)` | Intra Dense `3N(N-1)` | Inter Dense `6N^2` | Pruned Intra `r<=10 Å` + `1:1` Inter (`6N`) | Pruned Intra `r<=5 Å` + `1:1` Inter (`6N`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Transition1x typical (`N=15` ref) | 15 | 45 | ~5–7 | `1,980` | `630` | `1,350` | `~720` | `~540` |
| `bh-pilot` test median (`amido`) | 107 | 321 | 14.86 | `102,720` | `34,026` | `68,694` | `30,252` (`3.4x` less) | `10,008` (`10.3x` less) |
| `bh-pilot` overall median (`amine_adduct`) | 110 | 330 | 14.94 | `108,570` | `35,970` | `72,600` | `30,762` (`3.5x` less) | `10,212` (`10.6x` less) |
| `bh-pilot` overall p95 (`amido`) | 164 | 492 | 20.84 | `241,572` | `80,196` | `161,376` | `50,022` (`4.8x` less) | `15,444` (`15.6x` less) |
| `bh-pilot` ~170 ref (`amine_adduct`) | 170 | 510 | 18.65 | `259,590` | `86,190` | `173,400` | `63,882` (`4.1x` less) | `18,354` (`14.1x` less) |
| `bh-pilot` test max (`DEP-TS-MTBD`) | 186 | 558 | 23.04 | `310,806` | `103,230` | `207,576` | `67,266` (`4.6x` less) | `19,680` (`15.8x` less) |
| `bh-pilot` train max (`DEP-TS-MTBD`) | 224 | 672 | 25.39 | `450,912` | `149,856` | `301,056` | `94,884` (`4.8x` less) | `25,770` (`17.5x` less) |
| **Sum over all 472 test records** | **50,971** | **152,913** | — | **`52,226,322`** | `17,374,474` | `34,851,848` | **`14,702,166`** (`3.55x` less) | **`4,954,026`** (`10.54x` less) |

### 3.2 Measured & Analytical VRAM Scaling on 1x RTX 5880 Ada (`44.40 GiB` Usable)

**Methodology:** Read-only hardware profiling on the target single-GPU Linux host (`RTX 5880 Ada`, `44.40 GiB` total VRAM, PyTorch `2.4.0+cu124`, PyG `2.7.0`, without modifying the existing Python venv) executing the verbatim [`LEFTNet`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/model/leftnet.py) (`num_layers=6, hidden_channels=196, num_radial=96, in_hidden_channels=8`, `10,644,747` params) with `AdamW(amsgrad=True)` on real `bh-pilot` 3D geometries and a pure-PyTorch `torch_geometric.utils.scatter` shim. No training or accuracy evaluation was performed. Numbers marked **`[measured]`** are direct `torch.cuda.max_memory_allocated()` / `reserved()` readings; numbers marked **`[analytical]`** extrapolate from the tight empirical linear VRAM-per-edge law observed across all measured points (`R^2 > 0.999`).

**Static memory overhead (negligible — `< 0.6%` of 44.40 GiB):**
- Weights (`fp32`): `40.63 MiB`; gradients (`fp32`): `40.61 MiB`; `AdamW(amsgrad=True)` (`3×` states): `121.50 MiB`; optional `ModelEmaV2`: `40.63 MiB` -> **`~0.24 GiB` total**.

**Empirical per-edge activation VRAM law (drives `> 99%` of VRAM):**

| Mode | Precision | Layer Checkpointing | Measured Allocated Slope | Measured Reserved Slope | Idle `44.40 GiB` Edge Ceiling (`E_max`) | Max Dense `N` at `bz=1` (`3N(3N-1) <= E_max`) |
|---|---|---|---:|---:|---:|---:|
| Training (fwd+bwd+AdamW) | `fp32` | No | **`367 KiB/edge`** `[measured]` | **`413 KiB/edge`** `[measured]` | `~112,000` edges | **`N <= 112`** (drops ~46% of `bh-pilot`!) |
| Training (fwd+bwd+AdamW) | `bf16` autocast | No | **`204 KiB/edge`** `[measured]` | **`228 KiB/edge`** `[measured]` | `~204,000` edges | **`N <= 150`** (OOM on p95, `170`, `186`, `224`) |
| Training (fwd+bwd+AdamW) | `fp32` | Yes (6 layers) | **`222 KiB/edge`** `[measured]` | **`265 KiB/edge`** `[measured]` | `~175,000` edges | **`N <= 139`** (OOM on p95, `170`, `186`, `224`) |
| Training (fwd+bwd+AdamW) | `bf16` autocast | Yes (6 layers) | **`130 KiB/edge`** `[measured]` | **`158 KiB/edge`** `[measured]` | `~295,000` edges | **`N <= 181`** (fits p95 & `170`, OOM on `186`/`224`) |
| Inference (`torch.no_grad`) | `fp32` | N/A | **`46.5 KiB/edge`** `[measured]` | **`52.4 KiB/edge`** `[measured]` | `~880,000` edges | **`N <= 313`** (fits all `bh-pilot` at `bz=1`) |
| Inference (`torch.no_grad`) | `bf16` autocast | N/A | **`26.6 KiB/edge`** `[measured]` | **`34.2 KiB/edge`** `[measured]` | `~1,360,000` edges | **`N <= 389`** (fits all `bh-pilot` at `bz=1..3`) |

> **Why per-layer checkpointing only cuts `LEFTNet` training VRAM by ~37–40% (not 6x):** Before the 6-layer loop ([`leftnet.py:764-808`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/model/leftnet.py#L764-L808)), `LEFTNet.forward` constructs edge-level tensors over all `E` edges (`scalarization`, `frame [E,3,3]`, `radial_emb [E,96]`, `f [E,196]`, `scalrization1/2 [E,3,196]`, `edgeweight [E,684]`) that remain live for backward alongside the active recomputed layer (`edge_mlp` input `[E,1076]`, `dir_proj [E,588]`, `EquiMessage` `vec_j [E,3,196]`). Checkpointing the pre-layer edge block as well saves another ~30–40 KiB/edge in `bf16`, still leaving `N=224` dense (`E=450,912`) tight/OOM.

#### Training Peak VRAM & Feasible Batch Sizes (`bz` / Gradient Accumulation)

| Complex (`N` / `3N`) | Dense `fp32` (`bz=1`) | Dense `bf16` (`bz=1`) | Dense `bf16 + Ckpt` (`bz=1`) | Pruned `r<=10 Å + 1:1` `fp32` (`bz=1`) | Pruned `r<=10 Å + 1:1` `bf16` (`bz=1`) | Pruned `r<=5 Å + 1:1` `fp32` (`bz=1` / `bz=4`) |
|---|---:|---:|---:|---:|---:|---:|
| **Median `110`** (`330`) | **`38.03` / `42.96 GiB`** `[measured]` (`637 ms`) | **`21.27` / `23.85 GiB`** `[measured]` (`bz=2`: `42.33 GiB`) | **`13.70` / `16.53 GiB`** `[measured]` (`bz=2`: `27.21 GiB`) | **`11.08` / `12.46 GiB`** `[measured]` (`bz=2`: `21.86 GiB`) | **`6.25` / `6.97 GiB`** `[measured]` (`bz<=5`) | **`3.90 GiB`** / **`15.07 GiB`** `[measured]` (`bz<=9`) |
| **p95 `164`** (`492`) | **OOM** (`~84.5 GiB` `[analytical]`) | **OOM** (`~47.0 GiB` `[analytical]`) | **`30.24` / `36.43 GiB`** `[measured]` | `~17.8 GiB` `[analytical]` | **`10.00` / `11.19 GiB`** `[measured]` (`bz<=3`) | **`5.81 GiB`** `[measured]` / `~22.5 GiB` `[analytical]` |
| **Ref `170`** (`510`) | **OOM** (`~90.9 GiB` `[analytical]`) | **OOM** (`~50.5 GiB` `[analytical]`) | `~32.5` / `39.1 GiB` `[analytical]` | **`22.63` / `25.23 GiB`** `[measured]` | **`12.69` / `13.99 GiB`** `[measured]` (`bz<=2`) | `~6.8 GiB` / **`26.73 GiB`** `[measured]` |
| **Test max `186`** (`558`) | **OOM** (`~108.8 GiB` `[analytical]`) | **OOM** (`~60.5 GiB` `[analytical]`) | **OOM** (`~38.9` / `46.8 GiB` `[analytical]`) | **`23.80` / `26.61 GiB`** `[measured]` | **`13.35` / `14.82 GiB`** `[measured]` (`bz<=2`) | **`7.32 GiB`** / **`28.68 GiB`** `[measured]` |
| **Train max `224`** (`672`) | **OOM** (`~157.8 GiB` `[analytical]`) | **OOM** (`~87.7 GiB` `[analytical]`) | **OOM** (`~56.0 GiB` `[analytical]`) | **`33.43` / `37.40 GiB`** `[measured]` | `~18.7 GiB` `[analytical]` (`bz<=2`) | `~9.3 GiB` / `~36.5 GiB` `[analytical]` |

*(Format: `allocated / reserved GiB` where both are shown. Upstream Transition1x trained with `bz=14` on `N<=23`; to match effective batch size `14–16` on `bh-pilot`, use **dynamic edge-budget batching** — e.g., cap batch at `E_batch <= 120,000` in `r<=10 Å` `bf16` — plus `accumulate_grad_batches = 4..8`.)*

**Precision caveat discovered during GPU profiling:**
- Although RTX 5880 Ada natively supports `bf16` tensor cores (`torch.cuda.is_bf16_supported() == True`), `bf16` autocast ran **`2.4x–4.0x` slower than `fp32`** in pure-PyTorch PyG `scatter` (`612.6 ms` vs. `252.2 ms` at `median_110` inference; `5,507 ms` vs. `1,377 ms` at `train_max_224`) because PyTorch 2.4's generic `bfloat16` `scatter_add` atomic fallback is unoptimized on GPU.
- **Remediation:** Install compiled `torch-scatter` for CUDA 12.4, OR cast `scatter` inputs to `fp32` inside `bf16` autocast (keeping the large `[E, 1076]` / `[E, 684]` MLP activations in `bf16` while running `scatter` in `fp32`).

### 3.3 Stochastic Inpainting Mechanics & Wall-Clock Projections (`472`-Record Test Split)

**Exact inpainting mechanics in [`oa_reactdiff/diffusion/en_diffusion.py:708-856`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L708-L856) and [`_schedule.py:210-232`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/_schedule.py#L210-L232):**
- Training uses `T = 5000` (`cosine`), whereas sampling/inpainting swaps in `sampling_schedule` with **`T = 150` (`polynomial_2`, `precision=1e-5`)** ([`pl_trainer.py:130-137,280-285`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L130-L137), [`demo.py:274-289`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/demo.py#L274-L289)) or **`T = 250`** ([`evaluate_ts_w_rp.py:26`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/evaluate/evaluate_ts_w_rp.py#L26)).
- `inpaint()` uses RePaint harmonization (`get_repaint_schedule(resamplings, jump_length, timesteps)`): each segment denoises `n_denoise_steps` steps (1 `LEFTNet` NFE per step), then jumps forward `jump_length` steps via `sample_p_zt_given_zs`, repeated `resamplings` times per window, followed by **`+1` final `sample_p_xh_given_z0` NFE**.
- **Exact NFE counts verified from `_schedule.get_repaint_schedule`:**

| Repo Preset / Script | `T` | `resamplings` (`r`) | `jump_length` (`j`) | Loop NFEs | **Total NFEs / Sample** | Multiplier vs `T` |
|---|---:|---:|---:|---:|---:|---:|
| Fast no-resampling | 150 | 1 | 1 | 150 | **151** | `1.01×` |
| `generate_confidence_sample.py` CLI default | 150 | 2 | 2 | 298 | **299** | `1.99×` |
| `demo.py:337` & `pl_trainer.py:277` (`eval_inplaint_batch`) | 150 | 5 | 5 | 730 | **731** | `4.87×` |
| `evaluate_ts_w_rp.py` CLI default | 250 | 5 | 5 | 1,230 | **1,231** | `4.92×` |
| `run_eva_ts_e_rp.sh` (paper eval script) | 150 | 10 | 10 | 1,410 | **1,411** | `9.41×` |
| `run_confidence_sample.sh` | 150 | 15 | 15 | 2,040 | **2,041** | `13.61×` |

**Measured single-step `fp32` inference latencies on RTX 5880 Ada:**
- Dense all-pairs: `median_110` (`E=108,570`) `bz=1`: **`252.2 ms`** (`4.88 GiB`), `bz=4`: **`1,046.9 ms`** (`19.31 GiB`, `262 ms`/triple), `bz=8`: **`2,165.5 ms`** (`38.54 GiB`, `271 ms`/triple); `p95_164` (`E=241,572`) `bz=1`: **`781.0 ms`** (`10.75 GiB`), `bz=2`: **`1,543.2 ms`** (`21.45 GiB`); `ref_170` (`E=259,590`) `bz=1`: **`984.6 ms`** (`11.57 GiB`); `test_max_186` (`E=310,806`) `bz=2`: **`1,914.0 ms`** (`27.58 GiB`, `957 ms`/triple); `train_max_224` (`E=450,912`) `bz=1`: **`1,376.5 ms`** (`20.04 GiB`).
- Steady-state `fp32` GPU cost is **`~2.5–3.1 ms` per `1,000` edges** (mean **`~2.75 ms / 1k edges`** weighted across test sizes; batching multiple triples up to `~600k–800k` edges keeps GPU utilization flat with no superlinear speedup because kernels are already compute/memory-bandwidth saturated at `E >= 100k`).
- Radius-pruned `fp32` (`bz=1`): `r<=10 Å + 1:1 inter` (`median_110`: **`95.7 ms`**, `p95_164`: **`156.2 ms`**, `test_max_186`: **`247.0 ms`**, `train_max_224`: **`359.9 ms`** -> `~3.4 ms / 1k edges`); `r<=5 Å + 1:1 inter` (`p95_164`: **`63.2 ms`**, `test_max_186`: **`52.5 ms`**, `train_max_224`: **`112.8 ms`** -> `~3.6 ms / 1k edges`, where `assemble_nodemask` Python loop is `~10–15%` of total step time).

#### Projected Wall-Clock Time Over All `472` Test Records (`fp32`, Single RTX 5880 Ada)

Using exact test-split edge sums (`Σ E_dense = 52,226,322`; `Σ E_r10 = 14,702,166`; `Σ E_r5 = 4,954,026`) and measured per-1k-edge GPU latency (`1 NFE across 472 triples` = **`~144 s`** dense, **`~50 s`** `r<=10 Å`, **`~18 s`** `r<=5 Å`, assuming dynamic edge-budget batching without `assemble_nodemask` refactor):

| Graph Construction | RePaint Config (NFEs) | 1 NFE (472 triples) | **1-Shot** (472) | **5-Shot** (2,360) | **10-Shot** (4,720) | **20-Shot** (9,440) |
|---|---|---:|---:|---:|---:|---:|
| **Dense all-pairs (upstream)** | `T=150, r=1, j=1` (`151`) | `~144 s` | **6.0 h** | 30.2 h (`1.3 d`) | 60.4 h (`2.5 d`) | 120.8 h (`5.0 d`) |
| **Dense all-pairs (upstream)** | `T=150, r=5, j=5` (`731`) | `~144 s` | **29.2 h (`1.2 d`)** | 146 h (`6.1 d`) | 292 h (`12.2 d`) | 585 h (`24.4 d`) |
| **Dense all-pairs (upstream)** | `T=150, r=10, j=10` (`1,411`) | `~144 s` | **56.4 h (`2.4 d`)** | 282 h (`11.8 d`) | 564 h (`23.5 d`) | 1,129 h (`47.0 d`) |
| **Pruned `r<=10 Å + 1:1 inter`** | `T=150, r=1, j=1` (`151`) | `~50 s` | **2.1 h** | 10.5 h | 21.0 h | 41.9 h (`1.7 d`) |
| **Pruned `r<=10 Å + 1:1 inter`** | `T=150, r=5, j=5` (`731`) | `~50 s` | **10.2 h** | 50.8 h (`2.1 d`) | 101.5 h (`4.2 d`) | 203.1 h (`8.5 d`) |
| **Pruned `r<=5 Å + 1:1 inter`** | `T=150, r=1, j=1` (`151`) | `~18 s` | **45 min** | 3.8 h | 7.6 h | 15.1 h |
| **Pruned `r<=5 Å + 1:1 inter`** | `T=150, r=5, j=5` (`731`) | `~18 s` | **3.7 h** | 18.3 h | 36.6 h (`1.5 d`) | 73.1 h (`3.0 d`) |

*(Note: In `bh-pilot` test split, `250 / 472` records are `is_ts=True`. Evaluating TS-only records scales wall time by `250 / 472 = 0.53×`. In `train_ts1x.py`, `eval_inplaint_batch` runs inside `training_step` and `validation_step` every `eval_epochs=10` at `T=150, r=5, j=5` — on `bh-pilot`, even a single validation batch of 4 triples adds `~12 min` per eval check and should be disabled or lowered to `r=1` during training.)*

---

## 4. Concrete Adaptation Options for HITL Decision

### 4.1 Feature Representation Decision (Prerequisite to All Arms)

Before choosing Arm A/B/C, fix the node feature schema `D_h = node_nf - 3`:
- **Recommended vocabulary:** `12` verified `bh-pilot` elements `{H, C, N, O, F, Si, P, S, Cl, Br, Pd, I}` (or `13` with `B` reserved if future Buchwald–Hartwig/Suzuki datasets include boronates — zero cost to reserve 1 slot now).
- **Recommended per-node feature vector (`pos_only=True`):**
  - `one_hot` (`12` or `13` dims) + **normalized atomic number `Z / 53.0`** (1 dim, float) + **per-atom formal charge** (1 dim, e.g., `fc / 2.0` or one-hot `{-1, 0, +1, +2}`) -> `D_h = 14` or `15` (`node_nfs = [17, 17, 17]` or `[18, 18, 18]`), plus **molecular total charge** in `conditions` (`condition_nf = 1`, which is ALREADY wired as a 1-dim tensor filled with zeros in Transition1x!).
  - Must fix [`en_diffusion.py:365`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L365) (remove `: 3 + 5 + 1`), [`en_diffusion.py:689-699`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L689-L699) (fix `unnormalize` index `ii -> 0,1,2` and `node_nfs - 4`), [`en_diffusion.py:725`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L725) (remove `.long()` truncation on `h0`), [`sampling_tools.py`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/utils/sampling_tools.py), and [`rmsd.py:37,64`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/analyze/rmsd.py#L37-L64).

### 4.2 Side-by-Side Comparison of Adaptation Arms

| Dimension | **Arm A: Vocab-Expanded Partial Transfer (Embedding Surgery)** | **Arm B: 2-Stage Warmup (Frozen Backbone -> Full Fine-Tune)** | **Arm C: Clean Training From Scratch (w/ Graph & Arch Fixes)** |
|---|---|---|---|
| **Pretrained weights reused** | **224 / 248 tensors** (`10,644,747` LEFTNet params + `192` RBF buffers = **`99.991%`** of trainable params) | Same **224 / 248 tensors** as Arm A; Stage 1 freezes LEFTNet, Stage 2 unfreezes all | **0%** (fresh Kaiming/Xavier init) |
| **Exact tensors requiring surgery** | Only `24` tensors (`972` params): `ddpm.dynamics.encoders.{0,1,2}.mlp.{0,1}.linear.{weight,bias}` and `decoders.{0,1,2}.mlp.{0,1}.linear.{weight,bias}` | Same `24` tensors (`encoders` + `decoders`) | None (native shapes everywhere) |
| **Exact resized shapes** (for `V=12`, `Z`, `fc` -> `D_h=14`, `embed_dim=6`) | `encoders.{i}.mlp.0`: `(12,6),(12,)` -> **`(28,14),(28,)`**; `encoders.{i}.mlp.1`: `(6,12),(6,)` -> **`(6,28),(6,)`**; `decoders.{i}`: `(12,6),(6,12)` -> **`(28,6),(14,28)`** (`3,612` total enc+dec params) | Same as Arm A | Free to widen `in_hidden_channels` (e.g., `16–32`), reduce `hidden_channels=128`, `num_layers=4`, drop dead `legacy` layers |
| **Surgery initialization recipe** | Block-copy pretrained `(12,6)` into `W_0[:12, [0,1,2,3,4,12]]` (preserving `H,C,N,O,F,Z`), zero-init or heavy-atom-mean-init new element columns `5..11` (`Si..I`) + small `1e-2` init for `fc`; copy `(6,12)` into `W_1[:, :12]` and zero-init `W_1[:, 12:]` -> **step-0 output on H/C/N/O/F is mathematically identical to pretrained ckpt** | Same surgery init as Arm A; train `encoders` (+ optionally `embedding` / `neighbor_emb`, `~7.1k` params) for 5–20 epochs before unfreezing | Standard PyTorch init |
| **Domain-shift risk** | **Medium-High:** Pretrained weights learned organic `H/C/N/O` `N<=23` geometries on dense graphs. Changing graph topology (pruning to `r<=10 Å + 1:1 inter`) shifts `GCLMessage` & `EquiMessage` degree distributions (`deg 139` vs `deg 15`), so **full fine-tuning is still required** | **Lower initial gradient shock** than Arm A (prevents random `encoders` gradients from corrupting pretrained `message_layers` in early steps); **pure frozen-backbone alone is insufficient** (no Pd/P/halogen physics in TS1x) | **Zero negative transfer**, native sparse graph & `bf16`-clean kernels; higher risk of overfitting on `3,092` train complexes (`~1/3` of TS1x's `9,000` reactions) without strong regularization/augmentation |
| **46 GB VRAM compatibility** | **Requires graph pruning (`r<=10 Å + 1:1 inter`)** or `bf16 + ckpt` (latter still OOMs on `N>180`). With `r<=10 Å + 1:1 inter`, fits all `bh-pilot` up to `N=224` | Same VRAM constraints as Arm A during Stage 2; Stage 1 fits easily in `fp32` if `LEFTNet` runs under `no_grad`? *(No — `encoders` sit BEFORE `LEFTNet`, so backward still flows through `LEFTNet`! Stage 1 has the **same activation VRAM** as full fine-tuning!)* | **Best VRAM & speed:** dropping `H=196->128, L=6->4` + `r<=10 Å` cuts training VRAM by `~3–4×` (`N=224` fits at `bz=2–4`) and 1-shot test inpaint to `< 3–4 h` |
| **Recommended role** | Strongest baseline **if** keeping `LEFTNet(L=6, H=196)` architecture + pruned graph | **Preferred transfer protocol over raw Arm A** (short 5–10 epoch encoder warmup with discriminative LR: `5e-4` encoders, `5e-5` backbone) | **Strongest long-term / compute-optimal arm** if dense-to-sparse distribution shift degrades transfer OR if training single-complex `only_ts=True` |

> **Subtle architectural trap in Arm B (Frozen Backbone):** Because `ddpm.dynamics.encoders` are the **first** layers before `LEFTNet`, freezing `LEFTNet` (`requires_grad=False`) saves optimizer state (`121 MiB`) and weight gradients (`40 MiB`), **NOT activation memory** — autograd must still save all `LEFTNet` edge activations to backpropagate into `encoders`! Thus frozen-backbone warmup does **not** solve the 46 GB VRAM wall; graph pruning is still mandatory.

### 4.3 Concrete Engineering Pitfalls to Avoid (EMA, Optimizer, Scheduler, Lightning, Normalization)

1. **EMA decay inversion & checkpoint load crash (`oa_reactdiff/trainer/ema.py`):**
   - Fix [`ema.py:27`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/ema.py#L27): `self.decay = decay` (not `1.0 - decay`), or pass `decay=1e-3` so `ModelEmaV2` actually gets `0.999`.
   - Do **not** restore `callbacks['EMACallback']` from `pretrained-ts1x-diff.ckpt` after vocabulary surgery: `EMACallback.load_state_dict` (`ema.py:81-83`) runs `strict=True` and also silently skips loading if `self.ema is None` (before `on_fit_start`). Always initialize a fresh `ModelEmaV2` from the post-surgery model.
2. **Optimizer state & LR override trap:**
   - Never pass `pretrained-ts1x-diff.ckpt` to Lightning's `Trainer.fit(..., ckpt_path=...)`: `optimizer_states[0]` contains `240` tensors with `(12, 6)` encoder shapes (guaranteed shape mismatch crash), stale Transition1x `max_exp_avg_sq` second moments (`amsgrad=True`), and `lr = 5e-4` overriding `optimizer_config["lr"] = 1e-6`. Load **only `state_dict`** via `torch.load(..., weights_only=False)`, apply surgery, load into a newly instantiated `DDPMModule`, and start a **fresh optimizer**.
3. **`ReduceLROnPlateau` & `LR_SCHEDULER` pitfalls (`oa_reactdiff/trainer/pl_trainer.py`):**
   - `LR_SCHEDULER` ([`pl_trainer.py:45-48`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L45-L48)) only registers `"cos"` (`CosineAnnealingWarmRestarts`) and `"step"` (`StepLR`).
   - Adding `ReduceLROnPlateau` cannot use `return [optimizer], [scheduler]` ([`pl_trainer.py:149`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L149)): Lightning requires `{"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val-totloss", "interval": "epoch", "frequency": 1}}`.
   - Avoid `limit_val_batches=20` ([`train_ts1x.py:209`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/train_ts1x.py#L209)) with `ReduceLROnPlateau` — stochastic `t ~ Uniform(1, T)` diffusion loss over a small subset of validation batches has high variance and triggers premature LR collapse (use full val set + fixed-timestep stratified validation loss or cosine decay with warmup).
4. **PyTorch Lightning 1.8.6 -> 2.x & PyTorch 2.4+ migration:**
   - The host environment has `torch 2.4.0+cu124` and **no** `pytorch-lightning` installed. If installing Lightning `2.x` in a dedicated env, update [`pl_trainer.py`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py): replace `validation_epoch_end` / `training_epoch_end` with `on_validation_epoch_end` / `on_train_epoch_end` (accumulating step outputs on `self`), drop `optimizer_idx` from `configure_gradient_clipping`, and replace `save_hyperparameters()` storing the `LEFTNet` class object with a string key `"leftnet"` so future checkpoints work with `torch.load(..., weights_only=True)`.
5. **`node_nf` / `Normalizer` pitfalls:**
   - Unnormalized atomic numbers `Z` jump from `1..9` (TS1x) to `1..53` (`Pd=46, I=53`), creating a ~6× input magnitude spike into `encoders` unless `Z` is normalized (e.g., `Z / 53.0`) or omitted (since `Z` is strictly redundant with a complete `12`-element one-hot vector when `pos_only=True`).
   - If using non-unit `norm_values`: (a) check `DiffSchedule.check_issues_norm_values()` ([`_schedule.py:194-207`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/_schedule.py#L194-L207)) which raises `ValueError` if `8 * sigma_0 > 1 / norm_values[1]`, (b) fix the `ii` vs. `0/1/2` feature-index bug in [`en_diffusion.py:689-695`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L689-L695), (c) normalize `xh_fixed` inside `inpaint()` ([`en_diffusion.py:708`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L708) currently never calls `self.normalizer.normalize()` on `xh_fixed`), and (d) remove `.long()` cast on `h0` ([`en_diffusion.py:725`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/diffusion/en_diffusion.py#L725)).
   - Disable `eval_inplaint_batch` during early training (`eval_epochs` in [`pl_trainer.py:331,351`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8/oa_reactdiff/trainer/pl_trainer.py#L331-L355)): it calls `copy.deepcopy(self.ddpm)` (temporarily doubling model GPU footprint) and runs a `731`-NFE RePaint loop + broken `batch_rmsd` (`np.math.factorial` crash) on batch 0.

---

## 5. Recommended HITL Decisions Before Implementation

1. **Graph sparsification (mandatory for 46 GB VRAM):** Approve pruning `edge_index` to `intra r <= 10.0 Å` (or `r <= 5.0–6.0 Å`) + sparse inter-fragment edges (e.g., 1-to-1 atom-mapped `(R <-> TS <-> P)` or reactive-center-to-all inter-fragment edges) and vectorizing `LEFTNet.assemble_nodemask`. Without pruning, `N >= 155` triples cannot train on 46 GB VRAM even in `bf16`.
2. **Task formulation (`3-fragment (R, TS, P)` vs. `1-fragment`):** Confirm how `bh-pilot`'s single-structure records (`2,193` TS + `1,924` intermediates) will be paired into stoichiometric `(R, TS, P)` triples — or whether the first milestone trains in single-structure / `only_ts=True` mode before triple assembly.
3. **Training arm selection:** Recommend running **Arm B (2-stage vocab-expanded transfer with 5–10 epoch encoder warmup + full fine-tune on `r<=10 Å + 1:1 inter`)** head-to-head against **Arm C (clean scratch on compact `LEFTNet` `L=4, H=128` + `r<=10 Å`)** on the same `bh-pilot` train/val split, since dense-to-sparse degree shift and transition-metal coordination may favor Arm C on both speed and accuracy.
4. **Evaluation NFE budget:** For the `472`-record test split, adopt `r<=10 Å` (or `r<=5 Å`) + `T=150, r=1` (`~2.1 h` / `~45 min` for 1-shot) for rapid iteration, reserving `r=5` multi-shot (`5–10` samples) for final checkpoints.
