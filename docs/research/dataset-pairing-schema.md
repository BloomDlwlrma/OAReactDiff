# Audit: OAReactDiff 3-Fragment `(R, TS, P)` Schema, Inpainting Mechanics, and `bh-pilot` Reaction Pairing

- **Ticket**: [`BloomDlwlrma/OAReactDiff#3`](https://github.com/BloomDlwlrma/OAReactDiff/issues/3)
- **Date**: 2026-12-28
- **Audited Revisions**:
  - `BloomDlwlrma/OAReactDiff` `origin/main` @ [`543aaa8`](https://github.com/BloomDlwlrma/OAReactDiff/tree/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9)
  - `BloomDlwlrma/React-OT` `HEAD` @ [`6dfccd0`](https://github.com/BloomDlwlrma/React-OT/tree/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1)
  - `BloomDlwlrma/conformer-search` `HEAD` @ [`b6d63ee`](https://github.com/BloomDlwlrma/conformer-search/tree/b6d63ee394db85a49f09271972205314b796ac8b) (`GLOSSARY.md`, `ADR-0001`)
  - Canonical `bh-pilot` dataset (`units_dataset_pilot_full_clean`, schema `bh_conformer.units_dataset.v1`, 4,117 records) inspected read-only on the single-GPU Linux host (1x RTX 5880 Ada 46 GB, Ubuntu 20.04 / glibc 2.31)

---

## Executive Summary

1. **3-Fragment Schema & Hardcoded Element Bottlenecks**: Both `OAReactDiff` and `React-OT` represent a reaction as a 3-element list `[R, TS, P]` (`idx = 0, 1, 2`) with per-fragment zero-COM coordinates (`pos`), element one-hot (`one_hot`), and atomic-number channel (`charge`, **not** formal charge). `OAReactDiff` hardcodes a 5-element (`H, C, N, O, F`) encoding in `BaseDataset`, `EnVariationalDiffusion`, and `sampling_tools`. `React-OT` parameterizes `atom_mapping`, but still omits `Br`, `Pd`, and `I` from its XYZ writer and restricts `run_model.py` to `{C, H, O, N}`.
2. **Critical Alignment Divergence (`OAReactDiff` vs. `React-OT`)**: `OAReactDiff` (`EnVariationalDiffusion` + object-aware `LEFTNet`) is invariant to independent per-fragment SE(3) rigid motions and independent per-fragment atom permutations. `React-OT` (`EnSB`) initializes the Schrödinger bridge at the linear midpoint `x1 = (r_pos + p_pos) / 2` and evaluates `KabschMatcher(..., same_order=True)` — **requiring strict 1-to-1 atom-index alignment and Kabsch-aligned `(R, TS, P)` frames**. Designing ONE shared dataset with atom-mapped, Kabsch-aligned, per-fragment zero-COM coordinates satisfies both frameworks simultaneously.
3. **Zero Direct Complete `(R, TS, P)` Triples in `bh-pilot`**: Across all **2,193 TS seeds** (`OA-TS`: 575, `DEP-TS-MTBD`: 370, `DEP-TS-tBuO`: 429, `RE-TS`: 542, `BHE-TS`: 277) and **1,924 minima** (`L`: 142, `LPd`: 99, `OA`: 591, `amine_adduct`: 526, `amido`: 566) across **146 ligands** (`116 train / 19 val / 11 test`, **0 ligand leakage**), **0 / 2,193** TS records form a stoichiometrically complete `(R, TS, P)` triple from existing `bh-pilot` minima alone. Every elementary step requires partner-fragment assembly on at least one endpoint (`Ar-X` for `OA-TS`; `MTBD`/`tBuO-` and `[MTBD-H]+`/`tBuOH` + optional `X-` for `DEP-TS-*`; `Ar-NR2` for `RE-TS`; `LPd(Ar)(H) + imine` for `BHE-TS`). However, **1,470** TS records already have both organometallic core minima present (`OA-TS`: 420, `DEP-TS-MTBD`: 303, `DEP-TS-tBuO`: 340, `RE-TS`: 407), and **2,144 / 2,193** have at least one exact-anchor minimum present with **100% verified 1-to-1 atom-index preservation on same-`graph_id` pairs**.
4. **Scale, Chemistry, and Provenance Caveats**:
   - **12 elements**: `H, C, N, O, F, Si, P, S, Cl, Br, Pd, I` (`node_nfs = [16, 16, 16]` vs. `[9, 9, 9]` on Transition1x).
   - **Total charge**: `{-1: 372, 0: 3617, +1: 128}` (all singlet, `multiplicity = 1`); bidentate `bis_P` ligands undergo halide dissociation (`+1` shift on `amine_adduct` and `DEP-TS-*`). Total charge should pass through the existing `condition` channel (`condition_nf = 1`).
   - **Triple node count (`3N`)**: min `114`, median `348`, p95 `508.2`, **max `672`** (`DEP-TS-MTBD`, `N = 224`), producing up to **450,912 dense directed edges per sample** (96x Transition1x max) and molecular diameters up to `28.04 Å` (`99.8%` exceed `LEFTNet`'s `cutoff = 10.0 Å`).
   - **DATIVE bonds**: Zero `DATIVE` bonds in `bh-pilot` 3D exports (`zero_arrows_verified = true`). This does **not** affect `OAReactDiff`/`React-OT` training or sampling (both are purely distance/point-cloud based with `edge_attr = None`), but breaks post-generation organic valence checkers (`bond_analyze.py`, `xyz2mol.py`, `pybel`).
   - **Provenance**: All 4,117 records are `xTB 6.7.1` sampling-only geometries (`n_uma_converged = 0`, `n_sp_pending = 4117`, `dataset_gate = "sampling_only_for_units_training"`). Per `conformer-search` `GLOSSARY.md` and `ADR-0001`, the 2,193 TS records are **TS Seeds**, not **Converged Saddles**, and serve for pipeline bring-up / pretraining rather than final converged-saddle benchmarking.
   - **File sizes**: The full 2,193-triple `(R, TS, P)` dataset serializes cleanly to **`8.22–12.17 MiB`** (`npz_compressed` float32 / `parquet` zstd), well under GitHub's 50 MiB warning and 100 MiB hard block; raw `sdfs/` (`36.69 MiB`), `xyzs/` (`19.88 MiB`), and `pyg_raw/` (`217.47 MiB`) stay out of git.

---

## 1. Exact `(R, TS, P)` 3-Fragment Schema & Inpainting Mechanics

### 1.1 Raw Input File & `ProcessedTS1x` Tensor Schema (`OAReactDiff`)

`OAReactDiff` loads Transition1x-format `.pkl` (or `.npz`) dictionaries in `BaseDataset.__init__` ([`oa_reactdiff/dataset/base_dataset.py#L19-L47`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L19-L47)) and `ProcessedTS1x.__init__` ([`oa_reactdiff/dataset/transition1x.py#L20-L150`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L20-L150)).

**Raw `.pkl` dictionary keys expected by `ProcessedTS1x`**:

| Top-level key | Nested keys | Shape / Type per reaction `i` | Notes & Code Reference |
| --- | --- | --- | --- |
| `"reactant"` | `"num_atoms"`, `"positions"`, `"charges"` | `int`, `(N_i, 3)` float, `(N_i,)` int (atomic numbers `Z`) | Fragment `idx = 0` ([`transition1x.py#L102-L125`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L102-L125)) |
| `"transition_state"` | `"num_atoms"`, `"positions"`, `"charges"` | `int`, `(N_i, 3)` float, `(N_i,)` int (atomic numbers `Z`) | Fragment `idx = 1` ([`transition1x.py#L105-L119`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L105-L119)) |
| `"product"` | `"num_atoms"`, `"positions"`, `"charges"` | `int`, `(N_i, 3)` float, `(N_i,)` int (atomic numbers `Z`) | Fragment `idx = 2` ([`transition1x.py#L106-L125`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L106-L125)) |
| `"single_fragment"` | — | `List[int]` (`0` or `1`) | Filtered when `single_frag_only=True` ([`transition1x.py#L51-L56`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L51-L56)) |
| `"use_ind"` | — | `List[int]` | Subset filter when `use_by_ind=True` ([`transition1x.py#L57-L60`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L57-L60)) |
| `"target"`, `"rmsd"`, `[ediff]["ediff"]` | — | optional `List[float]` | Only read when `confidence_model=True` or `ediff is not None` ([`transition1x.py#L89-L99`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L89-L99)) |

> **Critical terminology trap**: Inside `BaseDataset.process_molecules` ([`base_dataset.py#L146-L195`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L146-L195)), `data["charges"]` holds **nuclear charges (atomic numbers `Z`)**, NOT formal charges or total molecular charge. Both `one_hot` (via `ATOM_MAPPING[_at]`) and `charge` (shape `(N_i, 1)`, or `(N_i, 2)` if `append_frag=True`) are populated directly from `data["charges"]`. Downstream utilities `xh2pmg` ([`oa_reactdiff/analyze/rmsd.py#L15-L20`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/analyze/rmsd.py#L15-L20)), `write_single_xyz` ([`oa_reactdiff/utils/sampling_tools.py#L112-L126`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/sampling_tools.py#L112-L126)), and `samples_to_pos_charge` ([`oa_reactdiff/evaluate/utils.py#L84-L103`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/evaluate/utils.py#L84-L103)) all assume `xh[:, -1]` is atomic number `Z`.

**Fragment ordering & collated batch representation**:
- Fragment ordering is fixed as **`0 = reactant (R)`, `1 = transition_state (TS)`, `2 = product (P)`**, matching `fragment_names = ["R", "TS", "P"]` ([`oa_reactdiff/trainer/train_ts1x.py#L91`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L91)), `TYPEMAP = {0: "react", 1: "ts", 2: "prod"}` ([`sampling_tools.py#L131-L135`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/sampling_tools.py#L131-L135)), `eval_inplaint_batch(..., frag_fixed=[0, 2])` ([`pl_trainer.py#L257-L296`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L257-L296)), and `demo.py` ([`demo.py#L314-L331`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L314-L331)).
- `BaseDataset.collate_fn` ([`base_dataset.py#L54-L87`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L54-L87)) converts per-sample keys `size_{0..2}`, `pos_{0..2}`, `one_hot_{0..2}`, `charge_{0..2}`, `mask_{0..2}`, `condition` into `(representations, conditions)`:
  - `representations`: `List[Dict]` of length 3 (`[R_dict, TS_dict, P_dict]`). For each fragment `f ∈ {0, 1, 2}` over batch size `B` with total atoms $M_f = \sum_{b=0}^{B-1} N_{b,f}$:
    - `"size"`: `int64[B]` — atom count per reaction in the batch.
    - `"pos"`: `float32[M_f, 3]` — concatenated 3D coordinates (Å), **independently centered per fragment** when `center=True` ([`base_dataset.py#L204-L207`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L204-L207)).
    - `"one_hot"`: `int64[M_f, n_element]` — one-hot over `ATOM_MAPPING` (`n_element = 5` hardcoded in `OAReactDiff` [`base_dataset.py#L8-L15`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L8-L15)).
    - `"charge"`: `int64[M_f, 1]` (or `[M_f, 2]` if `append_frag=True`, appending `0` for R/P and `1` for TS) — atomic number `Z` (or zeros if `zero_charge=True`).
    - `"mask"`: `int64[M_f]` — sample index `0..B-1` for `torch_scatter`.
  - `conditions`: `int64[B, 1]` — hardcoded zeros in `ProcessedTS1x` ([`transition1x.py#L143-L149`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L143-L149)). When extra keys (`target`, `rmsd`, `ediff`) exist, `collate_fn` returns `(representations, res_dict)`.
- **Combined node tensor `xh`**: Concatenated along `dim=1` in exact `FEATURE_MAPPING = ["pos", "one_hot", "charge"]` order ([`oa_reactdiff/diffusion/_normalizer.py#L6`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/_normalizer.py#L6)) -> shape `[M_f, 3 + n_element + 1]`, matching `node_nfs = [9, 9, 9]` for 5 elements ([`train_ts1x.py#L88`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L88)). Note that `pos_only = True` in `train_ts1x.py#L96` zeroes feature noise `_eps_h` and feature prediction `net_eps_xh[ii][:, 3:]` so only 3D coordinates diffuse.

### 1.2 Graph Construction, Fragment Masks, COM Handling, and Object-Aware Equivariance

Inside `EnVariationalDiffusion.forward` ([`en_diffusion.py#L65-L75`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L65-L75)) and `EGNNDynamics.forward` ([`egnn_dynamics.py#L88-L162`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/egnn_dynamics.py#L88-L162)):

1. **Masks & Dense Edges**:
   - `combined_mask = torch.cat([repre["mask"] for repre in representations])` has shape `[M_0 + M_1 + M_2]`, assigning each node its sample ID `b ∈ {0..B-1}`.
   - `edge_index = get_edges_index(combined_mask, remove_self_edge=True)` ([`_graph_tools.py#L9-L36`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/_graph_tools.py#L9-L36)) builds a **dense all-pairs directed graph** inside every reaction sample across all 3 fragments (**no `edge_cutoff` is passed**). For a reaction of $N$ atoms per fragment ($3N$ nodes total), this creates $3N(3N-1)$ directed edges.
   - `n_frag_switch = get_n_frag_switch(fragments_nodes)` ([`_graph_tools.py#L61-L80`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/_graph_tools.py#L61-L80)) marks every node with its fragment index `0, 1, 2`.
   - `subgraph_mask = get_subgraph_mask(edge_index, n_frag_switch)` ([`_graph_tools.py#L39-L58`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/_graph_tools.py#L39-L58)) is `1` for intra-fragment edges and `0` for inter-fragment edges (`R↔TS`, `R↔P`, `TS↔P`).
   - `edge_attr` is always `None` (`edge_nf = 0`); `node_mask` and `edge_mask` passed to `self.model(...)` are `None` ([`egnn_dynamics.py#L126-L135`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/egnn_dynamics.py#L126-L135)).
2. **Condition & Time Injection**:
   - Per-fragment MLP encoders (`self.encoders[0..2]`) project `h` (dimension `node_nfs[ii] - 3`) into `embed_dim = in_node_nf - 1 (time) - condition_nf` ([`oa_reactdiff/dynamics/_base.py#L69-L115`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/_base.py#L69-L115)). Note that R, TS, and P have **separate** encoders/decoders unless `enforce_same_encoding` is set, which is how the model distinguishes R, TS, and P even when `append_frag=False`.
   - `h_time = t[combined_mask]` and `h_condition = conditions[combined_mask]` are concatenated onto `h` before calling `LEFTNet`, then sliced off (`h_final[:, :-condition_dim]`) before fragment decoders ([`egnn_dynamics.py#L103-L145`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/egnn_dynamics.py#L103-L145)).
3. **Object-Aware Equivariance in `LEFTNet`** ([`oa_reactdiff/model/leftnet.py#L724-L891`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/model/leftnet.py#L724-L891)):
   - `all_edge_masks = inner_subgraph_mask * subgraph_mask` (`inner_subgraph_mask = (dist < cutoff)`, `cutoff = 10.0 Å` in `train_ts1x.py#L44`).
   - Inter-fragment edges have `dist`, `coord_diff`, `coord_cross`, `coord_vertical`, `radial_emb`, and initial `edgeweight` **zeroed out** (`leftnet.py#L757-L809`).
   - **How fragments still communicate**: Each layer runs `GCLMessage` over the **full dense `edge_index`** (including inter-fragment edges), exchanging invariant scalar messages across R, TS, and P (`leftnet.py#L842-L846`), while `EquiMessage` multiplies by `radial_emb` (zero on inter-fragment edges), confining vector/coordinate equivariant messages strictly to intra-fragment neighbors within `cutoff = 10.0 Å` (`leftnet.py#L848-L858`).
   - **Connected-component frame caveat (`assemble_nodemask`)**: `LEFTNet` computes local node frames by centering each connected component of `edge_index_w_cutoff` (`leftnet.py#L708-L753`). For multi-molecule fragments (e.g., `LPd + Ar-X` or `amine_adduct + MTBD`), placing partner fragments closer than `cutoff = 10.0 Å` keeps the fragment a single connected cutoff graph; placing them `> 10 Å` apart silently splits the fragment into independent local frames.
4. **Center-of-Mass (COM) Handling — Strictly Per-Fragment**:
   - Input coordinates are mean-centered **per fragment** (`pos - torch.mean(pos, dim=0)`, [`base_dataset.py#L204-L207`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L204-L207)).
   - Position noise is sampled on the **per-fragment** zero-COM subspace (`sample_center_gravity_zero_gaussian_batch`, [`en_diffusion.py#L261-L279`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L261-L279)).
   - Predicted velocities `vel = pos_final - pos` are zero-centered **per fragment** in `EGNNDynamics.forward` ([`egnn_dynamics.py#L148-L160`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dynamics/egnn_dynamics.py#L148-L160)), and reverse/resample steps project each fragment back to zero-COM (`en_diffusion.py#L510-L515`, `L1069-L1073`).
   - Global zero-COM assertions (`assert_mean_zero_with_mask` on `combined_mask`) pass automatically because each fragment sum is zero.
5. **Atom-Index Correspondence & Inpainting Mechanics**:
   - Because `OAReactDiff` uses an object-aware permutation-equivariant GNN with per-fragment zero-COM, **atom ordering between R, TS, and P does not need to match** for `OAReactDiff` training or inpainting. Both `demo.py` ([`demo.py#L302-L304`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/demo.py#L302-L304)) and `OA-ReactDiff.ipynb` explicitly demonstrate this by randomly permuting reactant atoms (`new_order_react = torch.randperm(...)`) immediately before calling `inpaint`.
   - **RePaint-style Inpainting** (`EnVariationalDiffusion.inpaint`, [`en_diffusion.py#L728-L881`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L728-L881)):
     1. Uses `get_repaint_schedule(resamplings, jump_length, timesteps)` ([`_schedule.py#L204-L232`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/_schedule.py#L204-L232); default evaluation uses `timesteps=150..250`, `resamplings=5`, `jump_length=5`, `frag_fixed=[0, 2]`).
     2. Extracts fixed atom features `h0 = [_xh[:, 3:].long()]` and re-centers `xh_fixed[ii][:, :3]` per fragment.
     3. At each denoising step `t -> s`: forward-noises `xh_fixed` to `gamma_s` (`zt_known`), denoises current `zt_xh` (`zt_unknown`), clamps `h0` when `pos_only=True`, and stitches `zt_xh[ii] = zt_known[ii] if ii in frag_fixed else zt_unknown[ii]`.
     4. At resampling boundaries, re-noises the combined `zt_xh` forward by `jump_length` steps via `sample_p_zt_given_zs`.
     5. Note: `inpaint_fixed` ([`en_diffusion.py#L884-L1051`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L884-L1051)) is a verbatim duplicate of `inpaint`.

### 1.3 Direct Diff: `OAReactDiff` vs. `React-OT` (`reactot/`)

`React-OT` forks `oa_reactdiff` into `reactot/` (keeping only `oa_reactdiff/_version.py` as a version stub) and adds the Schrödinger Bridge module `EnSB` / `SBModule`. Every schema- or data-relevant difference is cataloged below:

| Area | `OAReactDiff` (`oa_reactdiff/`) | `React-OT` (`reactot/`) | Impact on Shared `bh-pilot` Dataset |
| --- | --- | --- | --- |
| **Atom-index & SE(3) alignment** | Independent per-fragment permutation & SE(3) invariance (`demo.py#L302-L304`; `batch_rmsd` defaults `same_order=False`). | **`EnSB` requires strict 1-to-1 atom-index alignment AND Kabsch-aligned `R`, `TS`, `P`**: `x1 = (r_pos + p_pos) / 2` ([`reactot/diffusion/en_sb.py#L131`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_sb.py#L131)), `torch.stack([r_other, t_other, p_other])` (`#L143`), `pre_treatment` Kabsch alignment ([`reactot/pre_process.py#L33-L42`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/pre_process.py#L33-L42)), `batch_rmsd_sb(..., same_order=True)` ([`reactot/trainer/pl_trainer.py#L1022`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L1022)). | **Shared dataset MUST store atom-mapped, Kabsch-aligned, per-fragment zero-COM `(R, TS, P)` coordinates** so both models read identical tensors without breaking `React-OT` or penalizing `OAReactDiff` (and enabling fast `O(N)` Kabsch RMSD on 100–224 atom systems). |
| **Element encoding (`ATOM_MAPPING`)** | Hardcoded 5 elements `{1,6,7,8,9}` in [`base_dataset.py#L8-L15`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/base_dataset.py#L8-L15) AND hardcoded `3 + 5 + 1` slice in [`en_diffusion.py#L325`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/diffusion/en_diffusion.py#L325) & [`sampling_tools.py#L122`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/sampling_tools.py#L122). | Parameterized `atom_mapping` arg in [`reactot/dataset/base_dataset.py#L19-L41`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L19-L41) and fixed `z_t[:, : self.node_nfs[0]]` in [`reactot/diffusion/en_diffusion.py#L337`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/diffusion/en_diffusion.py#L337); **still** missing `Br/Pd/I` in `write_single_xyz` `C2A` ([`reactot/utils/sampling_tools.py#L114-L141`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/utils/sampling_tools.py#L114-L141)) and hardcoded `{C,H,O,N}` in [`reactot/run_model.py#L13-L44`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/run_model.py#L13-L44). | Shared dataset stores raw atomic numbers `Z` (not pre-baked 5-dim one-hot); both repos adopt the same 12-element `BH_ATOM_MAPPING` (`node_nfs = [16, 16, 16]`) and patch `en_diffusion.py` + `sampling_tools.py`. |
| **Total molecular charge (`condition`)** | Hardcoded `zeros(1, 1)` ([`transition1x.py#L143-L149`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/dataset/transition1x.py#L143-L149)). | Has a disabled (`if False:`) prototype reading `raw_dataset["charge"]` into `self.data["condition"]` ([`reactot/dataset/transition1x.py#L144-L153`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/transition1x.py#L144-L153)). | Store `total_charge` (`int8`, `{-1, 0, +1}`) in shared dataset and feed via `condition` (`condition_nf = 1`, already wired in both trainers). |
| **Extra `ProcessedTS1x` keys & filters** | `single_frag_only`, `use_by_ind`, `swapping_react_prod`, `reflection`, `append_frag`, `only_ts`, `position_key`, `ediff`, `confidence_model`. | Adds `multi_frag_only`, `react_type` (`raw_dataset["type"]`), `only_rp`, `ts_guess` (`raw_dataset[ts_guess]` collated into `res["ts_guess"]` in [`reactot/dataset/base_dataset.py#L61-L80`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/base_dataset.py#L61-L80)). | Include `ts_class` (aliased as `type`), `single_fragment` (`0` for multi-fragment BH complexes), `use_ind`, and optional `ts_guess` support in the shared convention. |
| **Hardcoded split filenames** | `DDPMModule.setup` expects `train_addprop.pkl`, `valid_addprop.pkl`, `test.pkl` ([`pl_trainer.py#L156-L169`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/pl_trainer.py#L156-L169)). | `DDPMModule.setup` & `SBModule.setup` expect `train_rpsb_all.pkl`, `valid_rpsb_all.pkl`, `test.pkl` ([`reactot/trainer/pl_trainer.py#L169-L185`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/pl_trainer.py#L169-L185), `#L862-L917`). | Do not hardcode Transition1x filenames; pass explicit split paths (`train`, `val`, `test`) via config. |
| **Batching & Memory** | Fixed `bz=14` ([`train_ts1x.py#L68`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/trainer/train_ts1x.py#L68)). | Adds `DynamicBatchSampler(mode="node^2", max_num=2800)` ([`reactot/dataset/sampler.py#L46-L139`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dataset/sampler.py#L46-L139), [`train_rpsb_ts1x.py#L84-L90`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/trainer/train_rpsb_ts1x.py#L84-L90)). | For `bh-pilot` ($N \in [38, 224]$), $N^2 \in [1{,}444, 50{,}176]$ exceeds `max_num=2800` on >98% of TS samples; requires VRAM-scaled `max_num` (or `bz=1..2` + grad accumulation) on 46 GB GPU. |
| **Dynamics & Diffusion extras** | No PBC; `fixed_idx` only zeroes `eps_xh` in `EnVariationalDiffusion`. | Adds `pbc` support in `EGNNDynamics`/`LEFTNet`/`EnVariationalDiffusion`, `force_element_known`, and zeroes `xh_final[ii]` for `ii in self.fixed_idx` in [`reactot/dynamics/egnn_dynamics.py#L229-L234`](https://github.com/BloomDlwlrma/React-OT/blob/6dfccd0112cf6b504da80ad2516ff8e5ab8bade1/reactot/dynamics/egnn_dynamics.py#L229-L234). | Molecular (`pbc=False`) for `bh-pilot`; no schema conflict. |

---

## 2. Buchwald–Hartwig Elementary-Step Stoichiometry & Pairing Audit (`bh-pilot`)

### 2.1 Dataset Inventory & Zero-Leakage Ligand Split (`4,117` Clean Records)

Source directory inspected read-only on the single-GPU Linux host: `units_dataset_pilot_full_clean` (`schema = bh_conformer.units_dataset.v1`, generated `2026-12-24T08:42:13Z`, route `pure_rdkit_zero_arrow_fragment_export`). Every record has a **1-to-1 correspondence with `(ts_class, graph_id)`** (exactly 1 conformer per unique graph per class).

| Class (`ts_class`) | Role (`is_ts`) | Total | `train` | `val` | `test` | Unique Ligands (`tr/va/te`) | Total Charge(s) | `n_fragments` (`units_smiles`) | Excluded (`excluded_records.jsonl`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |
| `L` | Minimum (`False`) | 142 | 114 | 17 | 11 | 142 (`114/17/11`) | `{0: 142}` | `{1: 142}` | 3 |
| `LPd` | Minimum (`False`) | 99 | 77 | 14 | 8 | 99 (`77/14/8`) | `{0: 99}` | `{2: 99}` | 29 |
| `OA` | Minimum (`False`) | 591 | 445 | 75 | 71 | 134 (`106/17/11`) | `{0: 591}` | `{4: 591}` | 99 |
| `amine_adduct` | Minimum (`False`) | 526 | 391 | 70 | 65 | 135 (`106/18/11`) | `{0: 459, +1: 67}` | `{5: 459, 4: 67}` | 71 |
| `amido` | Minimum (`False`) | 566 | 423 | 76 | 67 | 134 (`106/17/11`) | `{0: 566}` | `{4: 566}` | 115 |
| **Minima Subtotal** | | **1,924** | **1,450** | **252** | **222** | — | `{0: 1857, +1: 67}` | — | **317** |
| `OA-TS` | TS Seed (`True`) | 575 | 432 | 75 | 68 | 130 (`103/16/11`) | `{0: 575}` | `{4: 575}` | 114 |
| `DEP-TS-MTBD` | TS Seed (`True`) | 370 | 282 | 52 | 36 | 117 (`92/15/10`) | `{0: 309, +1: 61}` | `{6: 309, 5: 61}` | 210 |
| `DEP-TS-tBuO` | TS Seed (`True`) | 429 | 320 | 59 | 50 | 123 (`98/14/11`) | `{-1: 372, 0: 57}` | `{6: 372, 5: 57}` | 159 |
| `RE-TS` | TS Seed (`True`) | 542 | 407 | 74 | 61 | 132 (`106/15/11`) | `{0: 542}` | `{4: 542}` | 138 |
| `BHE-TS` | TS Seed (`True`) | 277 | 201 | 41 | 35 | 98 (`74/15/9`) | `{0: 277}` | `{4: 277}` | 106 |
| **TS Seed Subtotal** | | **2,193** | **1,642** | **301** | **250** | — | `{-1: 372, 0: 1760, +1: 61}` | — | **727** |
| **Grand Total** | | **4,117** | **3,092** | **553** | **472** | **146 (`116/19/11`)** | `{-1: 372, 0: 3617, +1: 128}` | — | **1,044** |

- **Zero ligand leakage verified**: `|train ∩ val| = 0`, `|train ∩ test| = 0`, `|val ∩ test| = 0` across all 146 unique `ligand_id` values (`ligand_class` distribution: `mono_P`: 3,185, `bis_P`: 570, `NHC`: 250, `mono_P_hetero`: 112).
- **Why some minima/TS lack partners**: `1,044` candidates (`791 train / 118 val / 135 test`) were rejected into `excluded_records.jsonl` for topology/restraint failures (multi-label reason counts: `extra_pd`: 461, `extra_other`: 450, `base_bonds_delta`: 203, `missing_other`: 200, `missing_pd`: 151, `restraint_not_followed`: 141, `already_rejected`: 120, `minimum_audit_failed`: 46, `trajectory_truncated`: 38, `bond_check_unavailable`: 5). Notably, `LPd` has 99 clean records (29 excluded, plus 14 ligands with no `LPd` attempt/record in clean), which creates a 139-reaction `LPd` gap on `OA-TS` and 125-reaction `LPd` gap on `RE-TS`.

### 2.2 Elementary-Step Stoichiometry & Exact `(R, TS, P)` Pairing Audit

> **Headline Finding**: **0 / 2,193** TS records in `bh-pilot` have a stoichiometrically complete, atom-conserved `(R, TS, P)` triple directly from existing `bh-pilot` minima alone. All 5 elementary steps require **partner-fragment assembly** on `R`, `P`, or both.

#### Exact Stoichiometry by Elementary Step

1. **Oxidative Addition (`OA-TS`, `n = 575`)**:
   $$\mathrm{LPd}\ (q=0) + \mathrm{Ar{-}X}\ (q=0) \xrightarrow{\text{OA-TS}\ (q=0)} \mathrm{LPd(Ar)(X)}\ [\texttt{OA},\ q=0]$$
   - Leaving-group breakdown across all 575 `OA-TS`: **`[Br-]` = 359**, **`[Cl-]` = 168**, **`[I-]` = 45**, and **aryl triflate `[O-]S(=O)(=O)C(F)(F)F` (`OTf-`) = 3** (`graph_id` `15148`, `43534`, `46540`).
   - **What exists directly**: `OA` (`P`) matches `OA-TS` via identical `graph_id` for **559 / 575** (`421 / 72 / 66`); `LPd` matches via `ligand_id` for **420 / 559** (`312 / 59 / 49`).
   - **What requires assembly**: Neutral `Ar-X` (`Ar-Br`, `Ar-Cl`, `Ar-I`, or `Ar-OTf`) does **not** exist as a standalone minimum in `bh-pilot`; for the 139 `OA-TS+OA` pairs missing `LPd`, `LPd` must also be sourced from `L` + `Pd` (or `OA` ligand core).

2. **Deprotonation by Neutral Base MTBD (`DEP-TS-MTBD`, `n = 370`)**:
   - *Monodentate pathway (`mono_P`: 283, `NHC`: 14, `mono_P_hetero`: 12 -> `n = 309`, `q = 0`)*:
     $$[\mathrm{LPd(Ar)(X)(HNR_2)}]\ (\texttt{amine\_adduct},\ q=0) + \mathrm{MTBD}\ (\mathrm{C_8H_{15}N_3},\ q=0) \xrightarrow{\text{DEP-TS-MTBD}\ (q=0)} [\mathrm{LPd(Ar)(NR_2)}]\ (\texttt{amido},\ q=0) + [\mathrm{MTBD{-}H}]^+\ (\mathrm{C_8H_{16}N_3^+},\ q=+1) + \mathrm{X^-}\ (q=-1)$$
   - *Bidentate `bis_P` cationic pathway (`bis_P`: 61/61 -> `n = 61`, `q = +1`, halide already dissociated)*:
     $$[\mathrm{L_{bis}Pd(Ar)(HNR_2)}]^+\ (\texttt{amine\_adduct},\ q=+1) + \mathrm{MTBD}\ (q=0) \xrightarrow{\text{DEP-TS-MTBD}\ (q=+1)} [\mathrm{L_{bis}Pd(Ar)(NR_2)}]\ (\texttt{amido},\ q=0) + [\mathrm{MTBD{-}H}]^+\ (q=+1)$$
   - **Verified exact atom/charge deltas**:
     - `TS - amine_adduct` = `C8H15N3, Δq = 0` for **344 / 344** matched records (100%).
     - `TS - amido` (via `amido.paired_graph_id == dep.graph_id`) = `C8H16N3Br, Δq=0` (162), `C8H16N3Cl, Δq=0` (90), `C8H16N3I, Δq=0` (16), and `C8H16N3, Δq=+1` (58 `bis_P`) = **326 / 326** (100%).
   - **What exists directly**: Both `amine_adduct` and `amido` exist with identical `ligand_id` and `split` for **303 / 370** (`229 / 43 / 31`, 0 ligand leakage).
   - **What requires assembly**: `MTBD` (`C8H15N3`, 26 atoms) on `R`, and `[MTBD-H]+` (27 atoms) + `X-` (1 atom, monodentate only) on `P`.

3. **Deprotonation by Anionic Base `tBuO-` (`DEP-TS-tBuO`, `n = 429`)**:
   - *Monodentate pathway (`mono_P`: 336, `NHC`: 22, `mono_P_hetero`: 14 -> `n = 372`, `q = -1`)*:
     $$[\mathrm{LPd(Ar)(X)(HNR_2)}]\ (q=0) + \mathrm{tBuO^-}\ (\mathrm{C_4H_9O^-},\ q=-1) \xrightarrow{\text{DEP-TS-tBuO}\ (q=-1)} [\mathrm{LPd(Ar)(NR_2)}]\ (q=0) + \mathrm{tBuOH}\ (\mathrm{C_4H_{10}O},\ q=0) + \mathrm{X^-}\ (q=-1)$$
   - *Bidentate `bis_P` pathway (`bis_P`: 57/57 -> `n = 57`, `q = 0`)*:
     $$[\mathrm{L_{bis}Pd(Ar)(HNR_2)}]^+\ (q=+1) + \mathrm{tBuO^-}\ (q=-1) \xrightarrow{\text{DEP-TS-tBuO}\ (q=0)} [\mathrm{L_{bis}Pd(Ar)(NR_2)}]\ (q=0) + \mathrm{tBuOH}\ (q=0)$$
   - **Verified exact atom/charge deltas**:
     - `TS - amine_adduct` = `C4H9O, Δq = -1` for **389 / 389** matched records (100%).
     - `TS - amido` = `C4H10OBr, Δq=-1` (201), `C4H10OCl, Δq=-1` (100), `C4H10OI, Δq=-1` (17), and `C4H10O, Δq=0` (52 `bis_P`) = **370 / 370** (100%).
   - **What exists directly**: Both `amine_adduct` and `amido` exist with identical `ligand_id` and `split` for **340 / 429** (`249 / 50 / 41`, 0 ligand leakage).
   - **What requires assembly**: `tBuO-` (`C4H9O-`, 14 atoms) on `R`, and `tBuOH` (15 atoms) + `X-` (1 atom, monodentate only) on `P`.

4. **Reductive Elimination (`RE-TS`, `n = 542`)**:
   $$\mathrm{LPd(Ar)(NR_2)}\ [\texttt{amido},\ q=0] \xrightarrow{\text{RE-TS}\ (q=0)} \mathrm{LPd}\ (q=0) + \mathrm{Ar{-}NR_2}\ (q=0)$$
   - **What exists directly**: `amido` (`R`) matches via identical `graph_id` for **532 / 542** (`399 / 72 / 61`); `LPd` matches via `ligand_id` for **407 / 532** (`298 / 61 / 48`).
   - **What requires assembly**: Coupled arylamine product `Ar-NR2` does **not** exist in `bh-pilot` and must be assembled (forming the `aryl_c_idx–n_idx` bond) alongside `LPd`.

5. **$\beta$-Hydride Elimination (`BHE-TS`, `n = 277`)**:
   $$\mathrm{LPd(Ar)(N(R)(CH{-}R'))}\ [\texttt{amido},\ q=0] \xrightarrow{\text{BHE-TS}\ (q=0)} \mathrm{LPd(Ar)(H)}\ (q=0) + \mathrm{R{-}N{=}C{-}R'}\ (\text{imine},\ q=0)$$
   - **What exists directly**: `amido` (`R`) matches via identical `graph_id` for **267 / 277** (`196 / 38 / 33`).
   - **What requires assembly**: **Neither** `LPd(Ar)(H)` nor the imine product exists in `bh-pilot`; the entire `P` endpoint must be generated (e.g., downhill relaxation / IRC from `BHE-TS` or template assembly using `reactive_atom_detail`: `pd_idx`, `c_alpha_idx`, `h_beta_idx`, `n_idx`).

#### Summary Pairing Table (Exact Ligand-Grouped Split Counts, 0 Ligand Leakage)

| TS Class | Total TS (`tr/va/te`) | Direct Complete `(R,TS,P)` | Exact Core Anchor Min Present (`tr/va/te`) | Both Organometallic Min Present (`tr/va/te`) | Missing Partner Fragment(s) Required for Full Stoichiometry |
| --- | --- | ---: | --- | --- | --- |
| `OA-TS` | 575 (`432/75/68`) | **0** | 559 (`421/72/66`) [`OA`] | 420 (`312/59/49`) [`LPd` + `OA`] | `R`: `Ar-X` (`Br/Cl/I/OTf`) (+ `LPd` for 139) |
| `DEP-TS-MTBD` | 370 (`282/52/36`) | **0** | 367 (`279/52/36`) [`aa` or `amido`] | 303 (`229/43/31`) [`aa` + `amido`] | `R`: `MTBD`; `P`: `[MTBD-H]+` (+ `X-` if mono) |
| `DEP-TS-tBuO` | 429 (`320/59/50`) | **0** | 419 (`312/58/49`) [`aa` or `amido`] | 340 (`249/50/41`) [`aa` + `amido`] | `R`: `tBuO-`; `P`: `tBuOH` (+ `X-` if mono) |
| `RE-TS` | 542 (`407/74/61`) | **0** | 532 (`399/72/61`) [`amido`] | 407 (`298/61/48`) [`amido` + `LPd`] | `P`: `Ar-NR2` (+ `LPd` for 125) |
| `BHE-TS` | 277 (`201/41/35`) | **0** | 267 (`196/38/33`) [`amido`] | 0 (`0/0/0`) [no `LPd(Ar)(H)`] | `P`: `LPd(Ar)(H) + imine` |
| **Total** | **2,193 (`1642/301/250`)** | **0** | **2,144 (`1607/292/245`)** | **1,470 (`1088/213/169`)** | All 5 steps require partner assembly on ≥1 side |

### 2.3 Atom-Mapping & 3D Index-Alignment Status

`bh-pilot` does **not** include reaction atom-map numbers (`:1`, `:2`, ...) in `smiles` or `units_smiles`. However, every record stores `symbols` (canonical `units_smiles` atom order), `symbols_input_order`, `smiles_to_input_order` (exact permutation between input XYZ and canonical `units_smiles`), `coords_uma` (in canonical `units_smiles` order, verified 50/50 identical to both `sdfs/*.sdf` and `xyzs/*.xyz`), and `reactive_atom_detail` (`active_bond_pairs` + `roles`). Empirical verification across all matched pairs:

| Matched Pair | Match Key | Count | Same Atom Order? | Same-Index Kabsch RMSD (Å, med / p95 / max) |
| --- | --- | ---: | --- | --- |
| `OA-TS` vs. `OA` | `graph_id` | 559 / 559 | **100% identical** (`symbols`, `smiles_to_input_order`, `units_smiles`) | `0.268 / 0.336 / 0.393` |
| `RE-TS` vs. `amido` | `graph_id` | 532 / 532 | **100% identical** (`symbols`, `smiles_to_input_order`, `units_smiles`) | `0.249 / 0.302 / 0.363` |
| `BHE-TS` vs. `amido` | `graph_id` | 267 / 267 | **100% identical** (`symbols`, `smiles_to_input_order`, `units_smiles`) | `0.287 / 0.377 / 0.465` |
| `DEP-TS-MTBD` vs. `amine_adduct` | `graph_id` | 344 / 344 | **100% prefix match** (both input & canon; MTBD appended at end) | `0.322 / 0.598 / 0.740` |
| `DEP-TS-tBuO` vs. `amine_adduct` | `graph_id` | 389 / 389 | **100% prefix match** (both input & canon; `tBuO-` appended at end) | `0.273 / 0.430 / 0.625` |
| `DEP-TS-MTBD` vs. `amido` | `paired_graph_id` | 326 | `0/326` canon prefix (`58/326` input prefix = `bis_P` only) | Re-mapping required |
| `DEP-TS-tBuO` vs. `amido` | `paired_graph_id` | 370 | `0/370` canon prefix (`52/370` input prefix = `bis_P` only) | Re-mapping required |
| `OA-TS` vs. `LPd` | `ligand_id` | 435 | `261/435` canon prefix, `0/435` input prefix | Re-mapping required |

**Takeaway**: Because every TS seed is derived by steered MD from a single anchor minimum (`OA`, `amine_adduct`, or `amido`), **using the TS atom order as the canonical atom map** gives exact 1-to-1 correspondence for free on one side (`P` for `OA-TS`; `R` core for `DEP-TS-*`; `R` for `RE-TS` and `BHE-TS`) and simplifies mapping the assembled opposite endpoint to fragment-level subgraph isomorphism + `reactive_atom_detail` role matching.

### 2.4 Stripped Pd `DATIVE` Bonds (`zero_arrows_verified = true`)

Sampling 50 SDFs across all 10 classes confirmed **0 `DATIVE` bonds** (`SINGLE`: 4,714, `AROMATIC`: 1,474, `DOUBLE`: 65, `TRIPLE`: 1), with Pd represented as an unbound `[Pd+2]` ion accompanied by disconnected donor/anionic fragments (`n_fragments` = 2 to 6).

- **Training & Sampling Featurization (`OAReactDiff` & `React-OT`): ZERO impact.** Neither `OAReactDiff` nor `React-OT` reads molecular bond tables or `edge_attr` (`edge_nf = 0`, `edge_attr = None` in `en_diffusion.py#L120`, `en_sb.py#L317`). Both models operate strictly on 3D coordinates + atomic numbers/one-hot encodings, building spatial interactions via `LEFTNet` radial basis functions up to `cutoff = 10.0 Å`.
- **Post-Generation Validation & Chemistry Gates: HIGH impact.** Existing evaluation utilities in `OAReactDiff` and `React-OT` fail on Pd complexes and stripped dative graphs:
  - `oa_reactdiff/utils/bond_analyze.py` ([`bond_analyze.py#L5-L185`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/bond_analyze.py#L5-L185)) has no `Pd` entries in `bonds1` or `allowed_bonds`, and `check_stability` ([`sampling_tools.py#L34-L39`](https://github.com/BloomDlwlrma/OAReactDiff/blob/543aaa8ec4c0193089f6cdbd3ad3b1534cc280a9/oa_reactdiff/utils/sampling_tools.py#L34-L39)) raises `KeyError` for non-QM9 datasets.
  - `demo.py` (`xyz_to_smiles` via `pybel`) and `xyz2mol.py` cannot reliably perceive organometallic Pd coordination or dative ligand bonding.
  - **Gate recommendation**: Validate generated `bh-pilot` TS structures using (a) Kabsch heavy-atom / reaction-core RMSD (using `same_order=True`), (b) metal-aware coordination-sphere distance checks anchored on `reactive_atom_detail` (`Pd–P`/`Pd–C_carbene`, `Pd–C_aryl`, `Pd–X`, `Pd–N`, forming/breaking bond lengths), and (c) organic ligand internal covalent-bond intactness checks (non-xTB, per `conformer-search` `ADR-0001`).

### 2.5 Geometry Provenance & Conformer-Quality Caveats

From `dataset_summary.json` and `units_records.jsonl`:
- `opt_conv_tier`: `sampling_only_xtb_md` = **1,924** (all minima, `geometry_level = "xTB 6.7.1 GFN2/GFN-FF ALPB(THF) constrained MD (UMA opt deferred)"`); `sampling_only_xtb_steered_md` = **2,193** (all TS seeds, `geometry_level = "xTB 6.7.1 ALPB(THF) steered MD (UMA opt deferred)"`).
- `ts_status`: `minimum_xtb_sampled` (1,924) and `steered_seed` (2,193).
- `dataset_gate`: `"sampling_only_for_units_training"` (4,117 / 4,117).
- `n_uma_converged = 0`, `uma_opt_skipped = True` (4,117), `n_sp_pending = 4,117`, `uma_energy_ha = null`, `orca_energy_ha = null`, `xtbtopo_check = {"checked": false}`.

**Alignment with `conformer-search` Domain Policy (`GLOSSARY.md` & `ADR-0001`)**:
- These 2,193 TS structures are **TS Seeds**, NOT **Converged Saddles** (no `RS-P-RFO` saddle optimization, no analytical Hessian imaginary-mode verification, no `EulerPC` IRC validation).
- Under `conformer-search/docs/adr/0001-single-pes-uma-anysolv-solvation.md`, production conformer/TS datasets must be evaluated on the single solvated MLIP PES (`UMA-S-1.1` + `AnySolv`, zero `xTB`).
- Therefore, `bh-pilot` v1 triples MUST carry explicit `opt_conv_tier` / `ts_status` / `dataset_gate` provenance fields and be used for **pipeline integration, scaling verification, and pretraining smoke runs**, never reported as converged-saddle DFT/UMA benchmarks until downstream `UMA-S-1.1 + AnySolv` optimization and Hessian/IRC confirmation complete.

---

## 3. Atom Counts, Elements, Formal Charges, and File-Size / Git LFS Analysis

### 3.1 Per-Species & Triple `(R + TS + P)` Atom-Count Distributions and Molecular Diameters

| Species / Step | `n` | Single-Structure `N` (min / med / p95 / max) | Triple `3N` (min / med / p95 / max) | Max Dense Edges $3N(3N-1)$ | Max Pairwise Dist (Å, med / p95 / max) | `> 10 Å` (`LEFTNet` cutoff) |
| --- | ---: | --- | --- | ---: | --- | --- |
| `L` | 142 | 22 / 65.5 / 93.9 / 113 | — | — | 11.96 / 14.48 / 18.58 | 119 / 142 (83.8%) |
| `LPd` | 99 | 23 / 66.0 / 98.1 / 114 | — | — | 11.22 / 14.67 / 16.44 | 76 / 99 (76.8%) |
| `OA` | 591 | 38 / 91.0 / 136.0 / 171 | — | — | 14.58 / 19.97 / 26.52 | 589 / 591 (99.7%) |
| `amine_adduct` | 526 | 56 / 117.0 / 160.8 / 194 | — | — | 16.48 / 21.55 / 26.62 | 526 / 526 (100%) |
| `amido` | 566 | 54 / 115.5 / 161.0 / 196 | — | — | 16.23 / 21.80 / 27.95 | 565 / 566 (99.8%) |
| **`OA-TS`** | 575 | 38 / 91.0 / 137.0 / 171 | **114 / 273.0 / 411.0 / 513** | 262,656 | 14.53 / 20.05 / 25.99 | 573 / 575 (99.7%) |
| **`DEP-TS-MTBD`** | 370 | 82 / 140.0 / 184.6 / 224 | **246 / 420.0 / 553.7 / 672** | **450,912** | 16.89 / 21.76 / 26.29 | 370 / 370 (100%) |
| **`DEP-TS-tBuO`** | 429 | 70 / 127.0 / 172.0 / 208 | **210 / 381.0 / 516.0 / 624** | 388,752 | 16.47 / 21.07 / 25.11 | 429 / 429 (100%) |
| **`RE-TS`** | 542 | 54 / 115.5 / 160.9 / 196 | **162 / 346.5 / 482.8 / 588** | 345,156 | 16.26 / 21.74 / 28.04 | 541 / 542 (99.8%) |
| **`BHE-TS`** | 277 | 58 / 117.0 / 164.2 / 196 | **174 / 351.0 / 492.6 / 588** | 345,156 | 16.19 / 21.86 / 27.81 | 277 / 277 (100%) |
| **All 2,193 TS** | **2,193** | **38 / 116.0 / 169.4 / 224** | **114 / 348.0 / 508.2 / 672** | **450,912** | **16.25 / 21.65 / 28.04** | **2,190 / 2,193 (99.9%)** |
| **All 4,117 Recs** | **4,117** | **22 / 110.0 / 164.0 / 224** | — | — | — | — |

- **Memory scaling warning**: Transition1x has max $N = 23$ ($3N = 69$, $4{,}692$ directed edges/sample). `bh-pilot` has max $N = 224$ ($3N = 672$, **$450{,}912$ directed edges/sample — 96x Transition1x**). In `LEFTNet`, `GCLMessage` runs over every edge in `edge_index` (`O((3N)^2)`), so training on 46 GB VRAM will require small batch sizes (`bz = 1–4` with gradient accumulation) or capping inter-fragment edges (e.g., matching-atom or sparse inter-fragment attention) in follow-up model work.

### 3.2 Complete Element Inventory & Formal / Total Charge Distribution

**12 elements present in `bh-pilot`** (vs. 4 in Transition1x: `H, C, N, O`; 5 in QM9/OAReactDiff `ATOM_MAPPING`: `H, C, N, O, F`):

| `BH_ATOM_MAPPING` Index | Atomic Number `Z` | Symbol | Total Atoms (4,117 recs) | Record Coverage | In Transition1x? | In `OAReactDiff` `C2A`? | In `React-OT` `C2A`? |
| ---: | ---: | :---: | ---: | ---: | :---: | :---: | :---: |
| 0 | 1 | `H` | 233,400 | 4,117 / 4,117 (100.0%) | Yes | Yes | Yes |
| 1 | 6 | `C` | 186,030 | 4,117 / 4,117 (100.0%) | Yes | Yes | Yes |
| 2 | 7 | `N` | 13,846 | 3,742 / 4,117 (90.9%) | Yes | Yes | Yes |
| 3 | 8 | `O` | 7,740 | 3,068 / 4,117 (74.5%) | Yes | Yes | Yes |
| 4 | 9 | `F` | 3,214 | 1,006 / 4,117 (24.4%) | No (QM9 slot) | Yes | Yes |
| 5 | 14 | `Si` | 95 | 87 / 4,117 (2.1%) | No | No | Yes |
| 6 | 15 | `P` | 4,437 | 3,867 / 4,117 (93.9%) | No | No | Yes |
| 7 | 16 | `S` | 572 | 533 / 4,117 (12.9%) | No | No | Yes |
| 8 | 17 | `Cl` | 1,195 | 1,005 / 4,117 (24.4%) | No | No | Yes |
| 9 | 35 | `Br` | 1,485 | 1,477 / 4,117 (35.9%) | No | No | **No** |
| 10 | 46 | `Pd` | 3,975 | 3,975 / 4,117 (96.6%) | No | No | **No** |
| 11 | 53 | `I` | 169 | 169 / 4,117 (4.1%) | No | No | **No** |

- Preserving indices `0..4` as `{1:0, 6:1, 7:2, 8:3, 9:4}` keeps Transition1x/QM9 element slots backward-compatible when expanding `node_nfs` from `[9, 9, 9]` to **`[16, 16, 16]`** (`3 pos + 12 one_hot + 1 atomic_number_Z`).

**Total molecular charge & atom-level formal charges**:
- **Total charge** (`charge == total_charge` across all 4,117 records; all `multiplicity = 1`):
  - `q = -1`: **372** records — exclusively monodentate `DEP-TS-tBuO` (`mono_P`: 336, `NHC`: 22, `mono_P_hetero`: 14).
  - `q = 0`: **3,617** records — all `L`, `LPd`, `OA`, `OA-TS`, `amido`, `RE-TS`, `BHE-TS`, monodentate `amine_adduct` (459), monodentate `DEP-TS-MTBD` (309), and bidentate `bis_P` `DEP-TS-tBuO` (57).
  - `q = +1`: **128** records — exclusively halide-dissociated bidentate `bis_P` `amine_adduct` (67) and `DEP-TS-MTBD` (61).
- **Atom-level formal charges** in `units_smiles` (reflecting the zero-arrow ionic Pd(II) representation):
  - `q = 0`: 210,888 heavy/explicit atoms; `q = +2`: `('Pd', +2): 3,876` (all Pd(II) complexes; `99` `LPd` are neutral Pd(0)); `q = -1`: `('C', -1): 3,876` (aryl carbanion `[c-]`), `('Br', -1): 1,431`, `('N', -1): 1,385` (amido `[N-]`), `('Cl', -1): 703`, `('O', -1): 449` (`tBuO-` 429 + `OTf-`/nitro/phenoxide 20), `('I', -1): 166`; `q = +1`: `('N', +1): 14` (nitro groups in aryl substrates).

### 3.3 Exact Source File Sizes, Serialized `(R, TS, P)` Estimates, and Git LFS Boundary

**Actual on-disk sizes of `units_dataset_pilot_full_clean` on the single-GPU Linux host**:

| Path (relative to dataset root) | Type | Files | Exact Bytes | Size (MiB) | Git Policy |
| --- | --- | ---: | ---: | ---: | --- |
| `pyg_raw/` (`bh_{all,train,val,test}_0.npy`) | Dir | 4 | 228,031,919 | **217.47 MiB** | **NEVER commit** (`bh_all_0.npy` alone = 108.74 MiB > 100 MiB hard block) |
| `sdfs/` | Dir | 4,117 | 38,468,788 | 36.69 MiB | **NEVER commit** (4,117 raw SDF files) |
| `units_records.jsonl` | File | 1 | 33,075,689 | 31.54 MiB | Keep out of git (canonical source on GPU host) |
| `xyzs/` | Dir | 4,117 | 20,849,944 | 19.88 MiB | **NEVER commit** (4,117 raw XYZ files) |
| `units_records.parquet` | File | 1 | 11,774,327 | 11.23 MiB | Keep out of git (single-species source) |
| `units_bench_manifest.json` | File | 1 | 9,599,667 | 9.15 MiB | Keep out of git |
| `units_records.csv` | File | 1 | 3,342,098 | 3.19 MiB | Keep out of git |
| `excluded_records.jsonl` | File | 1 | 145,770 | 0.14 MiB | Optional small audit ledger |
| `dataset_summary.json`, `verify/`, `verify.log` | Files | 3 | 11,826 | 0.01 MiB | Plain git (JSON/text metadata) |
| **Total source directory** | — | **8,247** | **345,300,028** | **329.30 MiB** | — |

**Empirically benchmarked serialized sizes for all `2,193` `(R, TS, P)` triples** (measured on real `bh-pilot` atom counts & coordinates via the read-only Python 3.11 environment on the single-GPU Linux host):

| Serialization Format (2,193 triples: `pos_r`, `pos_ts`, `pos_p`, `atomic_numbers`, metadata) | Exact Bytes | Size (MiB) | Per-Split Max (`train` ~75%) | vs. GitHub 50 MiB Warn / 100 MiB Block |
| --- | ---: | ---: | ---: | --- |
| **Ragged CSR `.npz` compressed (`float32` coords, `int16` Z)** | **8,619,663** | **8.22 MiB** | **~6.17 MiB** | Well under 50 MiB |
| Ragged CSR `.npz` uncompressed (`float32`) | 9,793,654 | 9.34 MiB | ~7.00 MiB | Well under 50 MiB |
| Ragged CSR `.pt` (`float32`) | 9,794,572 | 9.34 MiB | ~7.00 MiB | Well under 50 MiB (do not commit `.pt` caches) |
| `ProcessedTS1x`-style `.pkl` (`float32`) | 10,094,380 | 9.63 MiB | ~7.22 MiB | Well under 50 MiB (unsafe/pickle — avoid as canonical store) |
| Parquet (`zstd`, flattened coord lists) | 12,761,449 | 12.17 MiB | ~9.13 MiB | Well under 50 MiB |
| Parquet (`snappy`, flattened coord lists) | 15,210,211 | 14.51 MiB | ~10.88 MiB | Well under 50 MiB |
| `ProcessedTS1x`-style `.pkl` (`float64`) | 25,075,027 | 23.91 MiB | ~17.93 MiB | Under 50 MiB, unnecessary 2.9x bloat |

- **Git LFS boundary**: `OAReactDiff/.gitattributes` currently tracks `*.ckpt` via LFS (`pretrained-ts1x-diff.ckpt` = `203.21 MiB`). Even for all 2,193 assembled `(R, TS, P)` triples, split-partitioned `npz` (`~6.2 / 1.1 / 0.9 MiB`) + `manifest.parquet` (`< 2 MiB`) stays **< 10 MiB total** — comfortably below GitHub's 50 MiB warning and 100 MiB hard block. **Policy**: track any binary dataset artifact `>= 25 MiB` (or future scaled BH datasets >5,000 triples) with Git LFS (`*.npz`, `*.parquet` under `data/`), or host immutable versioned releases in external object/artifact storage referenced by SHA-256 manifest in git; **never** commit raw `sdfs/`, `xyzs/`, `pyg_raw/*.npy`, `.pt` caches, or binaries `> 100 MiB`.

---

## 4. Proposal: ONE Shared `(R, TS, P)` `bh-pilot` Dataset Convention (`OAReactDiff` + `React-OT`)

To eliminate dual-format drift between `OAReactDiff` and `React-OT` while honoring strict zero-leakage splits and `ADR-0001` provenance gates, we propose **`bh_rtp.v1`**: a split-partitioned, pickle-free **Ragged CSR `.npz` + Parquet Manifest + JSON Metadata** bundle with a lightweight shared dataset adapter (`ProcessedBHReaction`).

### 4.1 On-Disk Layout

```text
data/bh_pilot_rtp_v1/               # Generated externally; only small manifests or LFS-tracked splits in git
├── metadata.json                   # Schema version, BH_ATOM_MAPPING (12 elems), split counts, SHA-256s
├── manifest.parquet                # 1 row per (R, TS, P) reaction: all provenance, pairing & chemistry columns
├── train.npz                       # Ragged CSR float32 coordinates + int16 atomic numbers (ligand-grouped train)
├── val.npz                         # Ligand-grouped val (0 ligand overlap with train/test)
└── test.npz                        # Ligand-grouped test (0 ligand overlap with train/val)
```

### 4.2 Exact Array Keys (`{train,val,test}.npz`)

For $K$ reactions in a split with total atoms $M = \sum_{k=0}^{K-1} N_k$:

| Key | Dtype | Shape | Semantics |
| --- | --- | --- | --- |
| `ptr` | `int64` | `(K + 1,)` | CSR atom offsets (`ptr[0]=0`, `ptr[K]=M`); reaction $k$ spans `[ptr[k]:ptr[k+1]]` |
| `num_atoms` | `int32` | `(K,)` | $N_k = \texttt{ptr}[k+1] - \texttt{ptr}[k]$ (identical for R, TS, and P — strictly atom-conserved) |
| `atomic_numbers` | `int16` | `(M,)` | Atomic number `Z` in `{1,6,7,8,9,14,15,16,17,35,46,53}` (shared 1-to-1 order across R, TS, P) |
| `pos_r` | `float32` | `(M, 3)` | Reactant coordinates (Å): **zero-COM**, **1-to-1 atom-mapped** to `pos_ts`, **Kabsch-aligned** to `pos_ts` |
| `pos_ts` | `float32` | `(M, 3)` | TS coordinates (Å): **zero-COM**, canonical anchor frame |
| `pos_p` | `float32` | `(M, 3)` | Product coordinates (Å): **zero-COM**, **1-to-1 atom-mapped** to `pos_ts`, **Kabsch-aligned** to `pos_ts` |
| `total_charge` | `int8` | `(K,)` | Net molecular charge $\in \{-1, 0, +1\}$ (fed into `condition` of shape `(K, 1)`) |
| `multiplicity` | `int8` | `(K,)` | Spin multiplicity (`1` for all `bh-pilot` records) |
| `single_fragment` | `int8` | `(K,)` | `0` for bimolecular/multi-component BH reactions (compatible with `single_frag_only=False`) |
| `reactive_mask` | `bool` | `(M,)` | True for `reactive_atom_indexes` (reaction core atoms for core-RMSD & weighting) |
| `ts_guess` *(optional)* | `float32` | `(M, 3)` | Optional initial TS guess for `React-OT` (`mapping_initial="GUESS"`); omitted when `mapping_initial="RP"` |

**Why this coordinate convention works for BOTH frameworks**:
1. **Per-fragment zero-COM** satisfies `OAReactDiff`'s `assert_mean_zero_with_mask` and `React-OT`'s `EnSB` centering without rescaling.
2. **1-to-1 atom mapping + Kabsch alignment (`R` and `P` aligned to `TS`)** ensures `React-OT`'s linear midpoint `x1 = (r_pos + p_pos) / 2` and `batch_rmsd_sb(..., same_order=True)` are physically valid, while `OAReactDiff` remains completely unaffected (its object-aware `LEFTNet` is invariant to per-fragment rotations/permutations, and `same_order=True` avoids factorial permutation blow-up during RMSD evaluation on 100–224 atom complexes).
3. **Partner-fragment placement rule**: For multi-molecule `R` or `P` endpoints (e.g., `LPd ··· Ar-X`, `amine_adduct ··· MTBD`, `amido ··· [MTBD-H]+ ··· X-`), assembled partner fragments MUST be placed at a physically realistic encounter distance (heavy-atom contact `2.5–4.5 Å`, strictly `< 10.0 Å`) so `LEFTNet.assemble_nodemask` (`cutoff = 10.0 Å`) keeps each fragment a single connected cutoff component.

### 4.3 Exact Manifest Columns (`manifest.parquet`)

| Column Group | Columns | Purpose |
| --- | --- | --- |
| **Identity & Split** | `reaction_id`, `graph_id`, `paired_graph_id`, `ligand_id`, `ligand_class`, `split` (`train`/`val`/`test`), `ts_class` (`OA-TS`, `DEP-TS-MTBD`, `DEP-TS-tBuO`, `RE-TS`, `BHE-TS`), `n_atoms`, `total_charge`, `multiplicity` | Exact ligand-grouped split preservation (0 leakage), stratified evaluation by elementary step and ligand class (`mono_P`, `bis_P`, `NHC`, `mono_P_hetero`). |
| **Pairing & Partner Provenance** | `pairing_tier` (`core_both`, `core_one`, `ts_only`), `source_r_conformer_id`, `source_ts_conformer_id`, `source_p_conformer_id`, `endpoint_provenance_r`, `endpoint_provenance_p` (`bh_pilot_minimum` / `assembled_from_core_plus_partner` / `irc_relaxed_from_ts`), `partner_fragments_r`, `partner_fragments_p` (JSON list of added species + formulas + charges), `atom_mapping_source` (`same_graph_id_exact` / `reactive_core_subgraph_isomorphism`), `kabsch_rmsd_r_ts`, `kabsch_rmsd_p_ts` | Full auditability of which atoms came directly from `bh-pilot` minima vs. partner-fragment assembly; allows filtering to `core_both` (`n = 1,470`) vs. full `2,193`. |
| **Reaction Core & Chemistry** | `smiles_r`, `smiles_ts`, `smiles_p`, `units_smiles_ts`, `reactive_atom_indexes`, `reactive_atom_detail_json`, `leaving_group` (`Br`/`Cl`/`I`/`OTf`/`none`), `base_species` (`none`/`MTBD`/`tBuO-`), `zero_arrows_verified` | Deterministic metal-aware post-generation validation without `bond_analyze.py` or `xTB`. |
| **Geometry & Energy Provenance** | `geometry_level`, `opt_conv_tier` (`sampling_only_xtb_steered_md` vs. future `uma_anysolv_converged_saddle`), `ts_status` (`steered_seed` vs. `converged_saddle`), `dataset_gate`, `uma_converged`, `sp_pending`, `source_ts_xyz_sha256` | Prevents accidental mixing of `xTB` TS seeds with future `UMA-S-1.1 + AnySolv` (`ADR-0001`) converged saddles. |

### 4.4 Shared Loader & Minimal Code Patches Needed in Both Repos

A thin `ProcessedBHReaction(BaseDataset)` adapter loads `{split}.npz` + `manifest.parquet` using `BH_ATOM_MAPPING` (12 elements -> `node_nfs = [16, 16, 16]`), populates `condition` from `total_charge`, and emits the exact `collate_fn` tuple `(representations, conditions)` consumed by both `DDPMModule` (`OAReactDiff`) and `SBModule` (`React-OT`):

1. **`OAReactDiff` required patches** (implementation ticket, not this research branch):
   - Parameterize `atom_mapping` in `BaseDataset` (`oa_reactdiff/dataset/base_dataset.py#L8-L15`, `#L146-L156`), replace hardcoded `3 + 5 + 1` in `oa_reactdiff/diffusion/en_diffusion.py#L325` with `self.node_nfs[0]`, and expand `C2A` / `assemble_sample_inputs` in `oa_reactdiff/utils/sampling_tools.py#L64-L126` to all 12 BH elements.
   - Pass `same_order=True` to `batch_rmsd` / `pymatgen_rmsd` (`oa_reactdiff/analyze/rmsd.py#L54-L99`) to avoid factorial permutation hang on 100–224 atom molecules.
   - Pass `total_charge` into `self.data["condition"]` (`condition_nf = 1`) and make `DDPMModule.setup` accept configurable split paths instead of hardcoded `train_addprop.pkl`.
2. **`React-OT` required patches**:
   - Add `BH_ATOM_MAPPING` to `reactot/dataset/datasets_config.py`, add `35: "Br", 46: "Pd", 53: "I"` to `C2A` in `reactot/utils/sampling_tools.py#L114-L141`, remove the `{C,H,O,N}` and `atom_count > 50` restrictions in `reactot/run_model.py#L13-L44`, enable `total_charge -> condition` in `reactot/dataset/transition1x.py#L144-L153`, and tune `DynamicBatchSampler` (`max_num`) for `N <= 224` (`N^2 <= 50,176`) on 46 GB VRAM.
3. **Out-of-git hygiene**:
   - **Never commit** raw `sdfs/`, `xyzs/`, `pyg_raw/*.npy`, `.pt` caches, or binaries `> 100 MiB`.
   - Keep `bh_pilot_rtp_v1/{train,val,test}.npz` + `manifest.parquet` (`~10 MiB` total) versioned via external artifact storage or Git LFS (`*.npz`, `*.parquet` in `.gitattributes` if size grows past `25 MiB` in future multi-conformer / converged-saddle releases).
