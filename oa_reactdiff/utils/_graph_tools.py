"""Utility functions for graphs."""
from typing import List, Optional

import numpy as np
import torch
from torch import Tensor

# Graph construction modes for the three-fragment diffusion model.
GRAPH_MODE_DENSE = "dense"
GRAPH_MODE_INTRA_RADIUS_PLUS_ONE_TO_ONE_INTER = "intra_radius_plus_one_to_one_inter"
GRAPH_MODES = (GRAPH_MODE_DENSE, GRAPH_MODE_INTRA_RADIUS_PLUS_ONE_TO_ONE_INTER)
DEFAULT_INTRA_CUTOFF_ANGSTROM = 10.0


def validate_graph_mode(graph_mode: str) -> str:
    if graph_mode not in GRAPH_MODES:
        raise ValueError(
            f"Unknown graph_mode {graph_mode!r}; expected one of {list(GRAPH_MODES)}"
        )
    return graph_mode


def get_edges_index(
    combined_mask: Tensor,
    pos: Optional[Tensor] = None,
    edge_cutoff: Optional[float] = None,
    remove_self_edge: bool = False,
) -> Tensor:
    r"""

    Args:
        combined_mask (Tensor): Combined mask for all fragments.
            Edges are built for nodes with the same indexes in the mask.
        pos (Optional[Tensor]): 3D coordinations of nodes. Defaults to None.
        edge_cutoff (Optional[float]): cutoff for building edges within a fragment.
            Defaults to None.
        remove_self_edge (bool): whether to remove self-connecting edge (i.e., ii).
            Defaults to False.

    Returns:
        Tensor: [2, n_edges], i for node index.
    """
    # TODO: cache batches for each example in self._edges_dict[n_nodes]
    adj = combined_mask[:, None] == combined_mask[None, :]
    if edge_cutoff is not None:
        adj = adj & (torch.cdist(pos, pos) <= edge_cutoff)
    if remove_self_edge:
        adj = adj.fill_diagonal_(False)
    edges = torch.stack(torch.where(adj), dim=0)
    return edges


def get_edges_index_sparse(
    fragments_nodes: List[Tensor],
    pos: Tensor,
    intra_cutoff: float = DEFAULT_INTRA_CUTOFF_ANGSTROM,
    remove_self_edge: bool = True,
    intra_pos_by_fragment: Optional[List[Tensor]] = None,
) -> Tensor:
    r"""Build the ``intra_radius_plus_one_to_one_inter`` edge set.

    Node ordering is fragment-major (``cat([frag_0_pos, frag_1_pos, ...])``), i.e. the
    same ordering produced by ``BaseDataset.collate_fn`` and consumed by
    ``EnVariationalDiffusion``.

    For every reaction sample ``m`` in the batch:

    * **Intra-fragment edges:** all directed pairs ``(i, j)`` belonging to the same
      fragment with ``i != j`` and ``||pos_i - pos_j|| <= intra_cutoff``.
    * **Inter-fragment edges:** bidirectional 1-to-1 atom-mapped edges connecting atom
      ``k`` of fragment ``a`` to atom ``k`` of fragment ``b`` for every pair of
      fragments ``a < b`` and every atom ``k``.  Because the three fragments share a
      1-to-1 atom order, every atom keeps its counterpart edges across
      ``R <-> TS <-> P`` without ever creating cross-sample edges.

    Args:
        fragments_nodes: per-fragment ``(B,)`` atom-count tensors.  The fragments must
            be atom-conserved (identical counts for each sample in the batch); a
            ``ValueError`` is raised otherwise.
        pos: ``(M, 3)`` coordinates in fragment-major node order (full concatenated
            node positions; also used for inter-fragment edges).
        intra_cutoff: intra-fragment distance cutoff in Angstrom.
        remove_self_edge: if True, never emit ``(i, i)`` self-loops.
        intra_pos_by_fragment: optional per-fragment ``(N_frag_total, 3)`` position
            tensors used ONLY to decide intra-fragment edges for that fragment.  This
            lets inference build the unknown fragment's intra graph from observable
            (fixed-anchor) coordinates without ever reading the target fragment's
            hidden positions.  When ``None``, the corresponding slice of ``pos`` is
            used (training and dense semantics).

    Returns:
        Tensor: ``[2, n_edges]`` long tensor, sorted by ``(src, dst)``.
    """
    if len(fragments_nodes) == 0:
        raise ValueError("fragments_nodes must contain at least one fragment")
    n_fragments = len(fragments_nodes)
    batch_sizes = [int(t.shape[0]) for t in fragments_nodes]
    if len(set(batch_sizes)) != 1:
        raise ValueError(f"All fragments must share the batch size, got {batch_sizes}")
    batch_size = batch_sizes[0]
    device = pos.device

    sizes = torch.stack([t.long().to(device) for t in fragments_nodes], dim=1)
    if n_fragments > 1 and not torch.all(sizes == sizes[:, :1]):
        raise ValueError(
            "Sparse graph mode requires atom-conserved fragments (identical atom "
            f"counts across R/TS/P per sample); got sizes {sizes.tolist()}"
        )
    n_atoms = sizes[:, 0]  # (B,)

    # Fragment-major global indices: fragment f spans
    # [frag_start[f], frag_start[f] + sum(n_atoms)).
    frag_totals = n_atoms.sum()  # all fragments share the same per-sample counts
    frag_start = [f * int(frag_totals) for f in range(n_fragments)]
    offsets = torch.zeros(batch_size + 1, dtype=torch.long, device=device)
    offsets[1:] = torch.cumsum(n_atoms, dim=0)

    edge_parts = []
    for m in range(batch_size):
        n = int(n_atoms[m].item())
        if n == 0:
            continue
        start = int(offsets[m].item())
        # Intra-fragment: radius cutoff, directed, no self-loops.  Per-fragment
        # intra positions may be overridden (causal inference anchor).
        for f in range(n_fragments):
            base = frag_start[f] + start
            if intra_pos_by_fragment is not None and intra_pos_by_fragment[f] is not None:
                frag_pos = intra_pos_by_fragment[f][start : start + n]
            else:
                frag_pos = pos[base : base + n]
            dist = torch.cdist(frag_pos, frag_pos)
            adj = dist <= float(intra_cutoff)
            if remove_self_edge:
                adj = adj.fill_diagonal_(False)
            src, dst = torch.where(adj)
            if src.numel():
                edge_parts.append(torch.stack([src + base, dst + base], dim=0))
        # Inter-fragment: bidirectional 1-to-1 atom-mapped edges for every pair.
        if n > 0:
            k = torch.arange(n, dtype=torch.long, device=device)
            for a in range(n_fragments):
                for b in range(a + 1, n_fragments):
                    a_ids = frag_start[a] + start + k
                    b_ids = frag_start[b] + start + k
                    edge_parts.append(torch.stack([a_ids, b_ids], dim=0))
                    edge_parts.append(torch.stack([b_ids, a_ids], dim=0))

    if not edge_parts:
        return torch.zeros((2, 0), dtype=torch.long, device=device)
    edge_index = torch.cat(edge_parts, dim=1)
    # Deterministic ordering by (src, dst).
    n_total = pos.size(0)
    keys = edge_index[0] * n_total + edge_index[1]
    _, order = torch.sort(keys)
    return edge_index[:, order]


def get_graph_edges_index(
    graph_mode: str,
    combined_mask: Tensor,
    fragments_nodes: List[Tensor],
    pos: Tensor,
    intra_cutoff: float = DEFAULT_INTRA_CUTOFF_ANGSTROM,
    intra_pos_by_fragment: Optional[List[Tensor]] = None,
) -> Tensor:
    r"""Dispatch edge construction by ``graph_mode``.

    ``"dense"`` is the backward-compatible upstream all-pairs graph (does not use
    positions at all); ``"intra_radius_plus_one_to_one_inter"`` is the sparse
    3-fragment graph built from per-sample atom counts (never derived from
    ``combined_mask`` so cross-sample leaks are impossible by construction).
    ``intra_pos_by_fragment`` is only honored in sparse mode (see
    :func:`get_edges_index_sparse`).
    """
    validate_graph_mode(graph_mode)
    if graph_mode == GRAPH_MODE_DENSE:
        return get_edges_index(combined_mask, remove_self_edge=True)
    return get_edges_index_sparse(
        fragments_nodes=fragments_nodes,
        pos=pos,
        intra_cutoff=intra_cutoff,
        intra_pos_by_fragment=intra_pos_by_fragment,
    )


def build_causal_fragment_intra_positions(
    xh_fragments: List[Tensor],
    fragments_nodes: List[Tensor],
    frag_fixed: Optional[List[int]],
    pos_dim: int,
) -> Optional[List[Tensor]]:
    r"""Per-fragment intra-edge position anchors for *inference* (causal, leak-free).

    For each fragment ``f``:

    * If ``f`` is in ``frag_fixed`` (its coordinates are observed inputs, e.g.
      reactant/product in inpainting), its intra edges come from its own positions.
    * Otherwise (an unknown target fragment, e.g. the TS in inpainting), its intra
      edges are built from the 1:1 atom-mapped positions of the fixed fragments:
      the element-wise mean of the fixed fragments' position tensors (differentiable
      per-atom anchor, never reading the target's hidden coordinates).  Because the
      fragments share a 1:1 atom order (enforced by the sparse graph mode), this is
      a well-defined, deterministic anchor.

    Returns ``None`` when no fragment is fixed (nothing observable to anchor on).
    """
    if frag_fixed is None:
        frag_fixed = []
    fixed_set = set(int(f) for f in frag_fixed)
    if not fixed_set or not xh_fragments:
        return None
    out: List[Optional[Tensor]] = []
    for f, xh in enumerate(xh_fragments):
        if f in fixed_set:
            out.append(xh[:, :pos_dim])
        else:
            fixed_positions = [
                xh_fragments[g][:, :pos_dim] for g in sorted(fixed_set) if g < len(xh_fragments)
            ]
            if not fixed_positions:
                out.append(None)
            else:
                out.append(torch.stack(fixed_positions, dim=0).mean(dim=0))
    return out


def get_subgraph_mask(edge_index: Tensor, n_frag_switch: Tensor) -> Tensor:
    r"""Filter out edges that have inter-fragment connections.
    Example:
    edge_index: [
        [0, 0, 1, 1, 2, 2],
        [1, 2, 0, 2, 0, 1],
        ]
    n_frag_switch: [0, 0, 1]
    -> [1, 0, 1, 0, 0, 0]

    Args:
        edge_index (Tensor): e_ij
        n_frag_switch (Tensor): fragment that a node belongs to

    Returns:
        Tensor: [n_edge], 1 for inner- and 0 for inter-fragment edge
    """
    subgraph_mask = torch.zeros(edge_index.size(1)).long()
    in_same_frag = n_frag_switch[edge_index[0]] == n_frag_switch[edge_index[1]]
    subgraph_mask[torch.where(in_same_frag)] = 1
    return subgraph_mask.to(edge_index.device)


def get_n_frag_switch(natm_list: List[Tensor]) -> Tensor:
    r"""Get the type of fragments to which each node belongs
    Example: [Tensor(1, 1), Tensor(2, 1)] -> [0, 0, 1, 1 ,1]

    Args:
        natm_list (List[Tensor]): [Tensor([number of atoms per small fragment])]

    Returns:
        Tensor: [n_nodes], type of fragment each node belongs to
    """
    shapes = [natm.shape[0] for natm in natm_list]
    assert np.std(shapes) == 0, "Tensor must be the same length for <natom_list>"
    n_frag_switch = torch.repeat_interleave(
        torch.arange(len(natm_list), device=natm_list[0].device),
        torch.tensor(
            [torch.sum(natm).item() for natm in natm_list],
            device=natm_list[0].device,
        ),
    )
    return n_frag_switch.to(natm_list[0].device)


def get_mask_for_frag(natm: Tensor) -> Tensor:
    r"""Get fragment index for each node
    Example: Tensor([2, 0, 3]) -> [0, 0, 2, 2, 2]

    Args:
        natm (Tensor): number of nodes per small fragment

    Returns:
        Tensor: [n_node], the natural index of fragment a node belongs to
    """
    return torch.repeat_interleave(
        torch.arange(natm.size(0), device=natm.device), natm
    ).to(natm.device)


def get_inner_edge_index(subgraph_mask: Tensor):
    return torch.stack(torch.where(subgraph_mask), dim=0)
