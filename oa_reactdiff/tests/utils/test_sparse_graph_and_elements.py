"""Unit tests for sparse 3-fragment graph construction, element vocabulary, and charge modes."""

from __future__ import annotations

import pytest
import torch

from oa_reactdiff.dataset.elements import (
    BH_ATOM_MAPPING,
    BH_ATOMIC_NUMBERS,
    BH_C2A,
    BH_ELEMENT_SYMBOLS,
    BH_MAX_ATOMIC_NUMBER,
    BH_NODE_NFS,
    CHARGE_MODES,
    DEFAULT_CHARGE_MODE,
    encode_element_features,
    encode_nuclear_charge,
)
from oa_reactdiff.utils._graph_tools import (
    GRAPH_MODE_DENSE,
    get_edges_index,
    get_edges_index_sparse,
    get_graph_edges_index,
    get_n_frag_switch,
    get_subgraph_mask,
)


# ---------------------------------------------------------------- element vocabulary
def test_bh_atom_mapping_12_elements():
    assert BH_ELEMENT_SYMBOLS == [
        "H", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "Pd", "I"
    ]
    assert BH_ATOMIC_NUMBERS == [1, 6, 7, 8, 9, 14, 15, 16, 17, 35, 46, 53]
    assert BH_ATOM_MAPPING == {
        1: 0, 6: 1, 7: 2, 8: 3, 9: 4, 14: 5, 15: 6, 16: 7, 17: 8, 35: 9, 46: 10, 53: 11
    }
    # H..F keep indices 0..4; no Boron (Z=5)
    for z, idx in zip([1, 6, 7, 8, 9], range(5)):
        assert BH_ATOM_MAPPING[z] == idx
    assert 5 not in BH_ATOM_MAPPING
    assert BH_NODE_NFS == [16, 16, 16]
    assert BH_MAX_ATOMIC_NUMBER == 53.0
    assert BH_C2A[46] == "Pd" and BH_C2A[53] == "I"


def test_charge_modes_encoding():
    z = [1, 6, 7, 8, 9, 46, 53]
    raw = encode_nuclear_charge(z, charge_mode="raw")
    rescaled = encode_nuclear_charge(z, charge_mode="rescale_max_z")
    dropped = encode_nuclear_charge(z, charge_mode="drop")
    assert raw.shape == (7, 1)
    assert torch.allclose(raw.squeeze(1), torch.tensor([1., 6., 7., 8., 9., 46., 53.]))
    assert torch.allclose(rescaled.squeeze(1), torch.tensor(z, dtype=torch.float32) / 53.0)
    assert torch.all(dropped == 0.0)
    assert DEFAULT_CHARGE_MODE in CHARGE_MODES
    with pytest.raises(ValueError):
        encode_nuclear_charge(z, charge_mode="bogus")


def test_encode_element_features_shape_and_unknown():
    z = [1, 6, 46, 53]
    feats = encode_element_features(z, charge_mode="rescale_max_z")
    assert feats.shape == (4, 12 + 1)
    # one-hot rows
    assert feats[:, :-1].sum(dim=1).tolist() == [1.0, 1.0, 1.0, 1.0]
    assert int(feats[0, :-1].argmax()) == 0  # H
    assert int(feats[2, :-1].argmax()) == 10  # Pd
    assert int(feats[3, :-1].argmax()) == 11  # I
    assert torch.allclose(feats[:, -1], torch.tensor([1 / 53.0, 6 / 53.0, 46 / 53.0, 1.0]))
    with pytest.raises(KeyError):
        encode_element_features([5], charge_mode="drop")  # Boron not in vocabulary


# -------------------------------------------------------------------- sparse graphs
def _batch_fragments(n_atoms_per_sample):
    """Return (fragments_nodes, pos, combined_mask) in fragment-major order."""
    fragments_nodes = [
        torch.tensor(n_atoms_per_sample, dtype=torch.long) for _ in range(3)
    ]
    total = sum(n_atoms_per_sample) * 3
    # deterministic coordinates
    torch.manual_seed(0)
    pos = torch.randn(total, 3) * 6.0
    # zero-COM per fragment per sample to mimic dataset
    combined_mask_list = []
    offset = 0
    for f in range(3):
        for m, n in enumerate(n_atoms_per_sample):
            p = pos[offset : offset + n]
            pos[offset : offset + n] = p - p.mean(dim=0, keepdim=True)
            combined_mask_list.append(torch.full((n,), m, dtype=torch.long))
            offset += n
    combined_mask = torch.cat(combined_mask_list)
    return fragments_nodes, pos, combined_mask


def test_sparse_graph_edge_count_single_sample_no_cross_leak():
    # single sample, 4 atoms per fragment, all within cutoff
    fragments_nodes = [torch.tensor([4]) for _ in range(3)]
    torch.manual_seed(0)
    pos = torch.randn(12, 3) * 0.5
    combined_mask = torch.zeros(12, dtype=torch.long)

    edges_sparse = get_edges_index_sparse(fragments_nodes, pos, intra_cutoff=10.0)
    # intra: 3 fragments * 4*3 directed = 36; inter: 3 fragment pairs * 2 dirs * 4 atoms = 24
    assert edges_sparse.shape == (2, 36 + 24)
    # no self-loops
    assert not torch.any(edges_sparse[0] == edges_sparse[1])
    # every edge has no cross-sample leak (single sample trivially)
    # verify intra edges only connect same fragment & within cutoff
    n_frag_switch = get_n_frag_switch(fragments_nodes)
    sub_mask = get_subgraph_mask(edges_sparse, n_frag_switch)
    intra = edges_sparse[:, sub_mask == 1]
    inter = edges_sparse[:, sub_mask == 0]
    assert intra.shape[1] == 36
    assert inter.shape[1] == 24
    d = (pos[intra[0]] - pos[intra[1]]).norm(dim=-1)
    assert torch.all(d <= 10.0)
    # inter edges: 1-to-1 atom mapped: i%4 == j%4 (within fragment-major 4-atom blocks)
    assert torch.all((inter[0] % 4) == (inter[1] % 4))


def test_sparse_graph_no_cross_sample_leaks_batched():
    # 2 samples with different atom counts (3 and 5); cutoff small so only some intra survive
    fragments_nodes, pos, combined_mask = _batch_fragments([3, 5])
    edges = get_edges_index_sparse(fragments_nodes, pos, intra_cutoff=4.0)
    # Fragment-major layout: R = [sample0(3), sample1(5)], TS = [sample0(3), sample1(5)], P = ...
    # Build per-node (sample_id, fragment_id, atom_index) labels as the reference would.
    n_per_frag = [3, 5]
    starts = [0, 3, 8, 11, 16, 19]  # cumulative per fragment
    labels = []
    for f in range(3):
        for m, n in enumerate(n_per_frag):
            for a in range(n):
                labels.append((m, f, a))
    src, dst = edges[0].tolist(), edges[1].tolist()
    for i, j in zip(src, dst):
        mi, fi, ai = labels[i]
        mj, fj, aj = labels[j]
        assert mi == mj, f"cross-sample leak {i}->{j}"
        if fi == fj:
            # intra: no self loop and within cutoff
            assert i != j
            assert float((pos[i] - pos[j]).norm()) <= 4.0
        else:
            # inter: 1-to-1 atom-mapped same atom index, bidirectional edge exists
            assert ai == aj, f"inter edge not 1:1 {i}->{j}"
    # every inter pair must exist bidirectionally
    edge_set = set(zip(src, dst))
    for i, j in list(edge_set):
        if labels[i][1] != labels[j][1]:
            assert (j, i) in edge_set


def test_sparse_graph_symmetry_intra_directed_not_necessarily_symmetric_outside_cutoff():
    # Two atoms 9 A apart within one fragment with cutoff 5: no edge between them.
    fragments_nodes = [torch.tensor([2]), torch.tensor([2]), torch.tensor([2])]
    pos = torch.zeros(6, 3)
    # R fragment: atom0 at 0, atom1 at 9; TS/P fragments put close pairs within cutoff
    pos[0] = torch.tensor([0.0, 0.0, 0.0]); pos[1] = torch.tensor([9.0, 0.0, 0.0])
    pos[2] = torch.tensor([0.0, 0.0, 0.0]); pos[3] = torch.tensor([1.0, 0.0, 0.0])
    pos[4] = torch.tensor([0.0, 0.0, 0.0]); pos[5] = torch.tensor([1.0, 0.0, 0.0])
    edges = get_edges_index_sparse(fragments_nodes, pos, intra_cutoff=5.0)
    pairs = set(zip(edges[0].tolist(), edges[1].tolist()))
    # R intra: no edges between 0 and 1
    assert (0, 1) not in pairs and (1, 0) not in pairs
    # TS intra directed pair both directions
    assert (2, 3) in pairs and (3, 2) in pairs
    # inter 1:1: 6 atoms * 3 fragment pairs * 2 = 12 inter? 3 pairs *2 dirs*2 atoms=12
    # plus TS intra 2 + P intra 2 = 4; total 16
    assert edges.shape[1] == 16


def test_dense_mode_backward_compatible_default():
    fragments_nodes, pos, combined_mask = _batch_fragments([3, 5])
    edges_dense = get_graph_edges_index(
        GRAPH_MODE_DENSE, combined_mask, fragments_nodes, pos
    )
    edges_ref = get_edges_index(combined_mask, remove_self_edge=True)
    assert torch.equal(edges_dense, edges_ref)


def test_sparse_rejects_non_atom_conserved_fragments():
    fragments_nodes = [torch.tensor([3]), torch.tensor([4]), torch.tensor([3])]
    pos = torch.randn(10, 3)
    with pytest.raises(ValueError):
        get_edges_index_sparse(fragments_nodes, pos)


def test_assemble_nodemask_vectorized_matches_reference():
    """Vectorized assemble_nodemask must match a connected-components reference.

    Reference = union-find/DFS over the undirected graph (equivalent to the intended
    meaning: one label per connected component of the cutoff graph).  Labels are
    compared as a partition (relabel-invariant) so ids may differ.
    """
    from oa_reactdiff.model.leftnet import LEFTNet

    def reference_components(edge_index, n_nodes):
        parent = list(range(n_nodes))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        i_idx, j_idx = edge_index
        for a, b in zip(i_idx.tolist(), j_idx.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
        return [find(x) for x in range(n_nodes)]

    cases = [
        # symmetric chain 0<->1<->2<->3<->4 (one component)
        (5, torch.tensor([[0, 1, 2, 3, 4], [1, 0, 3, 2, 4]])),
        # two components {0,1,2} and {3,4}, plus isolated 5
        (6, torch.tensor([[0, 1, 1, 2, 2, 0, 3, 4], [1, 0, 2, 1, 0, 2, 4, 3]])),
        # no edges -> each node its own component
        (4, torch.zeros((2, 0), dtype=torch.long)),
        # pairs (0,1), (2,3), (4,5) plus isolated 6
        (7, torch.tensor([[0, 1, 2, 3, 4, 5], [1, 0, 3, 2, 5, 4]])),
    ]
    for n_nodes, edges in cases:
        pos = torch.zeros(n_nodes, 3)
        got = LEFTNet.assemble_nodemask(edges, pos)
        ref = reference_components(edges, n_nodes)
        assert got.dtype == torch.float32
        assert got.shape == (n_nodes,)
        # Partition equivalence: equal labels in got iff same component in ref.
        same_got = got[:, None] == got[None, :]
        same_ref = torch.tensor([[ref[a] == ref[b] for b in range(n_nodes)] for a in range(n_nodes)])
        assert torch.equal(same_got, same_ref), (got.tolist(), ref)
        # Labels are contiguous 0..C-1
        unique = sorted(set(int(x) for x in got.tolist()))
        assert unique == list(range(len(unique)))
