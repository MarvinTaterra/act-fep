"""FEP network: edge planning, maximum-likelihood per-ligand free energies, cycle closure.

A congeneric RBFE campaign computes ΔΔG over a *graph* of edges, not in isolation. The
network estimate (weighted least squares for per-ligand ΔG from the edge ΔΔG, fixing one
reference) is the maximum-likelihood combination — it uses redundant paths to cut variance,
exactly what established tools (FEP+, OpenFE) do. Cycle closure (Σ ΔΔG around a cycle ≈ 0)
is the built-in QC that flags bad edges.
"""
from __future__ import annotations

import numpy as np


def plan_star(n, center=0):
    """Star map: every ligand connected to a central reference. Minimal (n-1) edges."""
    return [(center, j) for j in range(n) if j != center]


def plan_mst_plus(similarity, extra_per_node=1):
    """Maximum-similarity spanning tree + a few redundant edges (for cycle closure).
    `similarity[i,j]` higher = more similar (cheaper, more reliable edge)."""
    sim = np.asarray(similarity, dtype=float)
    n = sim.shape[0]
    # Prim's MST on -similarity (maximise similarity)
    in_tree = {0}
    edges = []
    while len(in_tree) < n:
        best = None
        for i in in_tree:
            for j in range(n):
                if j not in in_tree and (best is None or sim[i, j] > best[0]):
                    best = (sim[i, j], i, j)
        edges.append((best[1], best[2])); in_tree.add(best[2])
    # add the next-most-similar non-tree edges to create cycles
    have = {frozenset(e) for e in edges}
    cand = sorted([(sim[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                   if frozenset((i, j)) not in have], reverse=True)
    for _, i, j in cand[:extra_per_node * n]:
        edges.append((i, j))
    return edges


def _incidence(n, edges):
    B = np.zeros((len(edges), n))
    for e, (i, j) in enumerate(edges):
        B[e, j] = 1.0; B[e, i] = -1.0          # edge value ~ ΔG_j − ΔG_i
    return B


def solve_network(n, edges, ddG, ddG_err=None, ref=0):
    """Maximum-likelihood per-ligand free energies from edge ΔΔG (weighted LSQ, ΔG[ref]=0).
    Returns (dG, dG_err) arrays. Redundant edges reduce the per-ligand uncertainty."""
    B = _incidence(n, edges)
    w = (np.ones(len(edges)) if ddG_err is None
         else 1.0 / np.maximum(np.asarray(ddG_err, float), 1e-6) ** 2)
    keep = [k for k in range(n) if k != ref]
    A = B[:, keep] * np.sqrt(w)[:, None]
    b = np.asarray(ddG, float) * np.sqrt(w)
    if np.linalg.matrix_rank(A) < len(keep):
        raise ValueError(
            "FEP network is disconnected: some ligand has no path of edges to the reference, "
            "so its ΔG is undetermined. Add edges to connect every ligand.")
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cov = np.linalg.pinv(A.T @ A)
    dG = np.zeros(n); dG[keep] = sol
    err = np.zeros(n); err[keep] = np.sqrt(np.clip(np.diag(cov), 0, None))
    return dG, err


def cycle_closures(n, edges, ddG):
    """Closure (signed Σ ΔΔG) of each independent cycle — ≈0 for consistent data, a large value
    flags a bad edge.

    Uses an *integer* fundamental-cycle basis (a spanning forest + one chord per cycle), so each
    closure is the physical signed sum of edge ΔΔG in kJ/mol. An SVD null-space basis is L2-unit
    (cycle-of-length-m entries are ±1/√m), which silently attenuates the closure by 1/√m and is
    not a physical free-energy sum.
    """
    import collections
    ddG = np.asarray(ddG, float)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    tree_adj = collections.defaultdict(list)     # node -> [(neighbor, edge_index), ...]
    chords = []
    for e, (i, j) in enumerate(edges):
        ri, rj = find(i), find(j)
        if ri != rj:                             # tree edge — joins two components
            parent[ri] = rj
            tree_adj[i].append((j, e)); tree_adj[j].append((i, e))
        else:                                    # chord — closes one fundamental cycle
            chords.append((e, i, j))

    closures = []
    for ce, ci, cj in chords:
        # cycle: chord ci->cj (+ddG[ce], = ΔG_cj-ΔG_ci) then the unique tree path cj->ci.
        prev = {cj: (None, None)}                # node -> (parent_node, edge_index)
        q = collections.deque([cj])
        while q:
            u = q.popleft()
            if u == ci:
                break
            for v, te in tree_adj[u]:
                if v not in prev:
                    prev[v] = (u, te); q.append(v)
        if ci not in prev:                       # chord endpoints in different tree components
            continue
        total = ddG[ce]                          # chord traversed ci->cj
        cur = ci
        while cur != cj:                         # walk back cj-side path, signing each tree edge
            p, te = prev[cur]                    # forward traversal was p -> cur
            a, b = edges[te]
            total += ddG[te] if (p, cur) == (a, b) else -ddG[te]
            cur = p
        closures.append(float(total))
    return closures
