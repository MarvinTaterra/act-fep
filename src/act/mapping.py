"""Atom mapping for relative FEP — MCS topology + 3D geometry, the best of LOMAP and Kartograf.

The naive approach (a single RDKit MCS match) is geometrically blind: for a symmetric scaffold
`GetSubstructMatch` returns an *arbitrary* match and can flip the ring, mapping a substituent to
the wrong position — a silently broken hybrid. This module fixes that and goes further:

  * `map_ligands` — MCS for the common topology, then **3D disambiguation**: among all
    symmetry-equivalent MCS matches it picks the one whose mapped atoms overlap best in space
    (RMSD of the mapped atoms after removing the translation; there is no rotation, so the
    ligands must already share an orientation). Topologically valid *and* geometrically correct.
  * `map_ligands_3d` — a Kartograf-style pure-3D mapper (Hungarian assignment on the inter-ligand
    distance matrix + chemistry filters) for flexible / pose-driven cases where the MCS is too
    rigid.
  * `map_ligands_auto` — run both, keep the higher-scoring mapping.
  * chemistry filters (element / ring-consistency / connectivity), a LOMAP-style edge score, and
    network planning: every pair is scored (fingerprint similarity × mapping score), then a
    spanning tree plus the best redundant edges above `min_similarity` are kept.

rdkit is imported lazily, so the rest of the package imports without it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LigandMapping:
    core_A: list                 # A-ligand atom indices in the core (core_A[k] <-> core_B[k])
    core_B: list                 # corresponding B-ligand atom indices, same order
    unique_A: list               # A-only atoms (disappear)
    unique_B: list               # B-only atoms (appear)
    smarts: str = ""
    rmsd: float = float("nan")   # 3D RMSD (Å) of the mapped core, if conformers were used
    chemical_score: float = 1.0
    score_details: dict = field(default_factory=dict)

    def summary(self) -> str:
        r = "" if np.isnan(self.rmsd) else f", core RMSD {self.rmsd:.2f} Å"
        return (f"{len(self.core_A)} core, {len(self.unique_A)} unique-A, "
                f"{len(self.unique_B)} unique-B{r}")

    @property
    def n_core(self) -> int:
        return len(self.core_A)


# ---------------------------------------------------------------- geometry ----
def _coords(mol, conf_id=0):
    c = mol.GetConformer(conf_id)
    return np.array([[c.GetAtomPosition(i).x, c.GetAtomPosition(i).y, c.GetAtomPosition(i).z]
                     for i in range(mol.GetNumAtoms())])


def _kabsch_rmsd(P, Q):
    """RMSD of P after optimal rigid superposition onto Q (both (n,3))."""
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(((Pc @ R.T - Qc) ** 2).sum() / len(P)))


def _pose_rmsd(P, Q):
    """RMSD in the supplied common frame, allowing translation but not rotation."""
    Pc = P - P.mean(0); Qc = Q - Q.mean(0)
    return float(np.sqrt(np.mean(np.sum((Pc - Qc) ** 2, axis=1))))


def _has_3d(mol_A, mol_B):
    return mol_A.GetNumConformers() and mol_B.GetNumConformers()


# ----------------------------------------------------- MCS + 3D disambiguation -
def map_ligands(mol_A, mol_B, ring_matches_ring_only=True, complete_rings_only=True,
                match_valences=True, timeout=10, use_3d=True, max_matches=200):
    """MCS map with 3D disambiguation of symmetry-equivalent matches. Returns LigandMapping."""
    from rdkit import Chem
    from rdkit.Chem import rdFMCS

    res = rdFMCS.FindMCS([mol_A, mol_B], ringMatchesRingOnly=ring_matches_ring_only,
                         completeRingsOnly=complete_rings_only, matchValences=match_valences,
                         timeout=timeout)
    if res.numAtoms == 0:
        raise ValueError("no common substructure found")
    patt = Chem.MolFromSmarts(res.smartsString)
    ma = mol_A.GetSubstructMatches(patt, uniquify=False, maxMatches=max_matches)
    mb = mol_B.GetSubstructMatches(patt, uniquify=False, maxMatches=max_matches)
    if not ma or not mb:
        raise ValueError("MCS pattern did not match a molecule")

    rmsd = float("nan")
    if use_3d and _has_3d(mol_A, mol_B):
        cA, cB = _coords(mol_A), _coords(mol_B)
        best = (None, None, np.inf)
        for a in ma:                                   # vary both sides' matches (capped)
            pa = cA[list(a)]
            for b in mb:
                r = _pose_rmsd(pa, cB[list(b)])
                if (r, tuple(a), tuple(b)) < (best[2], tuple(best[0] or ()), tuple(best[1] or ())):
                    best = (list(a), list(b), r)
        mA, mB, rmsd = best
    else:
        mA, mB = list(ma[0]), list(mb[0])
    return _build_mapping(mol_A, mol_B, list(zip(mA, mB)), res.smartsString, rmsd)


# ------------------------------------------------- Kartograf-style 3D mapper ---
def map_ligands_3d(mol_A, mol_B, max_distance=0.95, allow_element_change=False,
                   ring_consistency=True):
    """Pure-3D map (Hungarian on the inter-ligand distance matrix + chemistry filters).
    Ligands must share a frame (aligned / docked poses). `max_distance` in Å."""
    from scipy.optimize import linear_sum_assignment

    if not _has_3d(mol_A, mol_B):
        raise ValueError("map_ligands_3d needs 3D conformers in a common frame")
    cA, cB = _coords(mol_A), _coords(mol_B)
    nA, nB = mol_A.GetNumAtoms(), mol_B.GetNumAtoms()
    zA = [a.GetAtomicNum() for a in mol_A.GetAtoms()]
    zB = [a.GetAtomicNum() for a in mol_B.GetAtoms()]
    D = np.sqrt(((cA[:, None, :] - cB[None, :, :]) ** 2).sum(-1))
    BIG = 1e6
    cost = D.copy()
    cost[D > max_distance] = BIG
    if not allow_element_change:
        for i in range(nA):
            for j in range(nB):
                if zA[i] != zB[j]:
                    cost[i, j] = BIG
    row, col = linear_sum_assignment(cost)
    pairs = [(int(i), int(j)) for i, j in zip(row, col) if cost[i, j] < BIG]
    if ring_consistency:
        pairs = _ring_filter(pairs, mol_A, mol_B)
    pairs = _common_graph_filter(pairs, mol_A, mol_B)
    rmsd = (_kabsch_rmsd(cA[[a for a, _ in pairs]], cB[[b for _, b in pairs]])
            if pairs else float("nan"))
    return _build_mapping(mol_A, mol_B, pairs, "", rmsd)


# ------------------------------------------------------------------- filters --
def _ring_filter(pairs, mol_A, mol_B):
    """Ring-aware filter: a ring atom maps only to a ring atom, and only when they share a ring
    *size*. This allows an in-ring element change (benzene→pyridine: 6-ring→6-ring) but blocks a
    ring break / ring-size change (6-ring→5-ring), without unmapping a whole ring for one edit."""
    out = []
    for a, b in pairs:
        aa, bb = mol_A.GetAtomWithIdx(a), mol_B.GetAtomWithIdx(b)
        if aa.IsInRing() != bb.IsInRing():
            continue
        if aa.IsInRing():
            sa = {len(r) for r in mol_A.GetRingInfo().AtomRings() if a in r}
            sb = {len(r) for r in mol_B.GetRingInfo().AtomRings() if b in r}
            if not (sa & sb):
                continue
        out.append((a, b))
    return out


def _bond_signature(bond):
    if bond is None:
        return None
    return (bool(bond.GetIsAromatic()), round(float(bond.GetBondTypeAsDouble()), 3))


def _common_graph_filter(pairs, mol_A, mol_B):
    """Keep the largest connected subgraph whose bonds agree in both molecules."""
    pairs = sorted(set((int(a), int(b)) for a, b in pairs))
    changed = True
    while changed and len(pairs) > 1:
        violations = {p: 0 for p in pairs}
        for i, p in enumerate(pairs):
            for q in pairs[i + 1:]:
                ba = mol_A.GetBondBetweenAtoms(p[0], q[0])
                bb = mol_B.GetBondBetweenAtoms(p[1], q[1])
                if _bond_signature(ba) != _bond_signature(bb):
                    violations[p] += 1; violations[q] += 1
        worst = max(violations.values(), default=0)
        changed = worst > 0
        if changed:
            drop = max((p for p, n in violations.items() if n == worst), key=lambda p: (p[0], p[1]))
            pairs.remove(drop)
    if not pairs:
        return []
    # Connectivity is defined by bonds that exist on both sides.
    adj = {p: set() for p in pairs}
    for i, p in enumerate(pairs):
        for q in pairs[i + 1:]:
            if mol_A.GetBondBetweenAtoms(p[0], q[0]) is not None and \
               mol_B.GetBondBetweenAtoms(p[1], q[1]) is not None:
                adj[p].add(q); adj[q].add(p)
    seen, comps = set(), []
    for p in pairs:
        if p in seen:
            continue
        comp, stack = [], [p]
        while stack:
            q = stack.pop()
            if q in seen:
                continue
            seen.add(q); comp.append(q); stack.extend(adj[q] - seen)
        comps.append(comp)
    return sorted(max(comps, key=lambda c: (len(c), tuple(sorted(c)))))


def _validate_pairs(pairs, mol_A, mol_B):
    if not pairs:
        raise ValueError("mapping contains no chemically valid common graph")
    filtered = _common_graph_filter(pairs, mol_A, mol_B)
    if len(filtered) != len(pairs):
        raise ValueError("mapping does not preserve bond connectivity/order in both molecules")
    a_to_b = dict(filtered)
    core_b = set(a_to_b.values())
    for a, b in filtered:
        aa, bb = mol_A.GetAtomWithIdx(a), mol_B.GetAtomWithIdx(b)
        if aa.GetAtomicNum() != bb.GetAtomicNum():
            raise ValueError(f"element-changing core atom {a}->{b} is unsupported")
        ca, cb = int(aa.GetChiralTag()), int(bb.GetChiralTag())
        if ca and cb:
            # RDKit's CW/CCW tag is relative to the atom's *stored neighbor order*.  Comparing the
            # raw tags across two molecules therefore rejects valid mappings whenever the same
            # tetrahedron was parsed with a different atom order.  Transform A's neighbor order
            # through the mapping and account for the permutation parity before comparing tags.
            a_neighbors = [a_to_b[n.GetIdx()] for n in aa.GetNeighbors()
                           if n.GetIdx() in a_to_b]
            b_neighbors = [n.GetIdx() for n in bb.GetNeighbors()
                           if n.GetIdx() in core_b]
            full_tetrahedron = (len(a_neighbors) == len(list(aa.GetNeighbors())) and
                                len(b_neighbors) == len(list(bb.GetNeighbors())) and
                                len(a_neighbors) >= 3 and
                                set(a_neighbors) == set(b_neighbors))
            if full_tetrahedron:
                position = {atom: i for i, atom in enumerate(b_neighbors)}
                permutation = [position[atom] for atom in a_neighbors]
                odd = sum(permutation[i] > permutation[j]
                          for i in range(len(permutation))
                          for j in range(i + 1, len(permutation))) % 2
                same_stereo = (ca != cb) == bool(odd)
                if not same_stereo:
                    raise ValueError(f"stereochemistry-changing core atom {a}->{b} is unsupported")
            elif ca != cb:
                # A partially mapped stereocentre has no well-defined mapped-neighbor parity.  Be
                # conservative rather than silently accepting an apparent inversion.
                raise ValueError(f"stereochemistry-changing core atom {a}->{b} is unsupported")
    return filtered


def _chemical_edit_score(mol_A, mol_B, core_A, core_B):
    """Return a conservative LoMap-inspired penalty for local chemical edits."""
    from collections import Counter
    from rdkit.Chem import Lipinski

    ua = [a for a in mol_A.GetAtoms() if a.GetIdx() not in core_A]
    ub = [a for a in mol_B.GetAtoms() if a.GetIdx() not in core_B]
    heavy_a = [a for a in ua if a.GetAtomicNum() > 1]
    heavy_b = [a for a in ub if a.GetAtomicNum() > 1]
    ca = Counter(a.GetAtomicNum() for a in heavy_a)
    cb = Counter(a.GetAtomicNum() for a in heavy_b)
    element_edit = sum((ca - cb).values()) + sum((cb - ca).values())
    unmatched_heavy = len(heavy_a) + len(heavy_b)
    ring_edit = sum(a.IsInRing() for a in heavy_a) + sum(a.IsInRing() for a in heavy_b)
    charge_change = abs(sum(a.GetFormalCharge() for a in mol_A.GetAtoms()) -
                        sum(a.GetFormalCharge() for a in mol_B.GetAtoms()))
    hbond_change = (abs(int(Lipinski.NumHDonors(mol_A)) - int(Lipinski.NumHDonors(mol_B))) +
                    abs(int(Lipinski.NumHAcceptors(mol_A)) - int(Lipinski.NumHAcceptors(mol_B))))
    exponent = (0.10 * unmatched_heavy + 0.30 * element_edit + 0.35 * ring_edit +
                0.90 * charge_change + 0.25 * hbond_change)
    details = {
        "unmatched_heavy_atoms": int(unmatched_heavy),
        "element_edits": int(element_edit),
        "ring_edits": int(ring_edit),
        "formal_charge_change": int(charge_change),
        "hbond_feature_changes": int(hbond_change),
    }
    return float(np.exp(-exponent)), details


def _build_mapping(mol_A, mol_B, pairs, smarts, rmsd):
    pairs = _validate_pairs(pairs, mol_A, mol_B)
    cA = {a for a, _ in pairs}; cB = {b for _, b in pairs}
    chemical_score, details = _chemical_edit_score(mol_A, mol_B, cA, cB)
    return LigandMapping(
        core_A=[a for a, _ in pairs], core_B=[b for _, b in pairs],
        unique_A=[a.GetIdx() for a in mol_A.GetAtoms() if a.GetIdx() not in cA],
        unique_B=[a.GetIdx() for a in mol_B.GetAtoms() if a.GetIdx() not in cB],
        smarts=smarts, rmsd=rmsd, chemical_score=chemical_score,
        score_details=details)


# ----------------------------------------------------------- score + network --
def mapping_score(m: LigandMapping) -> float:
    """Chemistry-aware edge desirability in [0,1]."""
    tot = m.n_core + len(m.unique_A) + len(m.unique_B)
    size_score = m.n_core / tot if tot else 0.0
    return float(size_score * m.chemical_score)


def reverse_mapping(mapping: LigandMapping) -> LigandMapping:
    """Return the exact inverse correspondence without rerunning an atom mapper."""
    return LigandMapping(
        core_A=list(mapping.core_B), core_B=list(mapping.core_A),
        unique_A=list(mapping.unique_B), unique_B=list(mapping.unique_A),
        smarts=mapping.smarts, rmsd=mapping.rmsd,
        chemical_score=mapping.chemical_score,
        score_details=dict(mapping.score_details))


def map_ligands_canonical(mol_A, mol_B, **kwargs):
    """Direction-invariant MCS mapping selected once in canonical molecule order."""
    from rdkit import Chem
    key_a = (Chem.MolToSmiles(Chem.RemoveHs(mol_A), canonical=True, isomericSmiles=True),
             mol_A.GetNumAtoms())
    key_b = (Chem.MolToSmiles(Chem.RemoveHs(mol_B), canonical=True, isomericSmiles=True),
             mol_B.GetNumAtoms())
    if key_a <= key_b:
        return map_ligands(mol_A, mol_B, **kwargs)
    return reverse_mapping(map_ligands(mol_B, mol_A, **kwargs))


def map_ligands_auto(mol_A, mol_B, **kw):
    """Return the better of the MCS+3D and the pure-3D mapping (by `mapping_score`)."""
    best = map_ligands(mol_A, mol_B, **{k: v for k, v in kw.items() if k != "max_distance"})
    if _has_3d(mol_A, mol_B):
        try:
            cand = map_ligands_3d(mol_A, mol_B,
                                  max_distance=kw.get("max_distance", 0.95))
            if mapping_score(cand) > mapping_score(best):
                best = cand
        except Exception:
            pass
    return best


def tanimoto(mol_A, mol_B, radius=2, nbits=2048):
    """Morgan-fingerprint Tanimoto similarity, the fingerprint factor of the pair score in
    `plan_network`."""
    from rdkit.Chem import rdMolDescriptors
    from rdkit import DataStructs
    fa = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_A, radius, nbits)
    fb = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol_B, radius, nbits)
    return float(DataStructs.TanimotoSimilarity(fa, fb))


def plan_network(mols, min_similarity=0.4, redundancy=1, strict_similarity=False):
    """Plan a maximum-similarity spanning tree plus redundant high-similarity edges.

    The tree remains connected even when its weakest required edge is below
    ``min_similarity``; set ``strict_similarity=True`` to reject such a ligand set.
    Redundant edges always obey the threshold.
    """
    n = len(mols)
    sim = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            fingerprint = tanimoto(mols[i], mols[j])
            try:
                chemistry = mapping_score(map_ligands_canonical(
                    mols[i], mols[j], use_3d=False))
            except ValueError:
                chemistry = 0.0
            sim[i, j] = sim[j, i] = fingerprint * chemistry
    in_tree, edges = {0}, []
    while len(in_tree) < n:
        best = max(((sim[i, j], i, j) for i in in_tree for j in range(n)
                    if j not in in_tree and (not strict_similarity or sim[i, j] >= min_similarity)),
                   default=None)
        if best is None:
            raise ValueError(f"ligand network is disconnected at min_similarity={min_similarity}; "
                             "add an intermediate ligand or disable strict_similarity")
        edges.append((best[1], best[2])); in_tree.add(best[2])
    have = {frozenset(e) for e in edges}
    extra = sorted(((sim[i, j], i, j) for i in range(n) for j in range(i + 1, n)
                    if frozenset((i, j)) not in have and sim[i, j] >= min_similarity), reverse=True)
    for _, i, j in extra[:redundancy * n]:
        edges.append((i, j))
    return edges


def mol_from_smiles(smiles: str, add_hs: bool = False):
    """RDKit mol from SMILES (optionally with explicit H)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        raise ValueError(f"could not parse SMILES {smiles!r}")
    return Chem.AddHs(m) if add_hs else m
