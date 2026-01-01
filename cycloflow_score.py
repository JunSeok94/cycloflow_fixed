#!/usr/bin/env python
"""COV, MAT, clash and W1 for cyclic-peptide conformer ensembles. Standalone.

This is the scoring half of the CycloFlow evaluation, lifted out of the research tree so it runs
against nothing but numpy, scipy and rdkit. No torch, no model, no project imports. The numbers it
prints are the numbers in the paper.

  python cycloflow_score.py --test data/test.pkl --gen 'out/run_s*_relax.pkl'
  python cycloflow_score.py ... --w1            # adds the transport metric (slower)

Each --gen glob is one arm. A file is one seed. Means are over molecules, then over seeds, and the
uncertainty is the sample standard deviation (ddof=1) across seeds, which is the paper's convention.

THE TEST FILE MUST MATCH THE ENSEMBLE. data/test.pkl is the parameterisation this code generates
against; an ensemble produced against a different ring-walk order mismatches atoms without tripping
any structural check, because the first n_ring atoms still form a closed ring in both orders.
"""
import argparse
import glob as _glob
import multiprocessing as mp
import pickle
import sys

import numpy as np

RING_THR, ALL_THR = 0.10, 0.75      # coverage thresholds, angstrom
CLASH_CUT = 2.0                     # heavy-atom contact, angstrom
MAX_AUTOMORPHISMS = 64              # cap on enumerated relabellings (never reached on CREMP: max 32)


# ---------------------------------------------------------------- reference geometry
# The test file stores each reference conformer as internal coordinates on a per-atom kinematic
# tree, not as Cartesians, so scoring starts by rebuilding them. anc[k] names the three atoms atom
# k is placed against, nearest parent first.

def nerf(A, B, C, length, angle, dih):
    """Place an atom at the given internal coordinates relative to three placed atoms."""
    b2 = C - B
    b2n = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    b1 = B - A
    n = np.cross(b1, b2)
    n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    m = np.cross(n, b2n)
    x = -length * np.cos(angle)
    y = length * np.sin(angle) * np.cos(dih)
    z = length * np.sin(angle) * np.sin(dih)
    return C + b2n * x[..., None] + m * y[..., None] + n * z[..., None]


def reference_coords(mol):
    """[C, N, 3] float64 reference conformers for one molecule, rebuilt from its internal coordinates."""
    L = np.asarray(mol["L"], dtype=np.float64)
    ANG = np.asarray(mol["ANG"], dtype=np.float64)
    DIH = np.asarray(mol["DIH"], dtype=np.float64)
    anc = np.asarray(mol["anc"])
    C, N = L.shape
    P = np.zeros((C, N, 3), dtype=np.float64)
    P[:, 0:3] = np.asarray(mol["seed"], dtype=np.float64)
    for k in range(3, N):
        a, b, c = int(anc[k, 2]), int(anc[k, 1]), int(anc[k, 0])
        P[:, k] = nerf(P[:, a], P[:, b], P[:, c], L[:, k], ANG[:, k], DIH[:, k])
    return P


# ---------------------------------------------------------------- symmetry-corrected RMSD
# Two structures differing only by a swap of the two leucine methyls, or by a phenyl ring flip, are
# the same conformer and must not be charged for it. The literature standard is RDKit GetBestRMS,
# which minimises over the molecular automorphisms; it is far too slow for 1,000 molecules x 80
# generated x 40 reference, so the automorphisms are enumerated once per molecule and every
# (pair, labelling) RMSD is then one batched Kabsch. About 3 relabellings per molecule on average.

_PERM = {}


def _build_mol(mol):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    rw = Chem.RWMol()
    for z in mol["atomic"]:
        rw.AddAtom(Chem.Atom(int(z)))
    ef, e, seen = mol["edge_feat"], mol["edges"], set()
    for idx in range(e.shape[1]):
        i, j = int(e[0, idx]), int(e[1, idx])
        key = (min(i, j), max(i, j))
        if key in seen:
            continue
        seen.add(key)
        f = ef[idx]
        bt = (Chem.BondType.AROMATIC if f[2] > 0.5 else
              Chem.BondType.DOUBLE if f[1] > 0.5 else Chem.BondType.SINGLE)
        rw.AddBond(i, j, bt)
    m = rw.GetMol()
    # Kekulisation is the one step this graph cannot pass. The dataset marks aromatic bonds and
    # carries no hydrogens, so RDKit cannot assign a Kekule structure to a phenyl, imidazole or
    # indole side chain. Skipping it keeps the bonds aromatic, which is all a substructure search
    # needs. Do not "fix" this: sanitising with kekulisation silently drops the automorphisms of
    # those rings, the phenyl ring flip among them, on 74 of the 1,000 test molecules.
    Chem.SanitizeMol(m, sanitizeOps=Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE, catchErrors=True)
    return m


def automorphisms(mol):
    """[P, N] atom relabellings that leave the molecular graph invariant, identity included."""
    key = mol.get("name", id(mol))
    if key in _PERM:
        return _PERM[key]
    N = int(mol["N"])
    try:
        rdmol = _build_mol(mol)
        p = np.array(rdmol.GetSubstructMatches(
            rdmol, uniquify=False, useChirality=False, maxMatches=MAX_AUTOMORPHISMS))
        if p.size == 0 or p.shape[1] != N:
            p = np.arange(N)[None]
    except Exception:
        p = np.arange(N)[None]
    _PERM[key] = p
    return p


def rmsd_pairs(gen, ref):
    """[nG,N,3] x [nR,N,3] -> [nR,nG] Kabsch RMSD for every pair, in one batched SVD."""
    A = np.asarray(gen, float)
    B = np.asarray(ref, float)
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    N = A.shape[1]
    H = np.einsum("gni,rnj->rgij", A, B)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("...ij,...jk->...ik", U, Vt)))
    lam = S[..., 0] + S[..., 1] + d * S[..., 2]
    e = (A ** 2).sum((1, 2))[None, :] + (B ** 2).sum((1, 2))[:, None]
    return np.sqrt(np.maximum(e - 2 * lam, 0.0) / N)


def sym_rmsd_matrix(gen, ref, mol, sub=None):
    """[nR,nG] symmetry-corrected RMSD. `sub` scores only the leading `sub` atoms (the ring); a
    relabelling that moves an atom out of that subset does not apply to it and is skipped there."""
    gen = np.asarray(gen, float)
    ref = np.asarray(ref, float)
    best = None
    for p in automorphisms(mol):
        if sub is not None:
            ps = p[:sub]
            if ps.max() >= sub:
                continue
            G = gen[:, ps]
        else:
            G = gen[:, p]
        M = rmsd_pairs(G, ref)
        best = M if best is None else np.minimum(best, M)
    return best if best is not None else rmsd_pairs(gen, ref)


# ---------------------------------------------------------------- clash
def nonbonded_mask(mol):
    """[N,N] True for heavy-atom pairs at least 3 bonds apart (excludes self, 1-2, 1-3)."""
    N = int(mol["N"])
    A = np.zeros((N, N), bool)
    e = mol["edges"]
    A[e[0], e[1]] = True
    A[e[1], e[0]] = True
    A2 = (A @ A) > 0
    return ~(np.eye(N, dtype=bool) | A | A2)


# ---------------------------------------------------------------- transport
# COV and MAT are nearest-neighbour statistics, so they ignore the reference's Boltzmann weights and
# barely charge a generator that piles its samples onto one conformer. W1 puts the reference's own
# populations on the reference conformers, uniform mass on the generated ones, and asks for the
# cheapest transport under symmetry-corrected RMSD as the ground cost. Both failures then cost.

_AEQ = {}


def _aeq(nr, ng):
    from scipy.sparse import coo_matrix, vstack
    if (nr, ng) not in _AEQ:
        cols = np.arange(nr * ng)
        A_r = coo_matrix((np.ones(nr * ng), (np.repeat(np.arange(nr), ng), cols)), shape=(nr, nr * ng))
        A_c = coo_matrix((np.ones(nr * ng), (np.tile(np.arange(ng), nr), cols)), shape=(ng, nr * ng))
        _AEQ[(nr, ng)] = vstack([A_r, A_c]).tocsr()
    return _AEQ[(nr, ng)]


def w1(C, a, b):
    """Exact W1 between weights a (rows) and b (cols) under cost C. Both marginals are equalities,
    so a and b must each sum to 1."""
    from scipy.optimize import linprog
    nr, ng = C.shape
    res = linprog(C.ravel(), A_eq=_aeq(nr, ng), b_eq=np.concatenate([a, b]),
                  bounds=(0, None), method="highs")
    return float(res.fun) if res.success else np.nan


# ---------------------------------------------------------------- per-molecule scoring
MOLS = {}
WANT_W1 = False


def _init(mols, want_w1):
    global MOLS, WANT_W1
    MOLS, WANT_W1 = mols, want_w1


def score_one(rec):
    mol = MOLS.get(str(rec["name"]))
    if mol is None:
        return None
    n = int(mol["n_ring"])
    ref_all = reference_coords(mol)
    ref_ring = ref_all[:, :n]
    gen = np.asarray(rec["coords"], dtype=np.float32)
    out = {"name": str(mol["name"]), "k": n // 3}

    for pre, ref, thr, sub in (("r", ref_ring, RING_THR, n), ("a", ref_all, ALL_THR, None)):
        R = sym_rmsd_matrix(gen, ref, mol, sub)
        recall, precision = R.min(1), R.min(0)          # per reference, per generated
        out[pre + "CR"] = float((recall < thr).mean())
        out[pre + "MR"] = float(recall.mean())
        out[pre + "CP"] = float((precision < thr).mean())
        out[pre + "MP"] = float(precision.mean())
        if WANT_W1:
            bw = np.asarray(mol["boltzmann"], dtype=np.float64)[:len(ref)]
            if bw.sum() > 0:
                a = bw / bw.sum()
                b = np.full(len(gen), 1.0 / len(gen))
                out[pre + "W1"] = w1(R, a, b)

    mask = nonbonded_mask(mol)
    iu = np.array(np.where(np.triu(mask, 1)))
    out["cl"] = float(np.mean([
        (np.linalg.norm(g[iu[0]] - g[iu[1]], axis=1) < CLASH_CUT).any() for g in gen
    ])) if iu.size else 0.0
    return out


# ---------------------------------------------------------------- aggregation
def f1(a, b):
    return 2 * a * b / (a + b) if (a + b) > 0 else 0.0


def summarise(seeds, want_w1):
    """seeds: list (one per file) of lists of per-molecule dicts. Prints the paper's table."""
    cols = ["ringF1", "allF1", "ringMAT", "allMAT", "clash %"]
    if want_w1:
        cols += ["ringW1", "allW1"]
    head = f"{'size':8}{'n':>6}" + "".join(f"{c:>13}" for c in cols)
    print("\n" + head)
    for k in (4, 5, 6, 0):
        rows = [[r for r in s if k == 0 or r["k"] == k] for s in seeds]
        if not rows or not rows[0]:
            continue
        v = {c: [] for c in cols}
        for res in rows:
            g = lambda key: float(np.mean([r[key] for r in res]))
            v["ringF1"].append(100 * f1(g("rCR"), g("rCP")))
            v["allF1"].append(100 * f1(g("aCR"), g("aCP")))
            v["ringMAT"].append(0.5 * (g("rMR") + g("rMP")))
            v["allMAT"].append(0.5 * (g("aMR") + g("aMP")))
            v["clash %"].append(100 * g("cl"))
            if want_w1:
                # W1 is reported as the MEDIAN over molecules, unlike COV and MAT which are means.
                v["ringW1"].append(float(np.nanmedian([r["rW1"] for r in res if "rW1" in r])))
                v["allW1"].append(float(np.nanmedian([r["aW1"] for r in res if "aW1" in r])))
        prec = {"ringF1": 1, "allF1": 1, "clash %": 2}
        cell = lambda c: (f"{np.mean(v[c]):.{prec.get(c, 3)}f}+-"
                          f"{np.std(v[c], ddof=1) if len(v[c]) > 1 else 0:.{prec.get(c, 3)}f}")
        print(f"{(str(k) + '-mer') if k else 'all':8}{len(rows[0]):>6}"
              + "".join(f"{cell(c):>13}" for c in cols))


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", required=True, help="the test pkl the ensembles were generated against")
    ap.add_argument("--gen", required=True, help="glob for the ensembles, one file per seed")
    ap.add_argument("--w1", action="store_true", help="also compute the transport metric (slower)")
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args()

    try:
        import rdkit
        if rdkit.__version__ != "2023.09.6":
            print(f"WARNING: rdkit {rdkit.__version__}, not the pinned 2023.09.6. The reported "
                  f"numbers came from 2023.09.6; the automorphism enumeration is what a version "
                  f"change could move, and with it every COV and MAT number. Measured on these "
                  f"1,000 molecules it does not move between 2023.03.2 and 2026.09.1, so this is a "
                  f"pin for provenance, not a known difference -- checked on CREMP only.",
                  file=sys.stderr)
    except ImportError:
        print("WARNING: no rdkit. Falling back to fixed atom order, which inflates every RMSD.",
              file=sys.stderr)

    mols = {str(m["name"]): m for m in pickle.load(open(a.test, "rb"))}
    files = sorted(_glob.glob(a.gen))
    if not files:
        sys.exit(f"no files match {a.gen!r}")

    seeds = []
    for f in files:
        d = pickle.load(open(f, "rb"))
        recs = d["records"] if isinstance(d, dict) else d
        with mp.get_context("fork").Pool(a.procs, initializer=_init, initargs=(mols, a.w1)) as pool:
            seeds.append([r for r in pool.map(score_one, recs, chunksize=4) if r])
        print(f"scored {f.split('/')[-1]}: {len(seeds[-1])} molecules", flush=True)

    matched = {r["name"] for s in seeds for r in s}
    if len(matched) < len(mols):
        print(f"\nNOTE: {len(mols) - len(matched)} of {len(mols)} test molecules were not scored. "
              f"If this is not a deliberate subset, --test does not match --gen.", file=sys.stderr)
    summarise(seeds, a.w1)


if __name__ == "__main__":
    main()
