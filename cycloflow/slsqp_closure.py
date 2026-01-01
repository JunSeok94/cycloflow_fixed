"""Table 1 "SLSQP closure": RINGER's ring closure in place of the Gauss-Newton solve (Section 4.2,
Appendix U). RINGER's own to_cartesian optimisation, run through RINGER's own code: SLSQP over the ring
atom positions with every ring bond length as an equality constraint and the squared deviation of every
ring bond angle and torsion angle from the generated values as the objective, started from RINGER's
best-distances build in RINGER's canonical frame. The closed ring is read back as internal coordinates so
the side chains hang off it as usual.

Needs RINGER (https://github.com/Genentech/ringer) importable; only this ablation uses it.

Index conventions are RINGER's: bond i = (i, i+1), angle i centred at atom i, dihedral i = (i-1, i, i+1,
i+2). The per-atom arrays here hold the same quantities one or two places later -- node i+1 holds bond i
and angle i, node i+2 holds dihedral i."""
import multiprocessing as mp

import numpy as np
import torch

from cycloflow.closure import chain_anc, nerf_build, seed_triangle

try:
    from scipy.optimize import NonlinearConstraint, minimize
    from ringer.utils.internal_coords import (RingInternalCoordinates, angle_and_dihedral_loss,
                                              apply_affine_transform, compute_canonical_transform)
except ImportError as e:                                       # pragma: no cover
    raise SystemExit(f"--closure slsqp needs RINGER importable ({e}); see the README") from e

_IC = {}


def _ic(n):
    if n not in _IC:
        _IC[n] = RingInternalCoordinates(list(range(n)))
    return _IC[n]


def _builds(rb, ra, rd, n):
    """RINGER's sequential ring build started at every ring atom s, for every conformer, relabelled back
    to the ring order: [n starts, S, n, 3]. rb, ra, rd [S, n] in RINGER's convention."""
    S = rb.shape[0]
    anc = chain_anc(S, n, rb.device)
    out = []
    for s in range(n):
        b, a, d = (torch.roll(x, s, 1) for x in (rb, ra, rd))
        L = torch.zeros_like(b); A = torch.zeros_like(a); D = torch.zeros_like(d)
        L[:, 3:] = b[:, 2:n - 1]; A[:, 3:] = a[:, 2:n - 1]; D[:, 3:] = d[:, 1:n - 2]
        Q = nerf_build(anc, L, A, D, seed_triangle(b[:, 0], b[:, 1], a[:, 1]))
        P = torch.empty_like(Q)
        P[:, [(j - s) % n for j in range(n)]] = Q
        out.append(P)
    return torch.stack(out)


def _refine(a):
    """RINGER's to_cartesian optimisation block on one conformer. A ring SLSQP leaves non-finite falls
    back to the sequential build from atom 0."""
    rb, ra, rd, n, x0, fallback = a
    try:
        ic = _ic(n)
        x0 = apply_affine_transform(x0, compute_canonical_transform(x0)).ravel()
        obj = lambda x: angle_and_dihedral_loss(x, internal_coords=ic, angle_vals_target=ra,
                                                dihedral_vals_target=rd, grad=True)
        con = NonlinearConstraint(ic.compute_distances, lb=rb, ub=rb, jac=ic.compute_distance_jacobian)
        Q = minimize(obj, x0, constraints=[con], jac=True, options=dict(maxiter=100)).x.reshape(n, 3)
        if np.isfinite(Q).all():
            return Q
    except Exception:
        pass
    return fallback if np.isfinite(fallback).all() else np.zeros((n, 3))


def ringer_closure(L, ANG, DIH, n, workers):
    """L, ANG, DIH [S, N] generated internal coordinates -> the same with the ring nodes replaced by those of
    the RINGER-closed ring, and the seed triangle [S, 3, 3] it starts from."""
    rb, ra, rd = torch.roll(L[:, :n], -1, 1), torch.roll(ANG[:, :n], -1, 1), torch.roll(DIH[:, :n], -2, 1)
    P = _builds(rb, ra, rd, n)                                  # opt_init="best_dists": keep the build
    sse = ((torch.linalg.norm(torch.roll(P, -1, 2) - P, dim=-1) - rb[None]) ** 2).sum(-1)   # whose bonds match
    best = P[sse.argmin(0), torch.arange(P.shape[1], device=P.device)]
    rb, ra, rd, best, start0 = (x.cpu().numpy() for x in (rb, ra, rd, best, P[0]))
    args = [(rb[b], ra[b], rd[b], n, best[b], start0[b]) for b in range(len(rb))]
    with mp.get_context("fork").Pool(workers) as pool:
        Q = np.stack(pool.map(_refine, args, chunksize=max(1, len(args) // (4 * workers))))
    ic = _ic(n)
    Lg, Ag, Dg = (t.double().cpu().numpy() for t in (L, ANG, DIH))
    for b in range(len(Q)):
        x = Q[b].ravel()
        Lg[b, :n] = np.roll(ic.compute_distances(x), 1)
        Ag[b, :n] = np.roll(ic.compute_angles(x), 1)
        Dg[b, :n] = np.roll(ic.compute_dihedrals(x), 2)
    t = lambda a: torch.as_tensor(a, dtype=L.dtype, device=L.device)
    return t(Lg), t(Ag), t(Dg), t(Q[:, 0:3])
