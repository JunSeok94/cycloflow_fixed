"""Steric refinement, Eq. (14) of Appendix C.5. Post-processing with no learned part.

  E(x) = w_rep mean_{E>=3} relu(c - d_ij)^2 + sum_{S in {E1, E2}} mean_S w_ij (d_ij - d^_ij)^2
         + w_res mean_k |x_k - x~_k|^2

E1, E2 and E>=3 are the heavy-atom pairs at graph distance 1, 2 and >= 3. Every target d^_ij is read off
the reconstructed conformer x~, except the closing bond (ring atoms n-1 and 0), which is held at the
training-split mean with its own weight; its two E2 partners keep generated targets."""
import numpy as np
import torch

from cycloflow.constants import (CLASH_CUTOFF, CLOSING_BOND, REFINE_LR, REFINE_STEPS, W_CLOSING, W_E1,
                                 W_E2, W_REP, W_RES)


def pair_lists(m):
    N = m["N"]; e = m["edges"]
    A = np.zeros((N, N), bool); A[e[0], e[1]] = A[e[1], e[0]] = True
    A2 = (A @ A) > 0
    p12 = np.array(np.where(np.triu(A, 1)))                                  # E1
    p13 = np.array(np.where(np.triu(A2 & ~A & ~np.eye(N, dtype=bool), 1)))   # E2
    pnb = np.array(np.where(np.triu(~(np.eye(N, dtype=bool) | A | A2), 1)))  # E>=3
    return p12, p13, pnb


def relax(x0, m):
    """x0 [S, N, 3] reconstructed conformers of molecule m -> refined [S, N, 3]."""
    p12, p13, pnb = pair_lists(m)
    n = int(m["n_ring"])
    closing = np.flatnonzero((p12[0] == 0) & (p12[1] == n - 1))
    x = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=REFINE_LR)
    def dist(p):
        i, j = p
        return ((x[:, i] - x[:, j]) ** 2).sum(-1).clamp_min(1e-8).sqrt()   # [S,P]
    with torch.no_grad():
        d0_12 = ((x0[:, p12[0]] - x0[:, p12[1]]) ** 2).sum(-1).clamp_min(1e-8).sqrt()
        d0_13 = ((x0[:, p13[0]] - x0[:, p13[1]]) ** 2).sum(-1).clamp_min(1e-8).sqrt()
        w12 = torch.full_like(d0_12, W_E1)
        w13 = torch.full_like(d0_13, W_E2)
        d0_12[:, closing] = CLOSING_BOND
        w12[:, closing] = W_CLOSING
    for _ in range(REFINE_STEPS):
        opt.zero_grad()
        E = (w12 * (dist(p12) - d0_12) ** 2).mean()
        E = E + (w13 * (dist(p13) - d0_13) ** 2).mean()
        E = E + W_REP * (torch.relu(CLASH_CUTOFF - dist(pnb)) ** 2).mean()
        E = E + W_RES * ((x - x0) ** 2).sum(-1).mean()
        E.backward(); opt.step()
    return x.detach()
