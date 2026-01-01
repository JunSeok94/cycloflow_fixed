"""Inference (Section 3.4; Appendix C.5): Euler integration of the velocity field from the priors with six
renoising restarts, the rigid torsions set from q_k, the ring closure, and the NeRF rebuild."""
import numpy as np
import torch

from cycloflow.closure import gn_solve_mixed, nerf_build, seed_triangle
from cycloflow.constants import (EULER_STEPS, MU_ALPHA, MU_ELL, RENOISE_TIMES, SIGMA_ALPHA,
                                 SIGMA_ELL)
from cycloflow.flow_model import graph_data, make_batch, wrap


def sample_geometry(net, m, S, closure="gn", workers=16):
    """S conformers of molecule m, [S, N, 3] float64 numpy, from the graph fields of m alone.

    closure: "gn" closes the ring with the Gauss-Newton solve of Appendix C.5 (CycloFlow); the inference
    ablations of Table 1 are "none" (no closure solve: the flow's own coordinates, the ring left open at the
    closing bond) and "slsqp" (RINGER's SLSQP closure over the ring atom positions, on `workers` CPU
    processes)."""
    dev = "cuda"; K = EULER_STEPS
    N = m["N"]; n = m["n_ring"]
    batch = make_batch(m, S, dev)
    ge = net.graph_embedding(graph_data(m).to(dev)).repeat(S, 1)      # GE(G), once per molecule
    rigid = batch.is_rot < 0.5                                          # r_k = 0 (never a seam torsion)
    theta = torch.empty(S * N, device=dev).uniform_(-np.pi, np.pi)   # the priors of Eq. (5)
    ang = MU_ALPHA + SIGMA_ALPHA * torch.randn(S * N, device=dev)
    length = MU_ELL + SIGMA_ELL * torch.randn(S * N, device=dev)
    dt = 1.0 / K
    for k in range(K):
        tk = k * dt; t = torch.full((S,), tk, device=dev)
        if any(abs(tk - r) < dt / 2 for r in RENOISE_TIMES):
            # Eq. (12): replace the state by the training interpolant at t between the endpoint estimate
            # x1 = x_t + (1 - t) v and a fresh prior draw, for all three coordinates.
            o_r = net(batch, theta, ang, t, length, ge)
            om_r = 1.0 - tk
            x1r = wrap(theta + om_r * o_r[0])
            th0r = torch.empty_like(theta).uniform_(-np.pi, np.pi)
            theta = wrap(x1r + om_r * wrap(th0r - x1r))
            a1r = ang + om_r * o_r[1]; l1r = length + om_r * o_r[2]
            ang = a1r + om_r * (MU_ALPHA + SIGMA_ALPHA * torch.randn_like(ang) - a1r)
            length = l1r + om_r * (MU_ELL + SIGMA_ELL * torch.randn_like(length) - l1r)
        out = net(batch, theta, ang, t, length, ge)
        theta = wrap(theta + dt * out[0])                                # Eq. (11), torsions wrapped
        ang = ang + dt * out[1]
        length = length + dt * out[2]
        rig = out[3]
    # The rigid torsions were integrated with the rest; once the last step is taken they are
    # overwritten by the q head of the last evaluation (Appendix C.5).
    theta = torch.where(rigid, torch.atan2(rig[:, 0], rig[:, 1]), theta)
    theta_SN = theta.view(S, N); gen_ang = ang.view(S, N).double(); gen_L = length.view(S, N).double()
    # Seed triangle (atoms 0-2) in a canonical frame from the generated seam coordinates, so the triangle
    # the walk starts from and the copy it reaches the long way round are congruent (Appendix F) and no
    # coordinate of a reference conformer enters.
    seed = seed_triangle(gen_L[:, 1], gen_L[:, 2], gen_ang[:, 2])
    DIH = theta_SN.double()
    if closure == "gn":
        # The ring walk: positions 0..n-1 are the ring atoms, n..n+2 the copies of atoms 0-2 placed by the
        # three seam coordinates (nodes 0-2).
        M = n + 3
        Lr = torch.zeros(S, M, dtype=torch.float64, device=dev); Ar = torch.zeros_like(Lr); Dr = torch.zeros_like(Lr)
        Lr[:, :n] = gen_L[:, :n]; Ar[:, :n] = gen_ang[:, :n]; Dr[:, :n] = DIH[:, :n]
        Lr[:, n:] = gen_L[:, 0:3]; Ar[:, n:] = gen_ang[:, 0:3]; Dr[:, n:] = DIH[:, 0:3]
        # Closure coordinates as chain positions: a ring node k >= 3 is position k, a seam node k < 3 is
        # position n + k (the angles at the closing bond sit on nodes 1 and 0, positions n+1 and n).
        tors = [int(c) for c in m["closure"]]
        angs = [int(c) if c >= 3 else int(c) + n for c in m["closure_ang"]]
        x0 = torch.cat([Dr[:, tors], Ar[:, angs]], dim=1) if angs else Dr[:, tors].clone()
        x = gn_solve_mixed(seed, Lr, Ar, Dr, tors, angs, x0, n)
        DIH[:, tors] = x[:, :len(tors)]
        if angs: gen_ang[:, [k % n for k in angs]] = x[:, len(tors):]
    elif closure == "slsqp":
        from cycloflow.slsqp_closure import ringer_closure
        gen_L, gen_ang, DIH, seed = ringer_closure(gen_L, gen_ang, DIH, n, workers)
    elif closure != "none":
        raise ValueError(f"closure must be gn, none or slsqp, not {closure!r}")
    anc = torch.tensor(m["anc"].astype(np.int64), device=dev).unsqueeze(0).expand(S, -1, -1)
    P = nerf_build(anc, gen_L, gen_ang, DIH, seed)
    return P.cpu().numpy()
