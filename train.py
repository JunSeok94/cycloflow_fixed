#!/usr/bin/env python
"""Two-stage training (Section 3.3; Appendix C.4).

  python train.py --stage 1 --seed 10 --out logs/stage1_s10
  python train.py --stage 2 --seed 10 --out logs/stage2_s10 --init logs/stage1_s10/best.pt

Stage 1 trains from scratch on L1 of Eq. (6) at a learning rate of 2e-4. Stage 2 warm-starts from a
stage-1 checkpoint and adds L_dist of Eq. (7) at 2e-5, with a fresh optimizer. Both run at a constant
learning rate and stop early on validation loss (patience 30 and 10), writing the best epoch to
<out>/best.pt. The effective batch is --bs x --accum, 2,048 in every reported run."""
import argparse
import itertools
import os
import random
import sys
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from cycloflow.closure import nerf_build
from cycloflow.constants import (D_MODEL, DIST_CUTOFF, EFFECTIVE_BATCH, LEARNING_RATE, MU_ALPHA, MU_ELL,
                                 N_BLOCKS, PATIENCE, SIGMA_ALPHA, SIGMA_ELL)
from cycloflow.dataset import FADS, pad_by_ptr
from cycloflow.flow_model import FAFlowNet, abs_interpolate, interpolate, wrap

# TF32 matmuls (10-bit mantissa, FP32 accumulate), as in every released run.
torch.set_float32_matmul_precision("high")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def _ckpt(net, args, opt, ep, best, since):
    """The weights, the arguments, and the optimiser / RNG state of the epoch written."""
    return {"model": net.state_dict(), "args": args,
            "opt": opt.state_dict(), "epoch": int(ep),
            "best": float(best), "since": int(since),
            "torch_rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(), "py_rng": random.getstate()}


def dist_loss(batch, th1, ang1, len1):
    """L_dist of Eq. (7) for one batch: the heavy atoms rebuilt by NeRF from the endpoint estimate x1,
    against the reference conformer, over the pairs closer than DIST_CUTOFF in the reference. The rigid
    torsions and atoms 0-2 of the rebuild are the reference conformer's."""
    ptr = batch.ptr
    Ns = (ptr[1:] - ptr[:-1]); maxN = int(Ns.max())
    DIHp = torch.where(batch.is_rot > 0.5, th1, batch.theta)
    anc = pad_by_ptr(batch.anc, ptr, maxN, 0).long()
    seed = pad_by_ptr(batch.seedpos, ptr, maxN, 0.0)[:, :3].float()
    validN = (torch.arange(maxN, device=anc.device)[None] < Ns[:, None])
    def rec(L, A, D):
        P = nerf_build(anc, pad_by_ptr(L, ptr, maxN, 1.0).float(), pad_by_ptr(A, ptr, maxN, 2.0).float(),
                       pad_by_ptr(D, ptr, maxN, 0.0).float(), seed)
        return torch.nan_to_num(P * validN[..., None], nan=0.0)
    P_pred = rec(len1, ang1, DIHp)
    with torch.no_grad():
        P_ref = rec(batch.len_abs, batch.ang_abs, batch.theta)
        Dr = torch.cdist(P_ref.float(), P_ref.float())
        v = validN.float()
        pm = v[:, :, None] * v[:, None, :] * (Dr < DIST_CUTOFF).float()
        pm = pm * (1.0 - torch.eye(maxN, device=pm.device)[None])
    Dp = torch.cdist(P_pred.float(), P_pred.float())
    err = (torch.abs(Dp - Dr) * pm).sum((1, 2)) / pm.sum((1, 2)).clamp_min(1)
    return err.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    ap.add_argument("--seed", type=int, required=True, help="the reported runs use 10, 20, 30")
    ap.add_argument("--out", required=True, help="run directory; best.pt is written here")
    ap.add_argument("--init", help="stage 2: the stage-1 best.pt to warm-start from")
    ap.add_argument("--train", default="data/cremp/train.pkl")
    ap.add_argument("--val", default="data/cremp/val.pkl")
    ap.add_argument("--bs", type=int, default=EFFECTIVE_BATCH,
                    help="batch per optimiser micro-step; --bs x --accum is the effective batch (2,048)")
    ap.add_argument("--accum", type=int, default=1, help="gradient-accumulation steps")
    ap.add_argument("--workers", type=int, default=4, help="data-loader processes (throughput only)")
    A = ap.parse_args()
    if (A.stage == 2) != (A.init is not None):
        ap.error("--init is required by --stage 2 and taken by it only")
    if not torch.cuda.is_available():
        sys.exit("train.py: CUDA is required")
    dev = "cuda"
    stage2 = A.stage == 2
    lr, patience = LEARNING_RATE[A.stage], PATIENCE[A.stage]
    os.makedirs(A.out, exist_ok=True)
    torch.manual_seed(A.seed); torch.cuda.manual_seed_all(A.seed); np.random.seed(A.seed); random.seed(A.seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    gen = torch.Generator(); gen.manual_seed(A.seed)            # the loader's shuffle
    tr = DataLoader(FADS(A.train, stage2), batch_size=A.bs, shuffle=True, num_workers=A.workers,
                    drop_last=True, persistent_workers=A.workers > 0, generator=gen)
    va = DataLoader(FADS(A.val, stage2), batch_size=A.bs, shuffle=False, num_workers=min(A.workers, 4))
    net = FAFlowNet().to(dev)
    if stage2:
        net.load_state_dict(torch.load(A.init, map_location=dev, weights_only=False)["model"])
    print(f"stage {A.stage} | seed {A.seed} | lr {lr} | patience {patience} | "
          f"{'init ' + A.init if stage2 else 'from scratch'} | "
          f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    args = dict(vars(A), lr=lr, patience=patience, hidden=D_MODEL, layers=N_BLOCKS)

    def step(batch):
        """The stage's loss on one batch, and its components for the log."""
        batch = batch.to(dev)
        G = int(batch.batch.max()) + 1
        t = torch.rand(G, device=dev)                           # one flow time per example
        t_node = t[batch.batch]
        theta_t, vtar = interpolate(batch.theta, t_node)
        ang_t, vang = abs_interpolate(batch.ang_abs, t_node, MU_ALPHA, SIGMA_ALPHA)
        len_t, vlen = abs_interpolate(batch.len_abs, t_node, MU_ELL, SIGMA_ELL)
        vth, vda, vdl, q = net(batch, theta_t, ang_t, t, len_t)
        rot = batch.is_rot > 0.5                                # F: the transported torsions
        l_tors = ((vth[rot] - vtar[rot]) ** 2).mean()
        l_ang = ((vda - vang) ** 2).mean()                      # A: every bond angle
        l_len = ((vdl - vlen) ** 2).mean()                      # L: every bond length
        loss = l_tors + l_ang + l_len                           # L_FM of Eq. (6), unit weights
        with torch.no_grad():                                   # endpoint-estimate errors, for the log
            e = wrap(wrap(theta_t + (1 - t_node) * vth) - batch.theta).abs()
            rg = rot & (batch.is_ring > 0.5); sd = rot & (batch.is_ring < 0.5)
            met = {"l_tors": float(l_tors), "l_ang": float(l_ang), "l_len": float(l_len),
                   "err_ring": float(e[rg].sum()), "n_ring": int(rg.sum()),
                   "err_side": float(e[sd].sum()), "n_side": int(sd.sum()),
                   "err_ang": float((ang_t + (1 - t_node) * vda - batch.ang_abs).abs().mean()),
                   "err_len": float((len_t + (1 - t_node) * vdl - batch.len_abs).abs().mean())}
        rig = batch.is_rot < 0.5                                # R: the rigid torsions, regressed
        if rig.any():
            loss = loss + ((q[rig, 0] - torch.sin(batch.theta[rig])) ** 2 + (q[rig, 1] - torch.cos(batch.theta[rig])) ** 2).mean()
        if stage2:                                              # L2 = L1 + L_dist, Eq. (7)
            th1 = wrap(theta_t + (1 - t_node) * vth)
            an1 = ang_t + (1 - t_node) * vda
            ln1 = len_t + (1 - t_node) * vdl
            ld = dist_loss(batch, th1, an1, ln1)
            met["dist"] = float(ld.detach())
            loss = loss + ld
        return loss, met

    best, since = float("inf"), 0
    for ep in itertools.count():
        net.train(); tl = 0.0; nb = 0; t0 = time.time()
        opt.zero_grad()
        for i, b in enumerate(tr, 1):
            loss, _ = step(b)
            (loss / A.accum).backward()
            if i % A.accum == 0:                                # step once the micro-batches are summed
                opt.step(); opt.zero_grad()
            tl += loss.item(); nb += 1
        net.eval(); vl = 0.0; vn = 0; M = {}
        with torch.no_grad():
            for b in va:
                loss, met = step(b)
                vl += loss.item(); vn += 1
                for k, v in met.items():
                    M[k] = M.get(k, 0.0) + v
        val = float(np.float32(vl) / np.float32(max(vn, 1)))   # in float32, as the released runs did
        trl = float(np.float32(tl) / np.float32(max(nb, 1)))
        if val < best:
            best = val; since = 0
            torch.save(_ckpt(net, args, opt, ep, best, since), os.path.join(A.out, "best.pt"))
        else:
            since += 1
        vn = max(vn, 1)
        print(f"ep {ep:03d} | train {trl:.4f} | val {val:.4f}"
              f" | tors {M['l_tors'] / vn:.4f} ang {M['l_ang'] / vn:.4f} len {M['l_len'] / vn:.4f}"
              f" | x1err ring {np.degrees(M['err_ring'] / max(M['n_ring'], 1)):.1f}d"
              f" side {np.degrees(M['err_side'] / max(M['n_side'], 1)):.1f}d"
              f" ang {M['err_ang'] / vn:.4f} len {M['err_len'] / vn:.4f}"
              + (f" | dist {M['dist'] / vn:.4f}" if stage2 else "") + f" | {time.time() - t0:.1f}s", flush=True)
        if since >= patience:
            print(f"early stop @ ep {ep:03d} (no val improvement for {patience} epochs; best {best:.4f})", flush=True)
            break


if __name__ == "__main__":
    main()
