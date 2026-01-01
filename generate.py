#!/usr/bin/env python
"""Generate an ensemble for every molecule of a test pack (Section 3.4).

  python generate.py <ckpt.pt> --seed 10 --out out/run_s10_gen.pkl [--test data/test.pkl]

Each molecule gets twice as many conformers as it has references (Section 4). The output is a list of
records {name, coords [S, N, 3] float32, n_ring, n_atom, n_ref}, heavy atoms in the pack's atom order.
Scoring is cycloflow_score.py's job; this script only generates, and the time it prints runs from the
first network call to the last record written (Appendix D, Table A4)."""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch

from cycloflow.constants import CONFORMERS_PER_REFERENCE
from cycloflow.flow_model import FAFlowNet
from cycloflow.sampler import sample_geometry


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="a released checkpoint, e.g. cycloflow_ckpts/best_s10.pt")
    ap.add_argument("--test", default="data/test.pkl", help="the pack to generate against")
    ap.add_argument("--seed", type=int, required=True, help="sampling seed; the reported runs use 10, 20, 30")
    ap.add_argument("--out", required=True, help="output pickle")
    ap.add_argument("--closure", choices=["gn", "none", "slsqp"], default="gn",
                    help="ring closure: gn is CycloFlow's Gauss-Newton solve; none and slsqp are the inference "
                         "ablations of Table 1 ('No closure solve', 'SLSQP closure'; slsqp needs RINGER)")
    ap.add_argument("--slsqp-workers", type=int, default=16, help="CPU processes for --closure slsqp")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("generate.py: CUDA is required")
    net = FAFlowNet().cuda()
    net.load_state_dict(torch.load(a.ckpt, map_location="cuda", weights_only=False)["model"])
    net.eval()
    mols = pickle.load(open(a.test, "rb"))
    torch.manual_seed(a.seed)
    store = []
    torch.cuda.synchronize()
    t0 = time.time()
    for m in mols:
        with torch.no_grad():
            P = sample_geometry(net, m, CONFORMERS_PER_REFERENCE * len(m["seed"]), a.closure, a.slsqp_workers)
        store.append(dict(name=m["name"], coords=np.asarray(P, dtype=np.float32),
                          n_ring=m["n_ring"], n_atom=m["N"], n_ref=len(m["seed"])))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(store, f, protocol=4)
    print(f"{a.out}: {len(store)} molecules, {sum(len(r['coords']) for r in store)} conformers, "
          f"{time.time() - t0:.1f} s from the first network call to the last record written", flush=True)


if __name__ == "__main__":
    main()
