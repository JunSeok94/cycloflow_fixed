#!/usr/bin/env python
"""Steric refinement of a saved ensemble (Section 3.4; Eq. (14) of Appendix C.5).

  python relax.py --gen out/run_s10_gen.pkl --out out/run_s10_relax.pkl [--test data/test.pkl]

Reads the records generate.py writes and writes the same records with refined coordinates. The test pack
is read for the molecular graph only (bond pairs and the closing bond). The time it prints runs from the
first refinement to the last record written."""
import argparse
import os
import pickle
import sys
import time

import numpy as np
import torch

from cycloflow.relax_ff import relax


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="data/test.pkl", help="the pack the ensemble was generated against")
    ap.add_argument("--gen", required=True, help="generate.py output")
    ap.add_argument("--out", required=True, help="output pickle")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("relax.py: CUDA is required")
    mols = {m["name"]: m for m in pickle.load(open(a.test, "rb"))}
    recs = pickle.load(open(a.gen, "rb"))
    store = []
    t0 = time.time()
    for rec in recs:
        x = relax(torch.tensor(np.asarray(rec["coords"], np.float32), device="cuda"), mols[rec["name"]])
        store.append(dict(rec, coords=x.cpu().numpy().astype(np.float32)))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump(store, f, protocol=4)
    print(f"{a.out}: {len(store)} molecules refined, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
