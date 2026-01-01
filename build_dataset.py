#!/usr/bin/env python
"""Build the train / val / test packs from the raw CREMP pickles (Appendix C.1): for each macrocycle the
heavy-atom graph, its atom order and ancestors, r_k, the closure coordinates, and the internal coordinates of
its K = 40 highest Boltzmann-weighted conformers."""
import os, pickle, argparse, csv, time
import numpy as np
from cycloflow.closure import fa_parse, fa_internal


def process(f, max_confs):
    d = pickle.load(open(f, "rb")); mol = d["rd_mol"]
    P = fa_parse(mol)
    if P is None:
        return None
    confs = d["conformers"]; ncf = mol.GetNumConformers()
    order = sorted(range(ncf), key=lambda i: -confs[i]["boltzmannweight"])[:max_confs]
    N = P["N"]
    L = np.zeros((len(order), N), np.float32); ANG = np.zeros_like(L); DIH = np.zeros_like(L)
    seed = np.zeros((len(order), 3, 3), np.float32); bw = np.zeros(len(order), np.float32)
    wrap = np.zeros((len(order), 3, 3), np.float32)
    for r, ci in enumerate(order):
        conf = mol.GetConformer(ci)
        Lk, Ak, Dk, coord, wr = fa_internal(conf, P)
        L[r] = Lk; ANG[r] = Ak; DIH[r] = Dk; seed[r] = coord[0:3]; wrap[r] = wr
        bw[r] = confs[ci]["boltzmannweight"]
    return dict(name=os.path.basename(f)[:-7], N=N, n_ring=P["n_ring"],
                atomic=P["atomic"].astype(np.int16), edges=P["edges"].astype(np.int16),
                edge_feat=P["edge_feat"], node_feat=P["node_feat"],
                anc=P["anc"].astype(np.int16), rot_atom=P["rot_atom"],
                closure=P["closure"].astype(np.int16), closure_ang=P["closure_ang"].astype(np.int16),
                L=L, ANG=ANG, DIH=DIH, seed=seed, wrap=wrap, boltzmann=bw)


def worker(t):
    f, mc = t
    try:
        return process(f, mc)
    except Exception as e:
        return {"fail": str(e)[:40]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pickle_dir", default="data/cremp_raw")
    ap.add_argument("--splits", default="splits",
                    help="directory holding train.txt / val.txt / test.txt")
    ap.add_argument("--out", default="data/cremp",
                    help="output directory holding train.pkl / val.pkl / test.pkl; with --names or "
                         "--csv it is the output pickle path itself")
    # Build one split instead, from an explicit name list or a CREMP-style csv.
    ap.add_argument("--names", help="one macrocycle name per line")
    ap.add_argument("--csv")
    ap.add_argument("--max_confs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    if args.names or args.csv:
        jobs = [(args.names, args.csv, args.out)]
    else:
        jobs = [(os.path.join(args.splits, f"{s}.txt"), None,
                 os.path.join(args.out, f"{s}.pkl")) for s in ("train", "val", "test")]
    for names, csvf, out in jobs:
        build(args, names, csvf, out)


def build(args, names, csvf, out):
    if names:
        seqs = [ln.strip() for ln in open(names) if ln.strip()]
    else:
        seqs = [r["sequence"] for r in csv.DictReader(open(csvf))]
    files = [os.path.join(args.pickle_dir, s + ".pickle") for s in seqs]
    missing = [f for f in files if not os.path.exists(f)]
    files = [f for f in files if os.path.exists(f)]
    if missing:
        print(f"WARNING: {len(missing)} of {len(seqs)} pickles not found, e.g. {missing[0]}", flush=True)
    if not files:
        raise SystemExit(f"no conformer pickles found under {args.pickle_dir} -- "
                         "download CREMP there first (see README)")
    import multiprocessing as mp
    res = []; fails = 0; t0 = time.time()
    with mp.Pool(args.workers) as pool:
        # imap, not imap_unordered: the record order must not depend on worker scheduling.
        for i, r in enumerate(pool.imap(worker, [(f, args.max_confs) for f in files], chunksize=4)):
            if r is None or "fail" in r:
                fails += 1
            else:
                res.append(r)
            if (i + 1) % 500 == 0:
                print(f"...{i+1}/{len(files)} ({time.time()-t0:.0f}s) kept={len(res)}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    pickle.dump(res, open(out, "wb"), protocol=4)
    from collections import Counter
    nconf = sum(len(r["seed"]) for r in res)
    print(f"\n=== FA DATASET: {len(res)} mols, {nconf} confs, {fails} fail ===")
    print(f"sizes: {dict(sorted(Counter(r['n_ring']//3 for r in res).items()))}")
    print(f"N (heavy atoms) median: {int(np.median([r['N'] for r in res]))}")
    print(f"saved {out} ({os.path.getsize(out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
