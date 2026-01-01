"""`python -m cycloflow <command>` -- one entry point for the whole pipeline.

The five scripts at the repository root are the programs; this runs them as subprocesses with the same
interpreter and the same argv, so a command here is the command in the README. `--dry-run` prints the
argv it would execute.

    python -m cycloflow predict  <ckpt> --out out/run --seeds 10    # generate + refine, one seed
    python -m cycloflow score    --test data/test.pkl --gen 'out/run_s*_relax.pkl' --w1
    python -m cycloflow generate | relax | train | build-dataset     # the scripts, verbatim
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PASSTHROUGH = {
    "generate": "generate.py",
    "relax": "relax.py",
    "score": "cycloflow_score.py",
    "train": "train.py",
    "build-dataset": "build_dataset.py",
}


def _run(name, argv, dry=False):
    cmd = [sys.executable, "-u", os.path.join(ROOT, PASSTHROUGH[name]), *[str(x) for x in argv]]
    print("+ " + " ".join(cmd), flush=True)
    return 0 if dry else subprocess.call(cmd)


def predict(argv):
    ap = argparse.ArgumentParser(
        prog="python -m cycloflow predict",
        description="Generate an ensemble from a checkpoint and refine it: generate.py then relax.py.")
    ap.add_argument("ckpt", help="checkpoint, e.g. cycloflow_ckpts/best_s10.pt")
    ap.add_argument("--test", default=os.path.join(ROOT, "data", "test.pkl"),
                    help="the pack to generate against (default: %(default)s)")
    ap.add_argument("--out", required=True,
                    help="output prefix: writes <out>_s<seed>_gen.pkl and, unless --no-relax, "
                         "<out>_s<seed>_relax.pkl")
    ap.add_argument("--seeds", type=int, nargs="+", default=[10], metavar="S",
                    help="sampling seeds (default: 10)")
    ap.add_argument("--no-relax", action="store_true",
                    help="stop after generation (Table 1, 'No steric refinement')")
    ap.add_argument("--closure", choices=["gn", "none", "slsqp"], default="gn",
                    help="ring closure; none and slsqp are the inference ablations of Table 1 (default: gn)")
    ap.add_argument("--score", action="store_true", help="also run the scorer over every seed written")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit")
    a = ap.parse_args(argv)
    for s in a.seeds:
        gen = f"{a.out}_s{s}_gen.pkl"
        if _run("generate", [a.ckpt, "--test", a.test, "--seed", s, "--out", gen,
                             "--closure", a.closure], a.dry_run):
            sys.exit(f"cycloflow: generate failed for seed {s}")
        if not a.no_relax and _run("relax", ["--test", a.test, "--gen", gen,
                                             "--out", f"{a.out}_s{s}_relax.pkl"], a.dry_run):
            sys.exit(f"cycloflow: relax failed for seed {s}")
    if a.score:
        tag = "gen" if a.no_relax else "relax"
        if _run("score", ["--test", a.test, "--gen", f"{a.out}_s*_{tag}.pkl", "--w1"], a.dry_run):
            sys.exit("cycloflow: score failed")
    return 0


USAGE = """usage: python -m cycloflow <command> [...]

  predict         generate an ensemble from a checkpoint and refine it
  generate        generate.py          -- generation
  relax           relax.py             -- steric refinement of a saved ensemble
  score           cycloflow_score.py   -- COV, MAT, clash, W1
  train           train.py             -- two-stage training
  build-dataset   build_dataset.py     -- build the packs from raw CREMP

`python -m cycloflow <command> --help` shows that command's own options.
"""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(USAGE, end="")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "predict":
        return predict(rest)
    if cmd in PASSTHROUGH:
        return _run(cmd, rest)
    sys.exit(f"cycloflow: unknown command {cmd!r}\n\n{USAGE}")


if __name__ == "__main__":
    sys.exit(main())
