# CycloFlow: Internal Coordinate Flow Matching and Geometric Ring Closure for Cyclic Peptide Conformer Generation

Code for the ICLR submission. Anonymous release.

This is the submitted code with one defect corrected, described under **The correction** below. The
correction makes the code do what Appendix F of the paper already describes, so the method is the one
the paper reports. The checkpoints are unchanged. It raises the method's own row of Table 1 from
72.4 to 78.6 ring COV-F1.

## The correction

Appendix F fixes the six coordinates the ring-closure solve may change: three rotatable ring torsions
are reserved for the flow, the solver takes `min(6, R - 3)` of the rest, and the set is topped "up to
six with ring bond angles at the closing bond". The closing bond joins ring atom `n-1` to ring atom
`0`, and the appendix says which two angles those are and why: the atom order puts the closing bond on
a C-C bond joining a carbonyl carbon to the next alpha carbon, where "the bond angles at its ends are
ordinary", unlike the amide C-N alternative whose angles are held by planarity.

The submitted code topped the set up with

```python
closure_ang = list(range(n - 1, 2, -1))[:6 - n_ct]
```

which walks backwards from node `n-1` and never includes the two angles at the closing bond itself.
The corrected line is

```python
closure_ang = ([1, 0] + list(range(n - 1, 2, -1)))[:6 - n_ct]
```

This is a discrepancy between code and paper, not a change of method: the paper describes the
corrected behaviour. It lives in `cycloflow/closure.py` and in the shipped `data/test.pkl`, whose
`closure_ang` field records the set per molecule; the two packs differ in that field alone and the
scorer does not read it, so they score identically. Molecules whose solver already takes six torsion
angles have no closure bond angle and are untouched -- Appendix F counts 117 of the 1,000 test
molecules, all 6-mers.

Four smaller departures from the submitted description are corrected with it, each back to the
paper's own words and none a change of method: the closure bond angles are integrated by the flow
like everything else (Section 3.4); the graph embedding is computed once per molecule (Appendix C);
the Gauss-Newton solve stops at an RMS residual of 1e-3 A or after 40 iterations (Appendix C.5); and
the three atoms the reconstruction starts from are placed in a canonical frame from generated
coordinates rather than copied out of the molecule's first reference conformer, so the sampler "needs
nothing about a molecule beyond its graph" (Section 3.3). That last one means the sampler here has
strictly less information about each test molecule than the submitted one had, and scores higher.

## Table 1

Agreement with the reference ensembles. Each of the last four rows changes a single component of the
full CycloFlow and keeps the others. Every row is as submitted except the one marked, which is this
code.

| Method | Params | COV-F1 ring | COV-F1 all | MAT ring | MAT all | W1 ring | W1 all | Clash % |
|---|---|---|---|---|---|---|---|---|
| Reference oracle | - | 96.7+-0.1 | 94.1+-0.2 | 0.019 | 0.127 | 0.010 | 0.123 | 0.00 |
| ETKDGv3 | - | 0.0+-0.0 | 0.6+-0.0 | 0.661 | 1.647 | 0.839 | 2.089 | 1.23 |
| + MMFF94 | - | 9.3+-0.0 | 7.6+-0.1 | 0.491 | 1.469 | 0.789 | 2.048 | 0.00 |
| Torsional Diffusion | 1.1M | 0.0+-0.0 | 0.3+-0.1 | 0.656 | 1.673 | 0.831 | 2.110 | 26.14 |
| RINGER | 12M | 67.6+-1.0 | 64.8+-0.2 | 0.293 | 0.810 | 0.458 | 1.264 | 21.28 |
| MCF-S | 13M | 27.5+-3.2 | 31.4+-3.2 | 0.368 | 1.180 | 0.681 | 1.842 | 26.90 |
| ET-Flow-SO(3) | 9.1M | 35.7+-2.1 | 31.8+-1.3 | 0.350 | 1.166 | 0.675 | 1.856 | 5.47 |
| AGDiff | 1.3M | 4.9+-0.3 | 1.7+-0.1 | 0.563 | 1.784 | 0.909 | 2.416 | 5.13 |
| AvgFlow-DiT | 52M | 45.7+-1.1 | 43.1+-1.3 | 0.338 | 1.085 | 0.600 | 1.669 | 0.02 |
| CycloFlow, as submitted | 32M | 72.4+-1.3 | 75.2+-0.3 | 0.164 | 0.555 | 0.198 | 0.841 | 1.35 |
| **CycloFlow, this code** | 32M | **78.6+-0.7** | **76.2+-0.3** | **0.142** | **0.509** | **0.162** | **0.792** | **0.06** |
| First stage only | 32M | 68.2+-1.2 | 72.5+-0.4 | 0.175 | 0.589 | 0.262 | 0.983 | 1.87 |
| No steric refinement | 32M | 72.4+-1.3 | 75.1+-0.3 | 0.165 | 0.556 | 0.200 | 0.845 | 4.56 |
| No closure solve | 32M | 31.3+-0.6 | 73.8+-0.4 | 0.229 | 0.617 | 0.312 | 0.898 | 1.68 |
| SLSQP closure | 32M | 47.5+-0.5 | 65.3+-0.5 | 0.327 | 0.817 | 0.569 | 1.339 | 16.88 |

**Only the method's own row changes.** The baseline rows and the four ablation rows are exactly as
submitted; nothing here re-runs or re-scores a baseline. Corrections to some baselines exist outside
this repository and are not reflected above, so the distance between the corrected row and the
baseline rows is not a corrected-against-corrected comparison.

## Layout

| file | role |
|---|---|
| `train.py` | training entry point, both stages |
| `generate.py`, `relax.py` | sample, relax under seam constraints |
| `cycloflow_score.py` | standalone scorer: COV-F1, MAT, W1, clash (numpy, scipy, rdkit only) |
| `build_dataset.py` | build the split pickles from raw CREMP |
| `cycloflow/closure.py` | internal coordinates, the atom order, NeRF, the closure coordinates of Appendix F and the Gauss-Newton solve |
| `cycloflow/flow_model.py` | the velocity field and the interpolants |
| `cycloflow/graph_encoder.py` | GraphCliff encoder for the graph embedding path |
| `cycloflow/sampler.py` | Euler sampler with its restarts, the closure, the rebuild |
| `cycloflow/dataset.py` | the training dataset |
| `cycloflow/slsqp_closure.py` | RINGER's SLSQP closure, for that ablation only |
| `cycloflow/relax_ff.py` | the steric refinement |
| `cycloflow/constants.py` | every setting of the reported model |
| `cycloflow/__main__.py` | `python -m cycloflow <command>` dispatcher |

No environment variable is read. Every script needs a CUDA device except `build_dataset.py` and the
scorer, which are CPU programs.

## Environment

```bash
conda env create -f environment.yml && conda activate cycloflow
```

`cycloflow_score.py` needs only numpy, scipy and rdkit, and rdkit is pinned to 2023.09.6.

## Data

CREMP (Grambow et al., 2024) is public and is **not** redistributed here. Download its
per-molecule conformer pickles into `data/cremp_raw/` -- one file per macrocycle, named
`<sequence>.pickle` (e.g. `A.A.A.S.P.pickle`) and holding `rd_mol` with its conformers plus
a `conformers` list carrying `boltzmannweight`. Then:

```bash
python build_dataset.py
```

That reads `splits/`, which pins the exact split every number in the paper was computed on
by macrocycle name, and writes `data/cremp/{train,val,test}.pkl`. It keeps each molecule's 40
highest Boltzmann-weighted conformers, heavy atoms only, giving 1,262,111 / 140,324 / 39,784
conformers. Use `--pickle_dir` and `--out` for other locations. The `data/test.pkl` shipped here is
that build's test split, carrying the corrected closure set.

| split | macrocycles | 4-mer (12) | 5-mer (15) | 6-mer (18) |
|---|---|---|---|---|
| train | 31,679 | 15,566 | 11,987 | 4,126 |
| val | 3,519 | 1,743 | 1,310 | 466 |
| test | 1,000 | 533 | 347 | 120 |
| **total** | **36,198** | 17,842 | 13,644 | 4,712 |

The split is by macrocycle, not by conformer, and no name appears in two splits (verified,
0 overlaps). The test split is the 1,000 held-out peptides of RINGER (Grambow et al., 2023).
`splits/manifest.csv` gives `name,split,ring_size,n_atoms` for every macrocycle, where
`ring_size` counts backbone ring atoms: 12, 15 and 18 for 4-, 5- and 6-residue rings.

**Generate against the pack you score against.** `data/test.pkl` starts every ring walk at the CA of
a C(=O)-CA closing bond. An ensemble generated against any other atom order mismatches atoms without
tripping any structural check; measured, it costs 72.5 -> 58.8 ring COV-F1 and drives the clash rate
to 20%.

## Training

Both stages run through `train.py`, and the reported configuration is the default. `--stage 2` sets
the last three rows and requires `--init`. Training is untouched by the correction.

```bash
python train.py --stage 1 --seed 10 --out logs/stage1_s10 \
  --train data/cremp/train.pkl --val data/cremp/val.pkl

python train.py --stage 2 --seed 10 --out logs/stage2_s10 \
  --init logs/stage1_s10/best.pt \
  --train data/cremp/train.pkl --val data/cremp/val.pkl
```

| | first stage | second stage |
|---|---|---|
| initialisation | from scratch | first-stage `best.pt` |
| effective batch | 2,048 | 2,048 |
| all-atom distance term | off | on (weight 1.0, 8 A cutoff) |
| learning rate | 2e-4 | 2e-5 |
| early-stopping patience | 30 | 10 |

Both stages use the same data and the same task, so the second is a second training stage, not
fine-tuning. The effective batch is `--bs x --accum`; every reported run used 2,048.

## Checkpoints

The three second-stage checkpoints behind every reported number, one per seed:

**https://drive.google.com/drive/folders/1O5Xo66JvjR5UJVzQ8Ay5_ht84yzdKu1k?usp=sharing**

The folder holds `cycloflow_ckpts/best_s{10,20,30}.pt`, one per seed. Each is a second-stage run of
the default configuration above, stopped by the patience-10 criterion; their stored
`args["patience"]` reads 30, inherited from the first-stage checkpoint they were initialised from.

These are the same files every number in the paper was produced with. The correction is inference-side
plus the shipped pack, so nothing was retrained for it: the corrected row comes from these weights.

## Evaluation

```bash
for S in 10 20 30; do
  python generate.py cycloflow_ckpts/best_s$S.pt --test data/test.pkl --seed $S --out out/run_s${S}_gen.pkl
  python relax.py --test data/test.pkl --gen out/run_s${S}_gen.pkl --out out/run_s${S}_relax.pkl
done
python cycloflow_score.py --test data/test.pkl --gen "out/run_s*_relax.pkl" --w1
```

That is the whole reproduction of the corrected row. Each checkpoint is sampled with its own seed,
which is the published pairing. `--gen` takes one glob per arm and one file per seed.

The ablation rows that change inference only run from the same checkpoints: score `*_gen.pkl` instead
of `*_relax.pkl` for no steric refinement, `--closure none` for no closure solve, and
`--closure slsqp` for the SLSQP closure, which needs RINGER (github.com/Genentech/ringer) importable.
First stage only needs a first-stage checkpoint and is not distributed here.

## Reproducibility

* `--seed` fixes weight initialisation, data order and noise draws. Model construction is
  exact: the same seed gives bit-identical initial weights in every process.
* Training is **not** bit-deterministic. The scatter reductions use CUDA atomics, whose
  accumulation order varies between runs.
* **First-stage** runs drift. Repeating one moves the first-epoch loss by ~0.004, the same
  order as the gap between two independent repetitions.
* **Second-stage** runs reproduce to 4 decimal places in every loss term.
* Every reported number is a mean over three seeds, whose spread is far larger than this
  drift.
