"""Every setting of the reported model in one place, named the way the paper names it (Section 3,
Appendix C, Table A5). None of them is a knob: each is the value the released checkpoints were trained
and sampled with."""

# ---- Velocity field and graph encoder (Appendix C.2, C.3; Table A5) --------------------------------
D_MODEL = 384              # "Model width": hidden width d_model
N_BLOCKS = 8               # "Transformer blocks": DiT blocks of the velocity field
N_HEADS = 8                # "Attention heads"
DELTA_MAX = 16             # shortest-path distance cap delta_max of Eq. (9)
DIST_EMB_WIDTH = 32        # width of the distance-bucket embedding Emb_delta of Eq. (9)
MAX_Z = 40                 # rows of the atomic-number embedding Emb(Z_k), "40 -> 384" in Eq. (8)
GC_DEPTH = 2               # "GraphCliff embedding depth": two GraphCliff layers (C.2)
PAIR_FEATURE_WIDTH = 6     # "Pair-feature width" (Table A5); GraphCliff takes it as the order K of its
                           # long-range polynomial filter
GC_GROUPS = 4              # GraphCliff channel groups
GC_LONG_DROPOUT = 0.1      # dropout on GraphCliff's long-range branch (training only)

# ---- Priors and training (Section 3.3; Appendix C.4; Table A5) -------------------------------------
MU_ALPHA, SIGMA_ALPHA = 1.95, 0.20      # bond-angle prior N(mu_alpha, sigma_alpha^2), rad
MU_ELL, SIGMA_ELL = 1.45, 0.15          # bond-length prior N(mu_ell, sigma_ell^2), angstrom
EFFECTIVE_BATCH = 2048                  # "Effective batch size", both stages
LEARNING_RATE = {1: 2e-4, 2: 2e-5}      # "Learning rate": first stage, second stage (a tenth)
PATIENCE = {1: 30, 2: 10}               # early stopping on validation loss, per stage
DIST_CUTOFF = 8.0                       # L_dist pairs: closer than 8 A in the reference (Eq. 7)

# ---- Sampling and ring closure (Section 3.4; Appendix C.5) -----------------------------------------
EULER_STEPS = 20                                        # Euler steps, dt = 1/20 (Eq. 11)
RENOISE_TIMES = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)    # restarts of Eq. (12)
GN_MAX_ITER = 40           # the closure solve stops after 40 iterations ...
GN_RMS_TOL = 1e-3          # ... or at an RMS residual of 1e-3 A (RMS over its nine Cartesian components)
PROX_W = 0.3               # w of Eq. (13), proximity to the values flow matching proposed
LAMBDA0 = 1e-3             # Gauss-Newton damping: starts here, halves after a step that lowers the
                           # residual, quadruples after one that does not

# ---- Steric refinement, Eq. (14) (Appendix C.5) -----------------------------------------------------
REFINE_STEPS, REFINE_LR = 200, 0.02     # Adam steps and learning rate
CLASH_CUTOFF = 2.3                      # flat-bottomed repulsion cutoff c, angstrom
W_REP, W_RES = 20.0, 0.1                # w_rep, w_res
W_E1, W_E2 = 10.0, 5.0                  # w_ij on E1 (bonds) and on E2 (bond-angle ends)
CLOSING_BOND, W_CLOSING = 1.5348, 1000.0  # closing-bond target (training-split mean, A) and weight

# ---- Evaluation protocol (Section 4) ----------------------------------------------------------------
CONFORMERS_PER_REFERENCE = 2            # "twice as many conformers as it has references"
