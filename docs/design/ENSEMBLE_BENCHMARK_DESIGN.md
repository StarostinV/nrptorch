# Benchmark of the ensemble explorers — design for approval

Date: 3 Dec 2026. Code under test: branch `ensemble-explorers` (StretchMove, DEMove, Mixture,
Untempered; docs/design/ENSEMBLE_DESIGN.md). Nothing here runs before the user approves this document.

## 1. Questions

Q1. Does DE as NRPT's local move help where NRPT with random-walk moves fails? On the Gaussian
mixtures with D = 16 and D = 32 (docs/results/gmm.jsonl), NRPT(RWM) has mode-weight error
0.21-0.71, and round trips almost stop. The explorer design attributed this to local exploration
by random-walk moves. DE proposals are built from differences between walkers, so they follow the
shape of the target at each temperature (affine invariance) instead of a diagonal scale.

Q2. Does the user's mixture (a fixed gamma0 = 1 move, which can carry a walker from one mode to
another, plus a tuned small DE move) help inside NRPT, where the hot temperatures put walkers in
several modes at once? Untempered, it did not help on XRR (median R-hat 5.22 vs 4.98).

Q3. Validation of the library: does `Untempered(DEMove / StretchMove)` reproduce the earlier
benchmark-code runs (`gmm_ensemble.jsonl`, `gmm_de_mix.jsonl`) on the same targets and layout?

## 2. Notation

- D: dimension. M: number of mixture components of a target.
- K: number of temperatures per NRPT ladder; B: number of ladders. One NRPT sweep evaluates the
  target density K * B times (one local step per temperature, the reference draw at beta = 0
  counted as one evaluation, as in the existing records).
- C: number of chains of an untempered run. One untempered sweep evaluates the density C times.
- W: ensemble size. In NRPT an ensemble is a block of W ladders at one temperature; in an
  untempered run, a block of W chains. E = B / W (or C / W) ensembles = independent units.
- TV (`gmm_tv`): total-variation error of the estimated mixture weights,
  0.5 * sum_m |w_hat_m - w_m|. w_hat_m is the average over all retained draws of the exact
  posterior responsibility of component m, whose expectation under the target is exactly w_m.
  This is the primary metric, as in the README.
- "missed" start: every chain starts in one component (the existing `missed_mode_init`).
  "reference" start: draws from the reference distribution.

## 3. Targets

The existing GMM suite, unchanged (benchmarks/targets.py): random rotated covariances, unequal
weights, exact truth. 8 targets: D in {2, 8, 16, 32} with M in {4, 4, 8, 4}, two separations
(s = 6, 10), each from both starts = 16 settings.

## 4. Arms (equal density evaluations per sweep: 2048)

Kernels compared with and without tempering, the same kernel on both sides.

| arm | sampler | local move | layout |
|---|---|---|---|
| N-RWM | NRPT | RandomWalkMH | K = 32, B = 64 |
| N-DE | NRPT | DEMove (tuned) | K = 32, B = 64, W = max(16, 2D) |
| N-DEmix | NRPT | Mixture: 0.1 x DEMove(gamma0=1, fixed) + 0.9 x DEMove (tuned) | same |
| N-STR | NRPT | StretchMove (a = 2) | same |
| U-DE | Untempered | DEMove (tuned) | C = 2048, W = 128 (16 ensembles) |
| U-DEmix | Untempered | the same mixture as N-DEmix | same |
| U-STR | Untempered | StretchMove | same |

Why K = 32, B = 64 rather than the K = 128, B = 16 of the existing GMM records: ensembles are made
of ladders, so B must hold several ensembles of W >= 2D walkers. With B = 64:
W = 16 (D = 2, 8) gives E = 4 ensembles per temperature; W = 32 (D = 16) gives E = 2;
W = 64 (D = 32) gives E = 1. N-RWM is rerun at the same K and B, so the NRPT comparison holds the
layout fixed; the K = 128 records stay as a second reference. Consequence: at D = 16 and 32, R-hat
over independent units is unavailable or weak (E <= 2); TV against the truth is unaffected.

Settings shared by all arms (as in the existing GMM suite): 4096 warmup sweeps with adaptation
(schedule for NRPT; step sizes and diagonal preconditioner), 8192 production sweeps, every 4th
draw retained, float32, local GPU (RTX 3060), one seed (seed 0).

## 5. Measurements per run

TV (primary); maximum per-component weight error; number of components with less than 10% of
their mass; mean and covariance error; R-hat and bulk ESS on independent units (ensemble-mean
traces for ensemble arms); ESS per million evaluations; for NRPT: round-trip rate, swap rejection
per temperature pair, barrier estimate; per-move acceptance per temperature (Mixture: both
moves); nonfinite counts; wall time (contended GPU, informational only). Every record is stamped
with the commit, torch/CUDA versions and hardware.

## 6. Registered expectations

E1 (Q3, validation). From the missed start, U-DE and U-STR stay in the starting component: TV equals
the missed-start value of each target, as in gmm_ensemble.jsonl (for example 0.4669 for
gmm_d8_m4_s6). From the reference start their TV is within the 3-seed range of the earlier records
or explainably different (U-DE now tunes its step size; the earlier runs used a fixed gamma).
A difference beyond that would point to a library bug and stops the analysis until explained.

E2 (Q1). If the local-move diagnosis is right, N-DE has a lower TV than N-RWM at D = 16 and 32
from both starts, by more than the 3-seed spread of the existing NRPT records at those targets
(about 0.02-0.09 TV). No improvement means DE does not fix the local exploration problem in this
regime. This is a screen with one seed, so a positive result is a candidate to replicate with 3
seeds, not a finding.

E3 (Q2). N-DEmix has a lower TV than N-DE from the missed start. No prediction for the reference
start.

E4. At D = 2 and 8 every NRPT arm reaches TV < 0.1 (N-RWM did at K = 128). If N-RWM at K = 32
does not, the smaller ladder, not the move, explains differences there, and the D = 2/8 rows are
read only as comparisons at fixed K.

## 7. Cost

7 arms x 16 settings = 112 runs. Estimate 2-4 minutes per run (sweeps plus diagnostics) on the
shared GPU: about 4-7 hours. The GPU is shared with the user's other jobs (sellingflow was using it
at 100% on 3 Dec), so timings are informational.

## 8. Code and procedure

- New runner `benchmarks/run_lib.py` that builds every arm from library calls (NRPT, Untempered,
  DEMove, StretchMove, Mixture) and reuses `benchmarks/run.py`'s targets, starts and `metrics()`.
  `run.py` and its records are not changed.
- Smoke test of the runner (tiny sweeps, every arm, CPU and GPU) before review.
- Codex review of the runner and of this design before the queue starts; launch exactly the
  reviewed commit from a clean detached worktree; resumable queue (one JSONL line per finished
  run, skip finished keys); raw records to docs/results/ensemble_gmm.jsonl.
- Report: one table of TV per target, start and arm, then at most one figure, after the results
  are curated.

## 8a. Differences from the earlier records (codex pre-launch review, 3 Dec)

- Same targets, truth, missed-start draws (seed 10000 + seed) and point-estimate metrics. The NRPT
  layout change assigns the same pool of missed-start draws to different slots.
- Random streams differ: the library derives separate initialization / local / exchange
  generators from the seed, and the untempered reference starts are library draws. Runs are not
  seed-paired with the old ones: compare against their 3-seed ranges, not run by run.
- Untempered kernels evaluate the target through the path (log q + score); same target, not
  bitwise the old trajectories.
- Ensemble arms: R-hat, bulk/tail/mean ESS, their validity count and the TV standard error are
  computed over ensembles (ensemble-mean traces, bootstrap over ensembles); walker-level values
  are kept only under *_walkers keys. Not comparable to the walker-level ESS/R-hat of old records.
- `evals_total` includes initialization, as in run.py. Records carry the full per-pair swap
  rejection, the canonical run configuration, and the imported nrptorch path.

## 9. Out of scope (later, separately approved)

XRR with the new arms; three-seed replication of whatever E2/E3 show; reversible-PT arms with DE;
DE mixed with RWM or HMC inside NRPT; throughput benchmarks of mixtures (host syncs).
