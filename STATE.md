# nrptorch — STATE

Live head for the PyTorch NRPT library. Spec: `docs/SPEC.md` (v0.1).
Repo: github StarostinV/nrptorch (deploy key `~/.ssh/id_nrptorch_push`,
wired via `core.sshCommand`). Nested in llmlib, gitignored there.

## Standing rules
- Stop at M1 until correctness is established (spec section 13).
- Statistical tests: seeded, uncertainty-calibrated (between-ladder standard
  errors, |z| < 4.5); deterministic algebra tests in CI.
- Every new test is checked by seeding a bug that it must catch.

## Now
| item | state | next |
|---|---|---|
| M0-M1 sampler | done, codex x3 | - |
| M2 adaptation + ESS/R-hat | done 2026-12-02 (e5f8c28..a45c386), codex x3 (last round clean) | - |
| Benchmark campaign | done 2026-12-02 19:15-20:32, commit a45c386, RTX 3060, fp32; results/ (local, git-excluded): main.jsonl 117, allocation.jsonl 54, throughput.jsonl 66; 0 errors | summary below |
| Slot-parameter groups (G posteriors per run) | merged b0f265a; codex: no BLOCKING; G=1 bit-identical | - |
| GMM suite (exact-truth multimodal, user request 3 Dec) | done 00:15-01:51 from worktree @ 0f9e700, 144/144 ok; docs/results/gmm.jsonl | timings of records ~2-13 inflated (GPU shared with a precision probe 00:15:35-00:20:55) and possibly ~01:38-01:44 (CPU animation renders); accuracy unaffected |
| README, figures, animation | done 3 Dec: docs/figures/{fig_mode_weights,fig_throughput}.png, nrpt_gmm2d.{gif,mp4} (NRPT vs reversible PT, user asked for a stronger baseline than untempered RWM) | - |
| XRR benchmark | RUNNING (local 3060, shared); worktree ../nrptorch_wt_xrrrun @ f4f415d. K1 cal nrpt done (35 min: warmup 701 s + sample 1391 s; median ESS 2404/4096, R-hat 1.001). Reordered 03:35 by the user: results/queue2.sh = K4 cal (300) -> K4 sel (150) -> K1 cal rest (300) -> K2 cal (150), x {nrpt,rpt,rwm,ensemble,de} (+npe K=4), then gmm_ensemble; K4 done ~13-14 h, all ~16-18 h | analyse with benchmarks/xrr_analyze.py; non-blocking: gmm_tv_se for ens/de bootstraps walkers (do not report), GMM ensemble init nonfinite uncounted |
| K=4 XRR finding (3 Dec) | NRPT-RWM on K=4 cal (300 curves, 4x32, 8192 sweeps): round trips 0 (q10-q90), barrier ~15, R-hat median 1.65 (96% > 1.05), ESS ~7; K=1: rt 0.013, R-hat 1.001 | gradient screen queued |
| Gradient screen | worktree ../nrptorch_wt_gradscreen @ 2a70180 (codex: no BLOCKING), auto-starts after pid 866634: NRPT x {rwm, mala, hmc L=4}, gap param, 100 K=4 cal curves, 2048+2048 sweeps (thin 2), ~3 h | non-blocking: evals metadata says 128/sweep (actual 252 MALA, ~376 HMC); HMC tags lack L; npe+gap invalid |
| DE mixture (user, 3 Dec) | 50ae82f (codex clean): base step 1 w.p. 0.1 else 2.38/sqrt(2D); queued after the gradient screen in ../nrptorch_wt_demix: XRR K4 cal de_mix (300) + gmm_de_mix suite | old fixed-gamma DE runs kept as reference |
| Explorers MALA/HMC | done e0fdeec (codex r2: no BLOCKING); gap-skipping SLD bijection 80cfa68 (codex fixes applied) | explorer benchmark suite after the XRR queue (GPU) |
| Next (user-approved 3 Dec) | DE-MC baseline (bitwise vs panpe DEMove), then HMC/MALA explorer design (recompute gradients; compare NRPT(X) vs untempered X), then DE explorer; tempered SMC, dynesty NS on XRR, Pigeons.jl as further baselines | - |

## Benchmark headline (main suite: K=32 temps, B=16 ladders, 4096 warmup + 8192 sweeps, 3 seeds; medians)
Estimators: run.py docstring. ESS = min-over-coords rank-normalized bulk ESS of cold draws; w_err = |P_hat(minority mode) - P|.
- Unimodal Gaussians: untempered RWM with B*K = 512 chains wins ESS/s by 20-40x (NRPT spends 31/32 of
  evaluations off-target). Correlated Gaussian: RWM R-hat 2.0 (not converged at this budget) vs NRPT 1.02.
- Separated mixtures (D=2, 10): NRPT w_err 0.000-0.009, RPT 0.002-0.023, RWM 0.16-0.30 (trapped; with
  missed-mode init RWM reports ESS 128k and R-hat 1.004 while w_err = 0.30 -> ESS/R-hat alone mislead).
  NRPT vs RPT ESS/s: 6.2x (D=2), 2.9x (D=10); round-trip rate 0.128 vs 0.012 (D=2).
- Double well: all methods correct; NRPT ESS/s 4x RPT, ~0.8x RWM.
- Entropic mixture (narrow vs wide mode) and Neal funnel: ALL methods fail (w_err 0.39-0.50; funnel mean_err
  ~0.7): RWM local moves cannot handle these geometries; tempering does not fix the narrow mode.
- Cost: NRPT 2.0 ms/sweep vs RWM 0.67 ms at B*K=512 (eager launch overhead; M3 compile target).
- Throughput (RTX 3060): sweep time flat ~1.7-2.0 ms up to B*K=16384 on a cheap 16-D target (9.5e6 evals/s);
  MLP density (3.2M params) saturates ~1e6 evals/s at B*K ~ 4096. CPU wins at B*K <= 128 for cheap targets.
- Allocation (one seed, screen): ESS/s rises monotonically in both K (8..256) and B (4..64) on mix_sep_10,
  gauss_iso_16, funnel_10, because sweep cost is flat until the GPU saturates; round-trip rate saturates near
  K=128 (mix_sep_10: 0.031-0.033). The CPU heuristic K-1 ~ 2*Lambda (~11 for mix_sep_10) is far from the GPU
  optimum. Needs replication (3 seeds) before quoting.

## GMM headline (K=128 x B=16 vs 2048 RWM chains, 3 seeds; TV of component weights, exact)
- D<=8: NRPT best everywhere; from one mode D=8: NRPT 0.04-0.07, RPT 0.28-0.37, RWM 0.39-0.47.
- D=16, 32: all methods fail (TV 0.2-0.8); NRPT round trips ~0.002 (D=16), 0 (D=32).
- Untempered RWM from one mode: R-hat 1.00-1.03 while missing 3/4 or 7/8 components.

## XRR facts
- Likelihood equals layercount's float64 Parratt NS log-likelihood to 1e-9 (K=1,2,4).
- float32 Abeles: |dlogL| median ~1e-3, max 0.026 near the truth; float64 is 15x slower on the 3060.
- Batched stretch move bitwise equal to panpe torchemcee (E=1).
- Run with the layercount venv: PYTHONPATH=src ../layercount/.venv/bin/python benchmarks/xrr_run.py ...

## Known gaps (from review round 1, accepted for M1)
- Scalar oracle reuses path.components; float32 statistical accuracy untested;
  DEO > reversible round-trip test is single-seed; constituent kernels'
  invariance is tested only as whole sweeps.

## Open questions
- See spec section 15 (license, package API for constrained coordinates).
