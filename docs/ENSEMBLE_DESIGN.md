# Ensemble explorers and an untempered sampler — design for approval

Date: 3 Dec 2026. Context agreed with the user: torchmcee (StarostinV/torchmcee) is retired;
nrptorch is the only package. Its headline stays GPU NRPT. It absorbs (a) the ensemble moves
(emcee stretch, DE-MC) as explorers and (b) an untempered many-chain sampler that runs any
explorer at the target alone. No separate utility package: if a second consumer appears later,
the core (paths, explorers, diagnostics, state, RNG) is already modular enough to split out.

Nothing here changes NRPT's behaviour for the existing explorers (RWM, MALA, HMC): they must stay
bit-identical, and the existing 116 tests stay green unchanged.

## 1. Why

- Untempered: on unimodal targets untempered RWM beats NRPT by 20-40x in ESS/s (main suite).
  The library should offer that sampler with the same contracts (shapes, groups, adaptation,
  nonfinite policy, checkpoints, diagnostics), not leave it in `benchmarks/run.py`.
- Ensemble moves: gradient-free and affine-invariant (stretch). They are useful when gradients
  are unavailable, unreliable or expensive, and they are what emcee users expect. On XRR they
  failed (median R-hat 3.75 stretch, 4.98 DE), so they are offered as kernels, not as the
  recommended default, and the README says so.
- "DE as an NRPT explorer" (EXPLORERS_DESIGN section 9, STATE "not done") needs the same walker
  axis; designing it once covers both the untempered ensemble sampler and NRPT(DE).

## 2. The walker axis: ensembles are formed across ladders

Ensemble moves update a walker using other walkers that target the **same** distribution.
In NRPT that means the same slot (temperature) and the same group.

**Decision (recommended): an ensemble is a contiguous block of W ladders.** At slot k, the W
states of those ladders are the ensemble's walkers. New parameter `ensemble_size = W`, which
must divide B / G (an ensemble never spans two groups). No new state axis: the state stays
(B, K, D). Default `ensemble_size = None` means "not an ensemble explorer" and leaves everything
as now.

Why not a walker axis inside each ladder, state (B, K, W, D), as section 9 of the explorer
design sketched:
- Swapping whole populations between temperatures accepts with
  min(1, exp(dbeta * sum_w (s_i,w - s_{i+1},w))). Each term has negative mean, so the log
  ratio's mean grows like -W and swap acceptance decays exponentially in W (it is a swap of a
  W-fold product system).
- Swapping per walker index (walker w at slot i with walker w at slot i+1) is exactly the
  across-ladders design with B*W ladders. So the extra axis buys nothing.

Validity: each sweep's ensemble move at slot k leaves prod_{walkers} pi_k invariant (the
red-blue half-updates hold the complementary half fixed). Exchanges act within a ladder and leave
prod_k pi_k invariant. The joint product over all ladders and slots is therefore invariant, as
now. Slot 0 is still refreshed exactly; no explorer runs there.

Consequence that must be documented: **ladders inside an ensemble are no longer independent.**
R-hat and ESS are computed across independent units. For ensemble explorers, `SampleResult`
and the README use the ensemble (not the ladder) as the independent unit: R-hat across
ensembles of ensemble-mean traces, and a warning when fewer than 4 ensembles exist. This is the
standard emcee caveat (walker autocorrelation is not chain independence).

Sizing: each half must span the space, so W >= 2D, as emcee enforces. NRPT with an ensemble
explorer at D = 8 and W = 16 therefore needs B >= 64 ladders for 4 independent ensembles. This
cost is stated in the docstring and checked (`W < 2D` raises, like emcee).

## 3. Explorer protocol change (additive)

Current: `draw(N, D, generator, device, dtype)` and
`kernel(path, x, log_q, score, beta, step, precond_diag, rand, group)` on flat rows
(N = B * (K-1)), ordered ladder-major.

Ensemble explorers set the class attribute `ensemble = True`. For them, the sampler passes one
extra keyword, `layout = (E, W, S)` (E ensembles, W walkers, S explored slots), and promises the
flat row order ladder-major as now. Inside, the kernel reshapes
x.view(E, W, S, D).transpose(1, 2) to (E*S, W, D): one ensemble per (ensemble, slot) pair, all
walkers sharing that slot's beta. `draw` receives the same layout. Explorers without the
attribute are called exactly as today (bit-identical guarantee).

Kernels, generalized from `benchmarks/ensemble.py` (which is bitwise-checked against panpe's
torchemcee for E = 1):
- `StretchMove(a=2.0)`: y = c - (c - x) Z, accept iff (D-1) log Z + ell_k(y) - ell_k(x) > log V,
  with ell_k = log q + beta_k s, the tempered density of that slot.
- `DEMove(gamma0=None, sigma=1e-5, adapt=True)`: y = x + gamma (c_b - c_a),
  gamma = step * gamma0 * (1 + sigma n), gamma0 = 2.38 / sqrt(2D) by default. Symmetric proposal.
  The ter Braak (2006) mode jump is `DEMove(gamma0=1.0, adapt=False)` inside a `Mixture`
  (section 3a); the benchmark's built-in `p_jump` becomes that mixture.

One kernel call = two half-updates = one density evaluation per walker, the same cost as one
RWM step. Nonfinite proposals: rejected and counted, as for every explorer.

Adaptation:
- Every explorer gets `adapt: bool = True` and an optional `target_accept` override. With
  `adapt=False` its step size stays at its initial value through warmup.
- Stretch: `a` fixed (literature default 2); no step size, no preconditioner (affine-invariant).
  The stored step_size and precond_diag are ignored and documented as unused.
- DE: the slot's `step_size` multiplies gamma0 and is tuned by the existing Robbins-Monro rule
  toward `target_accept = 0.234` unless `adapt=False`. Rationale: fixed gamma gave 0.1% acceptance
  on XRR. Frozen after warmup, so sampling stays exactly invariant. Preconditioner unused (DE
  differences already carry the scale).

## 3a. Mixing local kernels, each with its own tuning

User's typical setup (3 Dec 2026): two DE moves, a fixed gamma0 = 1 move for jumps between modes
plus a tuned small-step move. General request: mix any local kernels, each tuned separately.

```python
Mixture([(DEMove(gamma0=1.0, adapt=False), 0.1),     # mode jumps, never tuned
         (DEMove(), 0.9)])                           # tuned toward 0.234
Mixture([(RandomWalkMH(), 0.5), (HMC(n_leapfrog=8), 0.5)])
Cycle([DEMove(), HMC()])                             # apply in order on every call
```

Validity: each component leaves every slot's pi_k invariant, so (a) a mixture whose component
choice is random and independent of the state, and (b) a fixed-order composition, are invariant
too. Both hold at every temperature, and inside `Untempered`.

Selection unit for `Mixture`: one component draw per row (per ensemble if any component is an
ensemble kernel, so all walkers of an ensemble use the same move in that call, as the
benchmark's per-ensemble jump does). Each component runs once on the subset of units that chose
it; every component's randomness is drawn at full size so RNG consumption does not depend on the
choices (reproducible, checkpoint-exact). Option `select="call"`: one draw for the whole batch
per call (static shapes; for `torch.compile` later).

Tuning: each component m has its own step size per slot (and per group); the preconditioner is
shared (it estimates the target's scale from draws, not a property of a move). State gets an
optional field `component_step_size` (M, K) or (M, G, K), used only with `Mixture`/`Cycle`;
single explorers keep `step_size` as now (bit-identical). Robbins-Monro updates component m at
slot k from that sweep's acceptance over the units that used m; no update when m was not
chosen. Diagnostics gain per-component local attempts/accepts (M, K), so the summary reports each
move's acceptance per temperature. Checkpoint version bumps; explorer config records the
components, weights and adapt flags; existing checkpoints load unchanged.

## 4. Untempered sampler: `Untempered`

```python
Untempered(path, explorer, n_chains=C, n_groups=G, ensemble_size=None, n_local_steps=1,
       nonfinite="count", device=..., dtype=..., seed=0)
state = sampler.initialize()                     # reference draws (prior) or explicit x0 (C, D)
state, info = sampler.warmup(state, n_sweeps, adapt_local=True)
result = sampler.sample(state, n_sweeps, thin=1)  # result.samples: (S, C, D)
```

- Target = the path at beta = 1: ell = log q + s. Every existing explorer runs unchanged on
  flat rows with beta = 1. With an ensemble explorer, rows are grouped by `ensemble_size`.
- Groups: as in NRPT (G targets, C/G chains each, own step size and preconditioner per group).
- Adaptation: the existing step-size and preconditioner rules (rounds, Robbins-Monro, Stan-style
  shrinkage) applied to the one slot; no schedule. Implemented by reusing `adaptation.py`
  functions, not copying them.
- Same RNG streams, thinning keyed on the global sweep index, checkpoint/restore with RNG state,
  nonfinite policy, `SampleResult`, diagnostics (local acceptance, nonfinite counts; no swap or
  round-trip fields).
- Not built by setting NRPT's ladder to K = 1: NRPT's beta_0 = 0 slot is the reference, and
  overloading it would complicate every NRPT invariant. A separate small driver that shares the
  explorers, adaptation and state helpers is cleaner.

This also replaces the hand-written baselines in `benchmarks/run.py` (`run_rwm`,
`run_ensemble_gmm`) with library calls. Benchmark records produced before the change remain valid
for their commit; new records state which code produced them.

Pyro / sbi: `PyroModelPath` is already a path, so `Untempered(PyroModelPath(model), HMC())` works
with no adapter changes. `NRPTPyro.run` gains `sampler="nrpt" | "untempered"` (default unchanged).
The sbi adapter (next design) targets the path interface and so gets both samplers for free.

## 5. Tests (before any benchmark)

1. Stretch and DE kernels, beta = 1, one ensemble: bitwise equal to `benchmarks/ensemble.py`
   from the same random numbers (which is itself bitwise equal to torchemcee).
2. Tempered kernels: an independent scalar loop implementation (extend `tests/scalar_reference.py`)
   reproduces the vectorized NRPT sweep with an ensemble explorer exactly, including the
   (E, W, S) reshaping and the grouped case.
3. Product-law invariance from exact tempered draws (existing M1 test) with stretch, DE and
   `Mixture` of DE(gamma0 = 1, fixed) and tuned DE, and `Mixture`/`Cycle` of RWM and HMC: means, full cross-covariance, mixed fourth moments, |z| < 5.
4. `Untempered`: correlated Gaussian, analytic moments, for RWM, MALA, HMC, stretch, DE; grouped
   targets use their own group's density; checkpoint split/resume reproduces an uninterrupted run
   bitwise.
5. Existing explorers: NRPT output bit-identical before and after the change (fixed seed, saved
   reference arrays).
6. Layout guards: W must divide B/G (and C/G); W < 2D raises; W odd raises; an ensemble never spans groups.
7. Diagnostics: for ensemble explorers, R-hat uses ensembles as units; a test where walkers in
   one ensemble are perfectly correlated must not report inflated ESS.

Mutation checks (each must make a test fail): drop the (D-1) log Z factor; let the updated half
use the half being updated as its complementary set; pair walkers across groups; use beta = 1
instead of beta_k inside the tempered ensemble kernel.

Process: this doc approved -> implementation -> codex review (high, by PID) -> fixes -> tests
green -> only then any benchmark, which gets its own short design (proposed below).

## 6. Benchmarks after the tests (proposal only; needs its own green light)

Fixed-kernel comparisons on the GMM suite (D = 2...16) and two-mode targets, equal density
evaluations per sweep: NRPT(DE) vs untempered DE vs NRPT(RWM), and NRPT(stretch) vs untempered
stretch; accuracy against the truth (mode-weight TV), plus ESS/s. Then the same four on the K = 4
XRR calibration set. One seed first (screen), three seeds only for contrasts that matter.

## 7. README after this lands

A "which sampler when" table drawn from the benchmarks: unimodal -> `Untempered` with MALA/HMC
(RWM without gradients); multimodal, D <= 8 -> NRPT; no gradients -> RWM or DE, ensemble moves
with the caveat above. One line noting that the torchmcee methods moved here.

## 8. Decisions and open questions

Decided by the user, 3 Dec 2026: sampler name `Untempered`; DE tuning per move, with mixtures of
separately tuned kernels (section 3a) as the general mechanism; ships in 0.2.0, not 0.1.0.

Also decided (user, 3 Dec 2026): ensembles are blocks of W ladders (section 2); `Mixture` picks a
move per row / per ensemble by default, with `select="call"` as an option. Design approved.
