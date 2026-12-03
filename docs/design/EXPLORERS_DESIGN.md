# Gradient explorers for NRPT (MALA, fixed-length HMC) — design for approval

Date: 3 Dec 2026. Framing agreed with the user: the local kernel is a pluggable
component of NRPT, not a competitor. Every comparison holds the kernel fixed:
NRPT(X) vs untempered X (and reversible PT(X)), for X in {RWM, MALA, HMC, DE}.

## 1. Why

On the D = 16 / 32 Gaussian mixtures every method fails, and NRPT completes ~0.002 / 0
round trips per sweep. The idealized round-trip rate (spec section 6) assumes perfect local
mixing at every temperature; the shortfall is local exploration by diagonal-preconditioned
random-walk moves on anisotropic components. For product-form targets the optimal step size
shrinks as D^{-1/2} (RWM), D^{-1/3} (MALA) and D^{-1/4} (HMC), i.e. mixing costs O(D),
O(D^{1/3}) and O(D^{1/4}) steps (Roberts & Rosenthal 1998; Beskos et al. 2013). Gradient
kernels are therefore the direct test of that diagnosis.

## 2. Invariance requirement

Each slot k targets pi_k(x) ∝ q(x) exp(beta_k s(x)); its kernel must leave pi_k invariant.
Gradient of the tempered log density:

    grad ell_k(x) = grad log q(x) + beta_k * grad s(x)

At beta = 0 the reference is still refreshed exactly (no explorer runs there).

## 3. MALA (per slot, diagonal preconditioner M_k, step eps_k)

    y = x + (eps^2 / 2) M grad ell(x) + eps M^{1/2} z,   z ~ N(0, I)
    log a = ell(y) - ell(x) + log N(x; y + (eps^2/2) M grad ell(y), eps^2 M)
                            - log N(y; x + (eps^2/2) M grad ell(x), eps^2 M)

Full asymmetric Hastings ratio (spec 5.3). Target acceptance 0.574 (adaptation unchanged
otherwise: Robbins-Monro on log eps per slot, diagonal M from the warmup variance).

## 4. Fixed-length HMC (per slot)

Momentum p ~ N(0, H) with mass H = M^{-1} (inverse of the MALA/RWM proposal covariance
convention, spec 5.4); L leapfrog steps of size eps; accept with
min(1, exp(-H(y, p') + H(x, p))), H(x, p) = -ell(x) + p^T H^{-1} p / 2. Momentum is drawn
fresh every trajectory, so no momentum is swapped. All ladders and temperatures step in
lockstep, so L is the same for every row; it may be drawn per sweep from a fixed
distribution independent of the state (e.g. uniform on {L/2, ..., L}) to avoid
resonances. Target acceptance ~0.8; divergence = |Delta H| > 1000 or nonfinite energy,
counted and rejected. NUTS is out (does not batch in lockstep).

## 5. Gradients: recompute, do not cache (agreed)

The state keeps (log q, s) per slot as now; gradients are computed at the start of each
trajectory/step with one batched autograd call on the flattened (B*(K-1), D) rows:
`torch.autograd.grad(log_q.sum() + (beta * s).sum(), x)` is valid because rows are
independent (batch-separable targets, spec 3). One extra gradient per sweep vs caching;
no (B, K, D) gradient cache to permute under swaps. Caching is a later benchmark (spec 15).
The existing no-grad orchestration stays: only the explorer enables grad, locally, on a
detached copy of x, and returns detached tensors (no graph across sweeps; the M1 test
for graph retention is extended to the gradient explorers).

Hard constraints are removed by reparametrization, not handled as walls (user, 3 Dec 2026).
Box constraints: z = logit(u). The XRR adjacent-SLD contrast |rho_k - rho_{k+1}| >= D makes
the feasible set disconnected, so no continuous bijection onto R^n exists; the gap-skipping
bijection (benchmarks/xrr.py, sld_param="gap") maps w_{k+1} in (0,1) onto the two feasible
intervals laid end to end, with prior density prod_k L_k(rho_k) in w (its Jacobian) — exact,
no zero-density region, one jump of the likelihood where rho_{k+1} switches sides of rho_k.
Gradient kernels lose acceptance only for steps crossing that surface; crossings between
the sides are what swaps and exact reference refreshes provide (an explicit side-flip MH
move is a later option). Rejected alternatives: a soft penalty (changes the prior and breaks
the NPE comparison); reflective "billiards" HMC (curved boundaries in logit coordinates).
All methods in the gradient-explorer study use the same parametrization.

## 6. Cost accounting

One MALA step: 1 density + 1 gradient evaluation (the proposal's gradient is reused as
the next step's current gradient within a sweep; across sweeps it is recomputed, section 5).
One HMC trajectory: L gradient evaluations. Benchmarks report evaluations of each kind
and wall time; comparisons are at equal wall time and at equal gradient+density counts,
both stated.

## 7. Tests (before any benchmark)

1. Hastings ratio of MALA against an independent scalar implementation, fixed randomness.
2. HMC: leapfrog reversibility (forward L steps, flip momentum, back L steps returns to
   start to 1e-10 in float64); energy error O(eps^2) on a Gaussian.
3. Product-law invariance from exact tempered draws (the existing M1 test) with each
   explorer: means, full cross-covariance and mixed fourth moments within |z| < 5.
4. Untempered single-temperature correctness on a correlated Gaussian (analytic moments).
5. No autograd graph retained across sweeps; nonfinite gradients/energies counted.
6. Grouped (G > 1) paths: gradients use each row's own group target.
Mutation checks: drop the reverse proposal term (MALA) or one half-step (HMC) and confirm
tests 1-3 fail.

## 8. Benchmarks after the tests

GMM suite (D = 2...32) and the main multimodal targets: NRPT(RWM) vs NRPT(MALA) vs
NRPT(HMC), each against untempered and reversible-PT versions of the same kernel, equal
wall time; then XRR (gradients through the Parratt kernel via autograd, float64).

## 9. Then: DE as an NRPT explorer

Population of W walkers per (ladder, temperature) — the spec's walker axis
(B, K, W, D) — with DE proposals within a temperature; exchanges act on whole walker
populations or per walker index (to be designed separately).
