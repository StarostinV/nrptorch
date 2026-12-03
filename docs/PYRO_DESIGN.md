# Pyro integration — design for approval

Date: 3 Dec 2026. User priority: Pyro first, then sbi (NLE/NRE potentials; NPE as reference).

## 1. Goal

`nrptorch.pyro.NRPTPyro(model, ...)`: sample the posterior of an ordinary Pyro model with
NRPT, the way `pyro.infer.MCMC(NUTS(model))` does, for models whose posterior is multimodal
(label switching, sign/permutation symmetries, mixtures, phase problems) where NUTS stays in
one mode. Optional dependency: `pip install nrptorch[pyro]` (pyro-ppl >= 1.9); the core
library never imports pyro.

## 2. The path: prior -> posterior in unconstrained space

NRPT needs a normalized reference it can sample exactly. A Bayesian model provides one —
the prior — and the path then needs only the log-likelihood (`GeometricPath(...,
log_likelihood=...)`, no cancellation):

    pi_beta(u) ∝ prior_U(u) * L(u)^beta,     u = unconstrained latent vector (flattened, D)

- Latent sites z_s with support S_s are mapped to R^{d_s} with Pyro's own
  `biject_to(S_s)` transforms (the ones NUTS uses), so explorers never see a boundary
  (the user's rule: constraints by reparametrization, not walls).
- log prior_U(u) = sum_s [ log p(z_s | parents) + log|det J_s(u_s)| ],  z_s = T_s(u_s).
  Hierarchical dependencies are handled by evaluating the model trace conditioned on all
  latents (`poutine.condition` + `poutine.trace`), never by assuming independence.
- log L(u) = sum of `log_prob` of observed sites under the same conditioned trace
  (respecting `poutine.scale` and masks).
- Exact reference draws: run the model forward with observed sites blocked (prior
  predictive of the latents), then map with T_s^{-1}.

Scope v1: continuous latent sites only. Discrete latents raise a clear error suggesting
marginalization in the model (or `config_enumerate`, which is v2: TraceEnum-style summation
inside the log-likelihood, batched).

## 3. Batching (the hard part)

NRPT evaluates N = B*K states per call. Pyro models are written for one parameter value.
Mechanism: wrap the model in an outer `pyro.plate("_nrpt", N, dim=-(max_plate_nesting+1))`
— exactly what `Trace_ELBO(vectorize_particles=True)` does — and condition each latent on
its (N, 1, ..., 1, *event) batch; per-state log densities are then the trace's site
log-probs summed over every dim except the particle dim. Requirements (Pyro's standard
vectorization contract): the model declares its plates, and `max_plate_nesting` is known
(user-supplied, or inferred by one trace like `infer_discrete`/`MCMC` do).

Fallback `vectorize=False`: a Python loop over states (correct for any model, slow; for
small N or non-vectorizable models). Safety check at construction: on 8 random prior draws
the vectorized and looped log prior and log-likelihood must agree to 1e-10 (float64) or
the constructor raises, naming the site that differs — this catches models that silently
broadcast wrongly.

## 4. RNG contract

`sample_reference` must draw from the `torch.Generator` the sampler supplies (reproducible,
resumable runs). Pyro samples from the global RNG, so the adapter draws a 63-bit seed from
the supplied generator and runs the prior inside `torch.random.fork_rng` seeded with it:
deterministic given the generator, global RNG state untouched.

## 5. API

    from nrptorch.pyro import NRPTPyro
    sampler = NRPTPyro(model, model_args=(data,), n_temperatures=32, n_ladders=8,
                       explorer="rwm" | "mala" | "hmc", device="cuda", dtype=torch.float64)
    res = sampler.run(warmup=2048, n_sweeps=4096)
    res.samples      # dict site -> (S, n_ladders, *site_shape), constrained space
    res.diagnostics  # round trips, barrier Lambda, ESS / R-hat per site, warnings
    res.to_arviz()   # optional, if arviz is installed (chains = ladders)

Gradient explorers (MALA/HMC) differentiate the same batched log densities with autograd.

## 6. Tests (before any example run)

1. Conjugate Normal-Normal model (analytic posterior): posterior mean/sd within MC error.
2. Constrained sites (HalfNormal scale, Dirichlet simplex, LKJ correlation): log prior_U equals
   an independent hand-written density + log-Jacobian; prior draws match the prior (KS).
3. Hierarchical model: vectorized == looped log densities (1e-10) on random states;
   a model with a broadcasting bug is rejected by the construction check.
4. RNG: same generator state -> identical reference draws; global RNG untouched.
5. Mutation checks: drop the Jacobian term, drop one observed site -> tests 1-2 fail.

## 7. Example for the README / examples/

A Pyro model NUTS gets wrong for a structural reason, with exact truth from symmetry:
a 2-component Gaussian mixture with unknown, unordered means (label switching). The exact
posterior is symmetric under swapping the component labels, so
P(mu_1 > mu_2) = 0.5 exactly, and the marginals of mu_1 and mu_2 are identical.
Report P(mu_1 > mu_2) and the marginal TV between mu_1 and mu_2 for NUTS (pyro.infer.MCMC)
and NRPT at equal wall time, several seeds, plus a figure of the two marginals. A second,
less artificial case (a model with a genuine non-symmetric multimodality, e.g. a sinusoid
frequency fit) once the first works.

## 8. Not in v1

Discrete enumeration, `pyro.infer.Predictive` integration beyond returning constrained
samples, AutoGuide-based (VI) references — the last is the Pyro analogue of "NPE as
reference" and belongs with the sbi work.
