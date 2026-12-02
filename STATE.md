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
| M0 scalar ref + vectorized exchange | done 2026-12-02 | - |
| M1 fixed-grid RWM NRPT, CPU/GPU, checkpoint | done 2026-12-02, 65 tests | codex round 3 on round-2 fixes |
| codex round 2 (2026-12-02) | A/C/D confirmed; 1 BLOCKING fixed (graph via draw_randomness, x0, betas, step); cpu:0 regression fixed; test gaps 3-6 closed | - |
| codex round 1 (2026-12-02) | 2 BLOCKING fixed (unchecked reference refresh; autograd graph across sweeps), non-blocking 3-8 fixed, 9 partly (full-covariance + 4th-moment invariance, log_target Gaussian route, quantiles) | log: reviews/ (untracked) |
| M2 schedule adaptation, step tuning | not started | needs go-ahead |

## Known gaps (from review round 1, accepted for M1)
- Scalar oracle reuses path.components; float32 statistical accuracy untested;
  DEO > reversible round-trip test is single-seed; constituent kernels'
  invariance is tested only as whole sweeps.

## Open questions
- See spec section 15 (license, package API for constrained coordinates).
