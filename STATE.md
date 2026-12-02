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
| M0 scalar ref + vectorized exchange | done 2026-12-02, tests pass | codex review |
| M1 fixed-grid RWM NRPT, CPU/GPU, checkpoint | done 2026-12-02, 55 tests | codex review, then M2 |
| M2 schedule adaptation, step tuning | not started | needs go-ahead |

## Open questions
- See spec section 15 (license, package API for constrained coordinates).
