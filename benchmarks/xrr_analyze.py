"""Analysis of XRR runs (docs/XRR_BENCHMARK_DESIGN.md sections 4-5).

    PYTHONPATH=src ../layercount/.venv/bin/python benchmarks/xrr_analyze.py results/xrr

(A) Calibration, per run (method, K, curve set "cal"):
    PIT_{c,j} = mean_s 1[z_{c,j}^(s) < z*_{c,j}]   over the retained draws s of curve c
    KS_j = sup |F_PIT_j - U(0,1)| over curves. The PIT is a Monte Carlo estimate from
    dependent draws, so its null is not U(0,1): under an exact posterior,
        PIT_hat_c ~ Binomial(n_cj, U_c) / n_cj,   U_c ~ U(0,1),
    with n_cj = ESS of the indicator series 1[z < z*_cj] (multi-chain, split; NPE: the
    sample count). p_j = Monte Carlo p-value of KS_j under that null (2000 replicates).
    An approximation: it assumes the indicator ESS is estimated well. Also central 50 % /
    90 % interval coverage (binomial SE) and contraction_j = median_c sd_post / sd_prior.
(B) Missed solutions: profile distance dist(a, b) = mean over the 1 A grid z in [-100, 560] A
    of |rho_a(z) - rho_b(z)| (1e-6 A^-2), layercount's convention. For candidate solution a and a
    method's draws: nn(a) = min_s dist(a, draw_s) over 1024 retained draws per curve.
    tau_c (per curve and method) = 99th percentile of the half-split nearest-neighbour distances
    of the method's own draws (512 vs 512); a candidate is uncovered if nn(a) > tau_c.
    Candidates: z* (all sets); on "sel" also NPE samples and brute-force fits within
    chi2_{0.95,13} of the best chi2 known for the curve (any method).
Best chi2 per method per curve: min over every state visited in production (tracked during
sampling, not from retained draws; NRPT/RPT cold slot = posterior chain), recomputed in float64.
best_known = min over all methods (incl. NRPT/RPT replicas at every temperature) and, on "sel",
the stored NPE samples and brute-force fits. Reverse coverage (sel): MCMC draws within
chi2_{0.95,13} of best_known whose nearest NPE candidate is farther than the NPE's own
self-coverage threshold. Uncovered candidates are grouped into clusters greedily (radius tau_c).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import xrr as X  # noqa: E402

import fit_gpu as FG  # noqa: E402  (layercount)

N_COVER = 1024
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_runs(root: Path):
    runs = {}
    for js in sorted(root.glob("K*_*.json")):
        meta = json.loads(js.read_text())
        runs[js.stem] = (meta, np.load(js.with_suffix(".npz")))
    return runs


# ------------------------------------------------------------- calibration
def prior_sd(K, n=200_000):
    pr = X.XRRProblem(K, np.ones(2), np.ones((1, 2)), np.ones(1), device="cpu", dtype=torch.float64)
    z = pr.sample_reference(n, generator=torch.Generator().manual_seed(0), device="cpu", dtype=torch.float64)
    return z.std(0).numpy()


def _ks_stat(x):
    """KS distance to U(0,1) along the last axis."""
    x = np.sort(x, axis=-1)
    n = x.shape[-1]
    i = np.arange(1, n + 1)
    return np.maximum((i / n - x).max(-1), (x - (i - 1) / n).max(-1))


def indicator_ess(draws, z_true):
    """(G, C, S, NS) -> (G, NS) multi-chain ESS of 1[z < z*]; NaN where the indicator is constant."""
    from nrptorch import diagnostics as dg
    G, C, S, NS = draws.shape
    ind = (draws < z_true[:, None, None, :]).astype(np.float64)
    out = np.full((G, NS), np.nan)
    for g in range(G):
        for j in range(NS):
            x = ind[g, :, :, j].T  # (S, C)
            out[g, j] = dg.ess_mean(x) if C > 1 else dg.ess(x)
    return out


def calibration(draws, z_true, K, n_null=2000, seed=0):
    G, C, S, NS = draws.shape
    flat = draws.reshape(G, C * S, NS)
    pit = (flat < z_true[:, None, :]).mean(1)  # (G, NS)
    lo50, hi50 = np.quantile(flat, [0.25, 0.75], axis=1)
    lo90, hi90 = np.quantile(flat, [0.05, 0.95], axis=1)
    cov50 = ((z_true >= lo50) & (z_true <= hi50)).mean(0)
    cov90 = ((z_true >= lo90) & (z_true <= hi90)).mean(0)
    ess = np.full((G, NS), float(C * S)) if C == 1 else indicator_ess(draws, z_true)
    # constant indicator (PIT exactly 0 or 1): ESS undefined. Borrow the median finite ESS of
    # that coordinate (an assumption, reported as frac_ess_borrowed); if no curve has a finite
    # ESS for a coordinate, use the draw count (most sensitive null; reported).
    const = ~np.isfinite(ess)
    finite_any = np.isfinite(ess).any(0)
    med = np.array([np.median(ess[np.isfinite(ess[:, j]), j]) if finite_any[j] else float(C * S)
                    for j in range(NS)])
    ess = np.where(np.isfinite(ess), ess, med[None])
    n = np.clip(np.rint(ess), 1, C * S).astype(np.int64)  # (G, NS)
    rng = np.random.default_rng(seed)
    ks_obs = _ks_stat(pit.T)  # (NS,)
    p = np.empty(NS)
    for j in range(NS):
        U = rng.random((n_null, G))
        null = rng.binomial(n[:, j][None], U) / n[:, j][None]
        p[j] = (1 + (_ks_stat(null) >= ks_obs[j]).sum()) / (n_null + 1)
    contraction = np.median(flat.std(1) / prior_sd(K)[None], 0)
    return dict(ks_stat=ks_obs.tolist(), ks_p=p.tolist(), ks_p_min=float(p.min()),
                ks_stat_max=float(ks_obs.max()), n_bonferroni_fail=int((p < 0.05 / NS).sum()),
                ks_p_naive_min=float(min(stats.kstest(pit[:, j], "uniform").pvalue for j in range(NS))),
                indicator_ess_median=float(np.median(ess)), indicator_ess_p05=float(np.quantile(ess, 0.05)),
                frac_ess_borrowed=float(const.mean()), n_coords_all_constant=int((~finite_any).sum()),
                cov50=cov50.tolist(), cov90=cov90.tolist(),
                cov50_mean=float(cov50.mean()), cov90_mean=float(cov90.mean()),
                cov_se50=float(np.sqrt(0.25 / G)), cov_se90=float(np.sqrt(0.09 / G)),
                contraction_median=float(np.median(contraction)), contraction=contraction.tolist())


# ---------------------------------------------------------------- chi2 / profiles
def draw_chi2(pr, z, g):
    """float64-transform chi2 (float32 kernel) of draws z (n, NS) for curve g; inf if contrast-invalid."""
    zt = torch.as_tensor(z, device=pr.q.device)
    with torch.no_grad():
        c2 = pr.chi2(zt, torch.full((len(z),), g, device=pr.q.device))
        ok = torch.isfinite(pr.log_reference(zt))
    return torch.where(ok, c2, torch.full_like(c2, float("inf"))).cpu().numpy()


def profiles(z, K):
    u = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
    full = np.concatenate([u, np.full((len(u), X.P.dim(K) - X.n_struct(K)), 0.5)], 1)
    return torch.as_tensor(FG.profiles_np(full, K))


def nn_dist(a, b):
    """mean |delta rho| nearest-neighbour distance of each row of a to the rows of b."""
    if len(a) == 0 or len(b) == 0:
        return torch.full((len(a),), float("inf"))
    return (torch.cdist(a[None].double(), b[None].double(), p=1)[0] / a.shape[1]).min(1).values


def clusters(P, tau):
    """Greedy count of clusters among profiles P (radius tau)."""
    left = list(range(len(P)))
    n = 0
    while left:
        d = torch.cdist(P[left[0]][None, None].double(), P[left][None].double(), p=1)[0, 0] / P.shape[1]
        left = [k for k, dd in zip(left, d.tolist()) if dd > tau]
        n += 1
    return n


def coverage(draws, z_true, K, pr=None, cands=None, npe_prof=None, best_known=None, seed=0):
    """Per curve: tau_c (self-coverage), nn distance of z*, uncovered candidates and their
    clusters; with npe_prof, reverse coverage of qualifying draws by the NPE."""
    G, C, S, NS = draws.shape
    flat = draws.reshape(G, C * S, NS)
    rng = np.random.default_rng(seed)
    L95 = stats.chi2.ppf(0.95, NS)
    res = dict(tau=[], nn_true=[], uncovered_true=[], n_cand=[], n_uncovered=[], n_unc_clusters=[],
               nn_cand_max=[], n_qual=[], n_qual_unc_by_npe=[])
    for g in range(G):
        sel = rng.choice(C * S, size=min(N_COVER, C * S), replace=False)
        zs = flat[g, sel]
        P_d = profiles(zs, K)
        h = len(sel) // 2
        tau = float(np.quantile(nn_dist(P_d[:h], P_d[h:]).numpy(), 0.99))
        nt = float(nn_dist(profiles(z_true[g:g + 1], K), P_d)[0])
        res["tau"].append(tau); res["nn_true"].append(nt); res["uncovered_true"].append(bool(nt > tau))
        if cands is not None:
            pc = cands[g]
            d = nn_dist(pc, P_d).numpy() if len(pc) else np.zeros(0)
            unc = d > tau
            res["n_cand"].append(len(pc)); res["n_uncovered"].append(int(unc.sum()))
            res["n_unc_clusters"].append(clusters(pc[torch.as_tensor(unc)], tau) if unc.any() else 0)
            res["nn_cand_max"].append(float(d.max()) if len(d) else 0.0)
        if npe_prof is not None and pr is not None:
            c2 = draw_chi2(pr, zs, g)
            qual = c2 <= best_known[g] + L95
            Pn = npe_prof[g]
            res["n_qual"].append(int(qual.sum()))
            if len(Pn) < 4:
                res["n_qual_unc_by_npe"].append(None)  # too few NPE solutions to set tau: unknown
            elif qual.any():
                hn = len(Pn) // 2
                perm = torch.randperm(len(Pn), generator=torch.Generator().manual_seed(g))
                tau_n = float(np.quantile(nn_dist(Pn[perm[:hn]], Pn[perm[hn:]]).numpy(), 0.99))
                dq = nn_dist(P_d[torch.as_tensor(qual)], Pn).numpy()
                res["n_qual_unc_by_npe"].append(int((dq > tau_n).sum()))
            else:
                res["n_qual_unc_by_npe"].append(0)
    return res


def selected_candidates(idx, best_known, K=4):
    """NPE samples and brute-force fits for the selected curves, within chi2_{0.95,13} of
    the best chi2 known for the curve. Returns list of (n, 661) profile tensors."""
    L95 = stats.chi2.ppf(0.95, X.n_struct(K))
    npe = np.load(X.LAYERCOUNT / "runs/npe_k4_11ea3df/npe/samples.npz", allow_pickle=True)
    npe_at = {int(i): j for j, i in enumerate(npe["idx"])}
    bf = {}
    for sh in sorted((X.LAYERCOUNT / "runs/npe_test/ident").glob("shard_*.npz")):
        d = np.load(sh, allow_pickle=True)
        for j, i in enumerate(d["idx"]):
            if int(d["K"][j]) == K:
                bf[int(i)] = (d["chi2"][j], d["prof"][j])
    out, npe_only = [], []
    for c, i in enumerate(idx):
        parts = []
        if int(i) in npe_at:
            j = npe_at[int(i)]
            keep = npe["chi2"][j] <= best_known[c] + L95
            parts.append(npe["prof"][j][keep])
            npe_only.append(torch.as_tensor(npe["prof"][j][keep]))
        else:
            npe_only.append(torch.zeros(0, FG.Z_GRID.size))
        if int(i) in bf:
            c2, pf = bf[int(i)]
            parts.append(pf[c2 <= best_known[c] + L95])
        out.append(torch.as_tensor(np.concatenate(parts)) if parts else torch.zeros(0, FG.Z_GRID.size))
    return out, npe_only


def external_best(idx):
    npe = np.load(X.LAYERCOUNT / "runs/npe_k4_11ea3df/npe/samples.npz", allow_pickle=True)
    npe_best = {int(i): float(b) for i, b in zip(npe["idx"], npe["best_chi2"])}
    bf_best = {}
    for sh in sorted((X.LAYERCOUNT / "runs/npe_test/ident").glob("shard_*.npz")):
        d = np.load(sh, allow_pickle=True)
        for j, i in enumerate(d["idx"]):
            if int(d["K"][j]) == 4 and len(d["chi2"][j]):
                bf_best[int(i)] = float(np.min(d["chi2"][j]))
    return np.array([min(npe_best.get(int(i), np.inf), bf_best.get(int(i), np.inf)) for i in idx])


def check_cohort(runs, tags):
    ref = runs[tags[0]][1]
    for t in tags[1:]:
        d = runs[t][1]
        for k in ("idx", "q", "y", "s", "z_true"):
            if d[k].shape != ref[k].shape or not np.array_equal(d[k], ref[k]):
                raise ValueError(f"run {t} differs from {tags[0]} in {k}: not the same curves")


def main(root):
    root = Path(root)
    runs = load_runs(root)
    report = {}
    by_set = {}
    for tag, (meta, d) in runs.items():
        by_set.setdefault((meta["K"], meta["set"], meta["n_curves"]), []).append(tag)
    for (K, cset, _n), tags in sorted(by_set.items()):
        check_cohort(runs, tags)
        d0 = runs[tags[0]][1]
        data = {k: d0[k] for k in ("q", "y", "s", "z_true", "idx")}
        pr = X.XRRProblem(K, data["q"], data["y"], data["s"], device=DEV, dtype=torch.float32)
        best_known = np.min(np.stack([runs[t][1]["best_chi2_any"] for t in tags]), 0)
        cands = npe_prof = None
        if cset == "sel":
            best_known = np.minimum(best_known, external_best(data["idx"]))
            cands, npe_prof = selected_candidates(data["idx"], best_known)
        for t in tags:
            meta, d = runs[t]
            draws = d["draws"]
            if draws.ndim == 3:  # legacy (G, S, NS)
                draws = draws[:, None]
            r = dict(meta=meta)
            if cset == "cal":
                r["calibration"] = calibration(draws, d["z_true"], K)
            cov = coverage(draws, d["z_true"], K, pr=pr if cset == "sel" else None, cands=cands,
                           npe_prof=npe_prof if (cset == "sel" and meta["method"] != "npe") else None,
                           best_known=best_known)
            r["per_curve"] = {k: v for k, v in cov.items() if len(v)}
            r["coverage"] = dict(
                frac_true_uncovered=float(np.mean(cov["uncovered_true"])),
                tau_median=float(np.median(cov["tau"])),
                nn_true_median=float(np.median(cov["nn_true"])))
            if cands is not None:
                r["coverage"].update(
                    frac_curves_with_uncovered=float(np.mean(np.array(cov["n_uncovered"]) > 0)),
                    total_uncovered_clusters=int(np.sum(cov["n_unc_clusters"])),
                    median_candidates=float(np.median(cov["n_cand"])))
            if cov["n_qual"]:
                known = [v for v in cov["n_qual_unc_by_npe"] if v is not None]
                r["coverage"].update(
                    frac_curves_mcmc_solution_missing_from_npe=float(np.mean(np.array(known) > 0)) if known else None,
                    n_curves_npe_coverage_unknown=int(sum(v is None for v in cov["n_qual_unc_by_npe"])))
            gap = d["best_chi2_cold"] - best_known
            r["chi2_gap"] = dict(median=float(np.median(gap)), frac_gt_2=float(np.mean(gap > 2.0)),
                                 frac_gt_10=float(np.mean(gap > 10.0)), max=float(np.max(gap)),
                                 note="production best visited posterior state minus best known (chi2 units)")
            fin = np.isfinite(d["rhat"])
            r["ess_bulk_median"] = float(np.nanmedian(d["ess_bulk"])) if fin.any() else None
            r["rhat_median"] = float(np.nanmedian(d["rhat"])) if fin.any() else None
            r["frac_rhat_gt_1.05"] = float(np.mean(d["rhat"] > 1.05)) if fin.any() else None
            report[t] = r
            print_row(t, r)
    (root / "analysis.json").write_text(json.dumps(report, indent=1, default=float))


def print_row(t, r):
    c = r.get("calibration", {})
    cv = r["coverage"]
    print(f"{t:32s} KSmax {c.get('ks_stat_max', float('nan')):.3f} pmin {c.get('ks_p_min', float('nan')):.1e} "
          f"bonf {c.get('n_bonferroni_fail', '-')} cov50 {c.get('cov50_mean', float('nan')):.3f} "
          f"cov90 {c.get('cov90_mean', float('nan')):.3f} contr {c.get('contraction_median', float('nan')):.2f} | "
          f"z* uncov {cv['frac_true_uncovered']:.3f} cand-uncov {cv.get('frac_curves_with_uncovered', float('nan')):.3f} | "
          f"chi2gap>2 {r['chi2_gap']['frac_gt_2']:.3f} | rhat>1.05 {r['frac_rhat_gt_1.05']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
