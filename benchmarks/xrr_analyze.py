"""Analysis of XRR runs (docs/XRR_BENCHMARK_DESIGN.md sections 4-5).

    PYTHONPATH=src ../layercount/.venv/bin/python benchmarks/xrr_analyze.py results/xrr

(A) Calibration, per run (method, K, curve set "cal"):
    PIT_{c,j} = mean_s 1[z_{c,j}^(s) < z*_{c,j}]   over the retained draws s of curve c
    KS_j = sup |F_PIT_j - U(0,1)| over curves, with its p-value; central 50 % / 90 % interval
    coverage (binomial SE); contraction_j = median_c sd_post / sd_prior (z coordinates).
(B) Missed solutions: profile distance dist(a, b) = mean over the 1 A grid z in [-100, 560] A
    of |rho_a(z) - rho_b(z)| (1e-6 A^-2), layercount's convention. For candidate solution a and a
    method's draws: nn(a) = min_s dist(a, draw_s) over 1024 retained draws per curve.
    tau_c (per curve and method) = 99th percentile of the half-split nearest-neighbour distances
    of the method's own draws (512 vs 512); a candidate is uncovered if nn(a) > tau_c.
    Candidates: z* (all sets); on "sel" also NPE samples and brute-force fits within
    chi2_{0.95,13} of the best chi2 known for the curve (any method).
Best chi2 per method per curve is min over its retained draws (float32 model, |dL| <~ 0.03).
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


def calibration(draws, z_true, K):
    G, S, NS = draws.shape
    pit = (draws < z_true[:, None, :]).mean(1)  # (G, NS)
    lo50, hi50 = np.quantile(draws, [0.25, 0.75], axis=1)
    lo90, hi90 = np.quantile(draws, [0.05, 0.95], axis=1)
    cov50 = ((z_true >= lo50) & (z_true <= hi50)).mean(0)
    cov90 = ((z_true >= lo90) & (z_true <= hi90)).mean(0)
    ks = [stats.kstest(pit[:, j], "uniform") for j in range(NS)]
    contraction = np.median(draws.std(1) / prior_sd(K)[None], 0)
    return dict(ks_stat=[k.statistic for k in ks], ks_p=[k.pvalue for k in ks],
                ks_p_min=float(min(k.pvalue for k in ks)), ks_stat_max=float(max(k.statistic for k in ks)),
                n_bonferroni_fail=int(sum(k.pvalue < 0.05 / NS for k in ks)),
                cov50=cov50.tolist(), cov90=cov90.tolist(),
                cov50_mean=float(cov50.mean()), cov90_mean=float(cov90.mean()),
                cov_se50=float(np.sqrt(0.25 / G)), cov_se90=float(np.sqrt(0.09 / G)),
                contraction_median=float(np.median(contraction)), contraction=contraction.tolist())


# ---------------------------------------------------------------- chi2 / profiles
def best_chi2(draws, data, K, chunk=65536):
    G, S, NS = draws.shape
    pr = X.XRRProblem(K, data["q"], data["y"], data["s"], device=DEV, dtype=torch.float32)
    z = torch.as_tensor(draws.reshape(-1, NS), device=DEV)
    grp = torch.arange(G, device=DEV).repeat_interleave(S)
    out = []
    with torch.no_grad():
        for i in range(0, z.shape[0], chunk):
            R = pr.curves(z[i:i + chunk])
            r = (pr.log_y[grp[i:i + chunk]] - torch.log(R)) / pr.s[grp[i:i + chunk], None]
            c2 = (r * r).sum(-1)
            c2 = torch.where(torch.isfinite(pr.log_reference(z[i:i + chunk])), c2, torch.full_like(c2, np.inf))
            out.append(c2.cpu())
    return torch.cat(out).view(G, S).min(1).values.numpy()


def profiles(z, K):
    u = 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))
    full = np.concatenate([u, np.full((len(u), X.P.dim(K) - X.n_struct(K)), 0.5)], 1)
    return torch.as_tensor(FG.profiles_np(full, K))


def nn_dist(a, b):
    """mean |delta rho| nearest-neighbour distance of each row of a to the rows of b."""
    if len(a) == 0 or len(b) == 0:
        return torch.full((len(a),), float("inf"))
    return (torch.cdist(a[None].double(), b[None].double(), p=1)[0] / a.shape[1]).min(1).values


def coverage(draws, z_true, K, cands=None, seed=0):
    """Per curve: tau_c (self-coverage), nn distance of z*, and uncovered candidates."""
    G, S, NS = draws.shape
    rng = np.random.default_rng(seed)
    res = dict(tau=[], nn_true=[], uncovered_true=[], n_cand=[], n_uncovered=[], nn_cand_max=[])
    for g in range(G):
        sel = rng.choice(S, size=min(N_COVER, S), replace=False)
        P_d = profiles(draws[g, sel], K)
        h = len(sel) // 2
        tau = float(np.quantile(nn_dist(P_d[:h], P_d[h:]).numpy(), 0.99))
        nt = float(nn_dist(profiles(z_true[g:g + 1], K), P_d)[0])
        res["tau"].append(tau); res["nn_true"].append(nt); res["uncovered_true"].append(nt > tau)
        if cands is not None:
            pc = cands[g]
            d = nn_dist(pc, P_d).numpy() if len(pc) else np.zeros(0)
            res["n_cand"].append(len(pc)); res["n_uncovered"].append(int((d > tau).sum()))
            res["nn_cand_max"].append(float(d.max()) if len(d) else 0.0)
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
    out, src = [], []
    for c, i in enumerate(idx):
        parts = []
        if int(i) in npe_at:
            j = npe_at[int(i)]
            keep = npe["chi2"][j] <= best_known[c] + L95
            parts.append(npe["prof"][j][keep])
        if int(i) in bf:
            c2, pf = bf[int(i)]
            parts.append(pf[c2 <= best_known[c] + L95])
        out.append(torch.as_tensor(np.concatenate(parts)) if parts else torch.zeros(0, FG.Z_GRID.size))
    return out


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


def main(root):
    root = Path(root)
    runs = load_runs(root)
    report = {}
    by_set = {}
    for tag, (meta, d) in runs.items():
        by_set.setdefault((meta["K"], meta["set"]), []).append(tag)
    for (K, cset), tags in sorted(by_set.items()):
        data = {k: runs[tags[0]][1][k] for k in ("q", "y", "s", "z_true", "idx")}
        c2 = {t: best_chi2(runs[t][1]["draws"], data, K) for t in tags}
        best_known = np.min(np.stack(list(c2.values())), 0)
        if cset == "sel":
            best_known = np.minimum(best_known, external_best(data["idx"]))
            cands = selected_candidates(data["idx"], best_known)
        else:
            cands = None
        for t in tags:
            meta, d = runs[t]
            r = dict(meta=meta)
            if cset == "cal":
                r["calibration"] = calibration(d["draws"], d["z_true"], K)
            cov = coverage(d["draws"], d["z_true"], K, cands)
            r["coverage"] = dict(
                frac_true_uncovered=float(np.mean(cov["uncovered_true"])),
                tau_median=float(np.median(cov["tau"])),
                nn_true_median=float(np.median(cov["nn_true"])))
            if cands is not None:
                r["coverage"].update(
                    frac_curves_with_uncovered=float(np.mean(np.array(cov["n_uncovered"]) > 0)),
                    median_candidates=float(np.median(cov["n_cand"])))
            gap = c2[t] - best_known
            r["chi2_gap"] = dict(median=float(np.median(gap)), frac_gt_2=float(np.mean(gap > 2.0)),
                                 frac_gt_10=float(np.mean(gap > 10.0)), max=float(np.max(gap)))
            r["ess_bulk_median"] = float(np.nanmedian(d["ess_bulk"])) if np.isfinite(d["ess_bulk"]).any() else None
            r["rhat_median"] = float(np.nanmedian(d["rhat"])) if np.isfinite(d["rhat"]).any() else None
            r["frac_rhat_gt_1.05"] = float(np.mean(d["rhat"] > 1.05)) if np.isfinite(d["rhat"]).any() else None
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
