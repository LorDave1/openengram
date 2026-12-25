"""Why does network diffusion get the LATE Braak stages wrong, and can a richer model fix it?

Follow-up to `ndm.py` (PR #31). There, plain network diffusion seeded in entorhinal cortex
matched the Braak stages at Spearman rho 0.65 -- best of all 41 seeds, p = 0.005 against
degree-preserving rewired connectomes -- but put Braak stage VI (primary visual and motor
cortex) slightly *before* stage V, which is the wrong way round.

This script asks three questions, in the order that we think they should be asked:

1. **Is the V-vs-VI distinction even there to be found?** Published tau-PET "Braak ROI"
   definitions disagree about which Desikan-Killiany regions are stage V and which are VI
   (the cuneus alone moves between them), and most papers merge the two into "V/VI". We
   score the same model under three published conventions, and we ask whether stage V and
   stage VI regions differ *at all* in connectome topology or geometry, using a
   cross-validated classifier that is allowed to look at the answer. If that classifier is
   at chance, no connectivity-based model can separate them, and the honest result is to say
   so rather than to keep adding terms.

2. **Does a richer model fix it?** We add local production and clearance and a saturating
   (logistic) nonlinearity -- the FKPP model -- and sweep its parameters.

3. **Does regional selective vulnerability fix it?** We weight local production or carrying
   capacity by openly available regional maps: Allen Human Brain Atlas MAPT and APOE
   expression, the first principal component of Desikan-Killiany gene expression, the
   principal functional-connectivity gradients, and the fraction of each region that falls in
   a *primary* von Economo-Koskinas cortical type.

Honesty rules we hold ourselves to, as in PR #31:

* Every enriched model gets free parameters, so it can only look better. We therefore run the
  **same grid search** on 200 degree-preserving rewired connectomes, so the comparison is
  like with like, and we report the fitted parameters.
* A regional map that is hand-picked because we know primary cortex is spared is a *prior*,
  not a discovery. We mark those maps as such, and we test every map against 1000
  spatially-matched surrogate maps (a parcel-level spin test on the conte69 sphere), so that
  "it helped" has to mean more than "any smooth map would have helped".
* We report the V-vs-VI contrast separately from the overall correlation, so that an
  improvement in the early stages cannot be passed off as a fix for the late ones.

Research simulation on a healthy group-average connectome. Nothing here is calibrated to
years and nothing here applies to any individual person. See SAFETY.md.

Usage:
    bash scripts/download_connectome.sh
    bash scripts/download_regional_maps.sh
    python modules/tau_spread_simulation/src/late_stages.py [--plot]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.sparse.csgraph import shortest_path
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import maps as regional_maps  # noqa: E402
from ndm import BRAAK, base_name, laplacian, load, rewire  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "tau_spread"

# --------------------------------------------------------------------- Braak ROI conventions
#
# All three are *published* groupings of Desikan-Killiany regions into tau-PET Braak ROIs.
# They agree on the early stages and disagree about the V/VI boundary, which is precisely the
# boundary our model gets wrong.

BRAAK_CONVENTIONS: dict[str, dict] = {
    # What ndm.py / PR #31 used: the ADNI-Berkeley style stage-VI list, cuneus in VI.
    "adni_berkeley": {"stages": dict(BRAAK),
                      "note": "stage VI = pericalcarine, postcentral, cuneus, precentral, "
                              "paracentral (ADNI UC Berkeley style); used by PR #31"},
    # Therriault et al. 2022 (Nat Aging, 10.1038/s43587-022-00204-0) put the cuneus in stage V.
    "therriault2022": {"stages": {**BRAAK, "cuneus": 5},
                       "note": "stage VI = paracentral, postcentral, precentral, pericalcarine; "
                               "cuneus moved to stage V (Therriault et al. 2022)"},
    # Scholl et al. 2016 / Maass et al. 2017 / Baker et al. 2017: V and VI are one ROI.
    "merged_V_VI": {"stages": {k: (5 if v in (5, 6) else v) for k, v in BRAAK.items()},
                    "note": "stages V and VI merged into one ROI, as in Scholl et al. 2016, "
                            "Maass et al. 2017 and Baker et al. 2017"},
}


def stage_vector(labels: list[str], stages: dict[str, int]) -> np.ndarray:
    return np.array([stages.get(base_name(l), 0) for l in labels])


# ------------------------------------------------------------------------------- the models


def simulate(A, x0, times, alpha=0.0, gamma=0.0, growth=None, capacity=None, rho=1.0):
    """Integrate dx/dt = -rho L x + alpha*g_i*x*(1 - x/k_i) - gamma*x.

    alpha = 0 and gamma = 0 reduces this to the linear network diffusion model of ndm.py
    (up to the integrator), so M0 is a special case and not a separate code path.

    growth, capacity: per-region multipliers (default 1), used to put selective vulnerability
    into either the local production rate or the local carrying capacity.
    """
    L = laplacian(A)
    n = len(A)
    g = np.ones(n) if growth is None else growth
    k = np.ones(n) if capacity is None else capacity

    if alpha == 0.0 and gamma == 0.0:
        # Linear case: one matrix exponential per time point is faster and exact.
        X = np.empty((len(times), n))
        for i, t in enumerate(times):
            X[i] = expm(-rho * L * t) @ x0
        return X

    def rhs(_t, x):
        return -rho * (L @ x) + alpha * g * x * (1.0 - x / k) - gamma * x

    sol = solve_ivp(rhs, (times[0], times[-1]), x0, t_eval=times,
                    method="RK45", rtol=1e-6, atol=1e-9)
    if not sol.success:
        return None
    return sol.y.T


def arrival_times(X, times, frac=0.5):
    thr = frac * X.max(0)
    reached = X >= thr
    idx = np.where(reached.any(0), reached.argmax(0), len(times) - 1)
    return times[idx]


def rho_braak(arrival, stages, mask):
    r, _ = spearmanr(arrival[mask], stages[mask])
    return float(r)


def auc_later(arrival, stages, a, b):
    """P(a region of stage `b` arrives later than a region of stage `a`). 0.5 = chance."""
    xa, xb = arrival[stages == a], arrival[stages == b]
    if len(xa) == 0 or len(xb) == 0:
        return float("nan")
    u = mannwhitneyu(xb, xa, alternative="two-sided").statistic
    return float(u / (len(xa) * len(xb)))


def score(X, times, stages, mask, frac=0.5):
    arr = arrival_times(X, times, frac)
    return {
        "rho": rho_braak(arr, stages, mask),
        "auc_VI_after_V": auc_later(arr, stages, 5, 6),
        "mean_arrival_by_stage": {int(s): float(np.mean(arr[stages == s]))
                                  for s in sorted(set(stages[mask]))},
    }


# --------------------------------------------------------- 1. is V vs VI separable at all?


def topology_features(A, labels, seed_idx):
    """Everything a connectivity/geometry model could possibly use, per region."""
    n = len(A)
    W = np.where(A > 0, 1.0 / np.maximum(A, 1e-12), np.inf)
    np.fill_diagonal(W, 0)
    dist = shortest_path(W, directed=False)
    seed_dist = dist[seed_idx].min(0)

    Anorm = A / A.max()
    comm = expm(Anorm)
    seed_comm = np.log(comm[seed_idx].mean(0) + 1e-300)

    strength = A.sum(1)
    binA = (A > 0).astype(float)
    deg = binA.sum(1)
    tri = np.diag(binA @ binA @ binA)
    clust = np.where(deg > 1, tri / np.maximum(deg * (deg - 1), 1), 0.0)

    cent = regional_maps.region_centroids_anatomical()
    seed_xyz = np.mean([cent[labels[i]] for i in seed_idx if labels[i] in cent], axis=0)
    euclid = np.array([np.linalg.norm(cent[l] - seed_xyz) if l in cent else np.nan
                       for l in labels])

    F = np.column_stack([np.log(strength + 1e-12), seed_dist, seed_comm, clust, euclid])
    names = ["log_strength", "shortest_path_from_seed", "log_communicability_from_seed",
             "clustering", "euclidean_from_seed"]
    return F, names


def loo_auc(F, y, rng, n_perm=1000):
    """Leave-one-out AUC of a ridge-regularised linear classifier, plus a permutation p.

    This is deliberately generous: the classifier is fitted on the true labels, so it is an
    upper bound on what any connectivity/geometry model could achieve, not a model we believe.
    """
    def fit_predict(F, y):
        pred = np.empty(len(y))
        for i in range(len(y)):
            tr = np.ones(len(y), bool)
            tr[i] = False
            Xtr = F[tr]
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd[sd == 0] = 1
            Z = np.column_stack([np.ones(tr.sum()), (Xtr - mu) / sd])
            lam = 1.0
            R = lam * np.eye(Z.shape[1])
            R[0, 0] = 0
            beta = np.linalg.solve(Z.T @ Z + R, Z.T @ (y[tr] - y[tr].mean()))
            z = np.concatenate([[1.0], (F[i] - mu) / sd])
            pred[i] = z @ beta
        return pred

    def auc(pred, y):
        pos, neg = pred[y == 1], pred[y == 0]
        u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
        return float(u / (len(pos) * len(neg)))

    observed = auc(fit_predict(F, y), y)
    null = np.array([auc(fit_predict(F, yp), yp)
                     for yp in (rng.permutation(y) for _ in range(n_perm))])
    p = float((1 + np.sum(null >= observed)) / (1 + len(null)))
    return observed, float(null.mean()), float(np.percentile(null, 95)), p


# ------------------------------------------------------------------ parcel-level spin test


def spin_permutations(labels, n_spin, rng):
    """Váša-style parcel spin test: random rotations of the cortical region centroids.

    Rotations are applied to each hemisphere's centroids on the conte69 sphere (mirrored in x
    for the right hemisphere, so both hemispheres get the same rotation), and each region is
    re-assigned the map value of the nearest rotated region, without replacement.
    """
    cent = regional_maps.region_centroids()
    ctx = [i for i, l in enumerate(labels) if l in cent]
    hemis = {"L": [i for i in ctx if labels[i][0] == "L"],
             "R": [i for i in ctx if labels[i][0] == "R"]}
    coords = {h: np.array([cent[labels[i]] for i in idx]) for h, idx in hemis.items()}

    perms = []
    for _ in range(n_spin):
        Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1
        perm = np.arange(len(labels))
        for h, idx in hemis.items():
            Qh = Q.copy()
            if h == "R":  # mirror the rotation across the midline
                M = np.diag([-1.0, 1.0, 1.0])
                Qh = M @ Q @ M
            rot = coords[h] @ Qh.T
            cost = -(rot @ coords[h].T)  # negative cosine similarity
            assign = _greedy_assign(cost)
            for a, b in enumerate(assign):
                perm[idx[a]] = idx[b]
        perms.append(perm)
    return perms


def _greedy_assign(cost):
    """Cheap one-to-one assignment: repeatedly take the globally best remaining pair."""
    n = cost.shape[0]
    out = -np.ones(n, dtype=int)
    free_rows = set(range(n))
    free_cols = set(range(n))
    order = np.dstack(np.unravel_index(np.argsort(cost, axis=None), cost.shape))[0]
    for r, c in order:
        if r in free_rows and c in free_cols:
            out[r] = c
            free_rows.discard(r)
            free_cols.discard(c)
            if not free_rows:
                break
    return out


# --------------------------------------------------------------------------------- the run


def grid_search(A, x0, times, stages, mask, alphas, gammas, growth=None, capacity=None,
                fit_mask=None):
    """Pick alpha/gamma by maximising rho on `fit_mask` (default: all scored regions).

    `fit_mask` exists so that we can fit on the EARLY stages only and then look at the late
    stages as held-out data -- otherwise every number below is fitted on what it is scored on.
    """
    if fit_mask is None:
        fit_mask = mask
    best = None
    for a in alphas:
        for g in gammas:
            X = simulate(A, x0, times, alpha=a, gamma=g, growth=growth, capacity=capacity)
            if X is None:
                continue
            s = score(X, times, stages, mask)
            crit = rho_braak(arrival_times(X, times), stages, fit_mask)
            if best is None or crit > best["_crit"]:
                best = {**s, "alpha": float(a), "gamma": float(g), "_crit": float(crit)}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-rewire", type=int, default=200)
    ap.add_argument("--n-spin", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    A, labels = load()
    times = np.linspace(0, 40, 401)
    seed_idx = [i for i, l in enumerate(labels) if base_name(l) == "entorhinal"]
    x0 = np.zeros(len(labels))
    x0[seed_idx] = 1.0 / len(seed_idx)

    alphas = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    gammas = [0.0, 0.05, 0.1, 0.25, 0.5]
    ws = [-2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0]

    res: dict = {
        "what": "Late Braak stages in a network model of tau spread: diagnosis and richer models",
        "connectome": "ENIGMA Toolbox HCP group-average structural connectivity, "
                      "Desikan-Killiany 68 cortical + 14 subcortical (BSD-3)",
        "seed": "bilateral entorhinal cortex",
    }

    # ---- 1. Does the answer depend on which published Braak ROI convention we use?
    print("[1/4] Braak ROI conventions ...", flush=True)
    conv = {}
    X0 = simulate(A, x0, times)
    for name, c in BRAAK_CONVENTIONS.items():
        st = stage_vector(labels, c["stages"])
        m = st > 0
        s = score(X0, times, st, m)
        conv[name] = {**s, "note": c["note"], "n_scored": int(m.sum()),
                      "n_stage_V": int(np.sum(st == 5)), "n_stage_VI": int(np.sum(st == 6))}
        print(f"       {name:16s} rho={s['rho']:.3f} "
              f"auc(VI after V)={s['auc_VI_after_V']:.3f}", flush=True)
    res["braak_conventions_linear_ndm"] = conv

    # From here on, the PR #31 convention, so the numbers are comparable.
    stages = stage_vector(labels, BRAAK_CONVENTIONS["adni_berkeley"]["stages"])
    mask = stages > 0

    # ---- 2. Are stage V and stage VI separable from topology/geometry at all?
    print("[2/4] separability ceiling for stage V vs VI ...", flush=True)
    F, fnames = topology_features(A, labels, seed_idx)
    sel = np.isin(stages, (5, 6)) & np.isfinite(F).all(1)
    y = (stages[sel] == 6).astype(float)
    obs, nullmean, null95, p = loo_auc(F[sel], y, rng, n_perm=args.n_perm)
    per_feature = {}
    for j, nm in enumerate(fnames):
        r, pv = spearmanr(F[sel, j], y)
        per_feature[nm] = {"spearman_rho_with_stage_VI": float(r), "p": float(pv)}
    res["separability_V_vs_VI"] = {
        "question": "Can ANY function of connectome topology or geometry tell Braak stage V "
                    "regions from stage VI regions? This is fitted on the true labels, so it "
                    "is an upper bound on what a spreading model could reach, not a model.",
        "features": fnames,
        "n_stage_V": int(np.sum(y == 0)),
        "n_stage_VI": int(np.sum(y == 1)),
        "loo_auc": obs,
        "label_permutation_null_mean": nullmean,
        "label_permutation_null_p95": null95,
        "p_value": p,
        "per_feature": per_feature,
    }
    print(f"       LOO AUC={obs:.3f} (null {nullmean:.3f}, p={p:.3f})", flush=True)

    # ---- 3. Richer models: production, clearance, saturation, selective vulnerability.
    print("[3/4] model sweep ...", flush=True)
    models = {}
    models["M0_linear_diffusion"] = {**score(X0, times, stages, mask),
                                     "alpha": 0.0, "gamma": 0.0,
                                     "note": "plain network diffusion, as in PR #31"}
    m1 = grid_search(A, x0, times, stages, mask, [a for a in alphas if a > 0], [0.0])
    m1.pop("_crit", None)
    models["M1_fkpp"] = {**m1, "note": "diffusion + logistic local production (homogeneous)"}
    m2 = grid_search(A, x0, times, stages, mask, [a for a in alphas if a > 0],
                     [g for g in gammas if g > 0])
    m2.pop("_crit", None)
    models["M2_fkpp_clearance"] = {
        **m2, "note": "diffusion + logistic production + uniform clearance"}

    vmaps = regional_maps.all_vulnerability_maps(labels)
    PRIORS = {"economo_primary_fraction"}
    early = np.isin(stages, (1, 3, 4))
    vuln = {}
    for vname, z in vmaps.items():
        r_map = float(spearmanr(z[mask], stages[mask])[0])
        entry: dict = {
            "is_hand_picked_prior": vname in PRIORS,
            "spearman_rho_map_vs_braak_stage": r_map,
            # Baseline with no spreading at all: rank the regions by the map itself. A map
            # that already tracks Braak stage will raise rho on its own, so any enriched model
            # has to beat this, not just beat M0.
            "map_only_rho": abs(r_map),
            "map_only_auc_VI_after_V": max(auc_later(z, stages, 5, 6),
                                           auc_later(-z, stages, 5, 6)),
        }
        for target in ("growth", "capacity"):
            best = best_early = None
            for w in ws:
                kw = {target: np.exp(w * z)}
                b = grid_search(A, x0, times, stages, mask,
                                [a for a in alphas if a > 0], gammas, **kw)
                be = grid_search(A, x0, times, stages, mask,
                                 [a for a in alphas if a > 0], gammas, fit_mask=early, **kw)
                if b is None:
                    continue
                b["w"] = be["w"] = float(w)
                if best is None or b["rho"] > best["rho"]:
                    best = b
                if best_early is None or be["_crit"] > best_early["_crit"]:
                    best_early = be
            best.pop("_crit", None)
            entry[target] = best
            # Held out: parameters chosen on stages I-IV only, late-stage order then read off.
            entry[target + "_fit_on_early_stages_only"] = {
                "alpha": best_early["alpha"], "gamma": best_early["gamma"], "w": best_early["w"],
                "rho_early_stages_fitted": best_early.pop("_crit"),
                "rho_all_stages": best_early["rho"],
                "auc_VI_after_V_heldout": best_early["auc_VI_after_V"],
            }
            print(f"       {vname:26s} {target:9s} rho={best['rho']:.3f} "
                  f"auc={best['auc_VI_after_V']:.3f} w={best['w']:+.2f} | "
                  f"held-out auc={entry[target + '_fit_on_early_stages_only']['auc_VI_after_V_heldout']:.3f}",
                  flush=True)
        vuln[vname] = entry
    models["M3_vulnerability_weighted"] = vuln
    models["_multiple_comparisons"] = (
        f"{len(vmaps)} vulnerability maps x 2 coupling targets = {2 * len(vmaps)} model "
        f"families were searched, each over alpha, gamma and w. A Bonferroni threshold for "
        f"the spin tests below is 0.05/{2 * len(vmaps)} = {0.05 / (2 * len(vmaps)):.4f}."
    )
    res["models"] = models

    # How special are MAPT and APOE among the 12,668 stable genes? If thousands of genes track
    # Braak stage as well, naming one of them is not a finding.
    print("[3b/4] where MAPT and APOE sit among all stable genes ...", flush=True)
    genes, G = regional_maps.gene_table(labels)
    gm = mask & np.isfinite(G).all(1)
    rr = np.abs(np.array([spearmanr(G[gm, j], stages[gm])[0] for j in range(G.shape[1])]))
    res["gene_context"] = {
        "note": "absolute Spearman rho between each stable AHBA gene's regional expression and "
                "Braak stage, over the regions where both are defined. A gene picked out of "
                "12,668 needs this context before it means anything.",
        "n_genes": int(len(genes)),
        "n_regions": int(gm.sum()),
        "max_abs_rho": float(np.nanmax(rr)),
        "p95_abs_rho": float(np.nanpercentile(rr, 95)),
        "median_abs_rho": float(np.nanmedian(rr)),
    }
    for g in ("MAPT", "APOE"):
        j = genes.index(g)
        res["gene_context"][g] = {
            "abs_rho": float(rr[j]),
            "percentile_among_all_genes": float(100 * np.mean(rr <= rr[j])),
            "n_genes_with_larger_abs_rho": int(np.sum(rr > rr[j])),
        }
        print(f"       {g}: |rho|={rr[j]:.3f}, "
              f"{int(np.sum(rr > rr[j]))} of {len(genes)} genes do better", flush=True)

    # ---- 4. Nulls: the same search on rewired connectomes and on spun maps.
    print("[4/4] nulls ...", flush=True)
    rewired = []
    for i in range(args.n_rewire):
        Ar = rewire(A, rng)
        b = grid_search(Ar, x0, times, stages, mask, [a for a in alphas if a > 0], gammas)
        if b is not None:
            rewired.append(b["rho"])
        if (i + 1) % 25 == 0:
            print(f"       rewired {i + 1}/{args.n_rewire}", flush=True)
    rewired = np.array(rewired)
    best_fkpp = max(models["M1_fkpp"]["rho"], models["M2_fkpp_clearance"]["rho"])
    res["rewired_null_same_grid_search"] = {
        "n": int(len(rewired)),
        "mean_rho": float(rewired.mean()),
        "p95_rho": float(np.percentile(rewired, 95)),
        "p_value_vs_best_fkpp": float((1 + np.sum(rewired >= best_fkpp)) / (1 + len(rewired))),
        "note": "degree-preserving rewired connectomes, searched over the same alpha/gamma "
                "grid as the real connectome, so the comparison is like with like",
    }

    perms = spin_permutations(labels, args.n_spin, rng)
    spin = {}
    for vname, z in vmaps.items():
        best = vuln[vname]
        target = "growth" if best["growth"]["rho"] >= best["capacity"]["rho"] else "capacity"
        b = best[target]
        null = []
        for perm in perms:
            mult = np.exp(b["w"] * z[perm])
            X = simulate(A, x0, times, alpha=b["alpha"], gamma=b["gamma"], **{target: mult})
            if X is not None:
                null.append(score(X, times, stages, mask)["rho"])
        null = np.array(null)
        spin[vname] = {
            "target": target,
            "observed_rho": b["rho"],
            "n_spin": int(len(null)),
            "spun_mean_rho": float(null.mean()),
            "spun_p95_rho": float(np.percentile(null, 95)),
            "p_value": float((1 + np.sum(null >= b["rho"])) / (1 + len(null))),
        }
        print(f"       spin {vname:26s} p={spin[vname]['p_value']:.3f}", flush=True)
    res["spin_test_vulnerability_maps"] = {
        "note": "parcel-level spin test: the map is rotated on the conte69 sphere, keeping its "
                "spatial autocorrelation, and the model is re-run with the fitted parameters. "
                "A map that only beats a random reshuffle has shown nothing.",
        "maps": spin,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "late_stages.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    if args.plot:
        plot(A, x0, times, labels, stages, mask, vmaps, vuln, rewired, res)


def plot(A, x0, times, labels, stages, mask, vmaps, vuln, rewired, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 4, figsize=(19, 4.3))

    # (a) arrival time by stage, linear vs best enriched model.
    X0 = simulate(A, x0, times)
    best_name = max(vuln, key=lambda k: max(vuln[k]["growth"]["rho"], vuln[k]["capacity"]["rho"]))
    bt = "growth" if vuln[best_name]["growth"]["rho"] >= vuln[best_name]["capacity"]["rho"] \
        else "capacity"
    b = vuln[best_name][bt]
    Xb = simulate(A, x0, times, alpha=b["alpha"], gamma=b["gamma"],
                  **{bt: np.exp(b["w"] * vmaps[best_name])})
    he = vuln[best_name][bt + "_fit_on_early_stages_only"]
    Xh = simulate(A, x0, times, alpha=he["alpha"], gamma=he["gamma"],
                  **{bt: np.exp(he["w"] * vmaps[best_name])})
    names = {1: "I-II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
    for X, lab, mk in [(X0, "linear diffusion", "o"),
                       (Xb, f"{best_name}, fitted on all stages", "s"),
                       (Xh, f"{best_name}, fitted on stages I-IV only", "^")]:
        arr = arrival_times(X, times)
        xs = sorted(set(stages[mask]))
        ys = [np.mean(arr[stages == s]) / np.mean(arr[mask]) for s in xs]
        ax[0].plot(range(len(xs)), ys, mk + "-", lw=2, label=lab)
    ax[0].set_xticks(range(len(names)), [names[s] for s in sorted(names)])
    ax[0].set(xlabel="Braak stage", ylabel="mean arrival time (relative)",
              title="Does any model put stage VI last?")
    ax[0].legend(frameon=False, fontsize=7.5)

    # (b) stage V vs VI separability.
    sep = res["separability_V_vs_VI"]
    ax[1].bar([0, 1], [sep["loo_auc"], sep["label_permutation_null_mean"]],
              color=["#7b3294", "#bbbbbb"])
    ax[1].axhline(0.5, color="k", ls=":", lw=1)
    ax[1].set_xticks([0, 1], ["real labels", "shuffled"])
    ax[1].set(ylim=(0, 1), ylabel="leave-one-out AUC",
              title=f"Stage V vs VI from topology\n(p = {sep['p_value']:.3f})")

    # (c) rewired null with the same grid search.
    ax[2].hist(rewired, bins=30, color="#bbbbbb")
    for key, col in (("M1_fkpp", "#1b7837"), ("M2_fkpp_clearance", "#7b3294")):
        ax[2].axvline(res["models"][key]["rho"], color=col, lw=2.2, label=key)
    ax[2].set(xlabel="Spearman rho with Braak stage", ylabel="count",
              title="Real wiring vs rewired\n(same parameter search)")
    ax[2].legend(frameon=False, fontsize=8)

    # (d) what each enrichment bought, overall and for V vs VI.
    rows = [("M0 linear", res["models"]["M0_linear_diffusion"]),
            ("M1 FKPP", res["models"]["M1_fkpp"]),
            ("M2 +clearance", res["models"]["M2_fkpp_clearance"])]
    rows += [(f"M3 {k}", max((vuln[k]["growth"], vuln[k]["capacity"]), key=lambda d: d["rho"]))
             for k in vuln]
    held = [np.nan] * 3 + [
        max(vuln[k]["growth_fit_on_early_stages_only"],
            vuln[k]["capacity_fit_on_early_stages_only"],
            key=lambda d: d["rho_early_stages_fitted"])["auc_VI_after_V_heldout"]
        for k in vuln]
    yy = np.arange(len(rows))
    ax[3].barh(yy - 0.26, [r[1]["rho"] for r in rows], 0.26, color="#1b7837",
               label="rho, all stages (fitted)")
    ax[3].barh(yy, [r[1]["auc_VI_after_V"] for r in rows], 0.26, color="#e08214",
               label="AUC VI after V (fitted)")
    ax[3].barh(yy + 0.26, held, 0.26, color="#7b3294",
               label="AUC VI after V (held out)")
    ax[3].axvline(0.5, color="k", ls=":", lw=1)
    ax[3].set_yticks(yy, [r[0] for r in rows], fontsize=7)
    ax[3].set(xlabel="score", title="Overall fit vs the late-stage order")
    ax[3].legend(frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(OUT / "late_stages.png", dpi=110)


if __name__ == "__main__":
    main()
