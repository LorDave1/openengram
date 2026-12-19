"""Network diffusion model (NDM) of tau spread on an open group-average connectome.

Model (Raj, Kuceyeski & Weiner 2012, Neuron 73:1204): regional tau x(t) obeys
    dx/dt = -beta * L x,   so   x(t) = expm(-beta * L * t) x0
where L is the (symmetric, normalised) graph Laplacian of the structural connectome
and x0 puts all tau in a seed region at t = 0.

What we test: if tau starts in the entorhinal cortex, does the order in which regions
"fill up" in the model match the Braak stages (I-VI) that neuropathologists see in
post-mortem brains? We compare against honest baselines:
  * every other region as the seed (is entorhinal special, or does any seed work?),
  * degree-preserving rewired connectomes (does the real wiring matter?),
  * a "hub" model with no diffusion at all (regions with more connections come first).

This is a research simulation on a healthy young-adult group connectome. It says
nothing about any individual person.

Usage:
    bash scripts/download_connectome.sh
    python modules/tau_spread_simulation/src/ndm.py [--plot]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "connectome" / "enigma_hcp"
OUT = ROOT / "results" / "tau_spread"

# Braak stage per Desikan-Killiany region, following the tau-PET "Braak ROI" grouping of
# Schöll et al. 2016 (Neuron 89:971) / Cho et al. 2016 (Ann Neurol 80:247).
# Stages I and II are both medial temporal (entorhinal, hippocampus) and are merged, as in
# most tau-PET work. Other subcortical nuclei have no Braak stage and are left out of the score
# (they still take part in the diffusion).
BRAAK = {
    "entorhinal": 1, "hippo": 1,
    "parahippocampal": 3, "fusiform": 3, "lingual": 3, "amyg": 3,
    "middletemporal": 4, "caudalanteriorcingulate": 4, "rostralanteriorcingulate": 4,
    "posteriorcingulate": 4, "isthmuscingulate": 4, "insula": 4, "inferiortemporal": 4,
    "temporalpole": 4,
    "superiorfrontal": 5, "lateralorbitofrontal": 5, "medialorbitofrontal": 5,
    "frontalpole": 5, "caudalmiddlefrontal": 5, "rostralmiddlefrontal": 5,
    "parsopercularis": 5, "parsorbitalis": 5, "parstriangularis": 5, "lateraloccipital": 5,
    "supramarginal": 5, "inferiorparietal": 5, "superiortemporal": 5, "superiorparietal": 5,
    "precuneus": 5, "bankssts": 5, "transversetemporal": 5,
    "pericalcarine": 6, "postcentral": 6, "cuneus": 6, "precentral": 6, "paracentral": 6,
}


def base_name(label: str) -> str:
    """'L_entorhinal' -> 'entorhinal', 'Lhippo' -> 'hippo'."""
    if label[:2] in ("L_", "R_"):
        return label[2:]
    return label[1:]


def load():
    A = np.loadtxt(DATA / "strucMatrix_with_sctx.csv", delimiter=",")
    labels = (DATA / "strucLabels_with_sctx.csv").read_text().strip().split(",")
    assert A.shape == (len(labels), len(labels))
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    return A, labels


def laplacian(A):
    d = A.sum(1)
    d[d == 0] = 1
    Dm = np.diag(d ** -0.5)
    return np.eye(len(A)) - Dm @ A @ Dm


class NDM:
    """Fast x(t) via the eigendecomposition of L (L is symmetric)."""

    def __init__(self, A):
        self.w, self.V = eigh(laplacian(A))

    def run(self, x0, times):
        c = self.V.T @ x0
        return (self.V * np.exp(-np.outer(times, self.w))[:, None, :]) @ c  # (T, N)


def arrival_times(X, times, frac):
    """First time each region reaches `frac` of its own maximum over the run."""
    thr = frac * X.max(0)
    reached = X >= thr
    idx = np.where(reached.any(0), reached.argmax(0), len(times) - 1)
    return times[idx]


def braak_score(arrival, stages, mask):
    """Spearman rho between model arrival order and Braak stage (higher = better match)."""
    rho, _ = spearmanr(arrival[mask], stages[mask])
    return float(rho)


def seed_vector(labels, names):
    x0 = np.zeros(len(labels))
    for i, l in enumerate(labels):
        if base_name(l) in names:
            x0[i] = 1.0
    return x0 / x0.sum()


def rewire(A, rng, n_swaps_per_edge=10):
    """Degree-preserving edge swap (Maslov-Sneppen) keeping the weight attached to each edge."""
    A = A.copy()
    iu = np.transpose(np.nonzero(np.triu(A, 1)))
    edges = [tuple(e) for e in iu]
    edge_set = set(edges)
    n = len(edges)
    for _ in range(n_swaps_per_edge * n):
        i, j = rng.integers(n, size=2)
        if i == j:
            continue
        (a, b), (c, d) = edges[i], edges[j]
        if rng.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4:
            continue
        e1, e2 = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if e1 in edge_set or e2 in edge_set:
            continue
        w1, w2 = A[a, b], A[c, d]
        A[a, b] = A[b, a] = 0
        A[c, d] = A[d, c] = 0
        A[e1] = A[e1[::-1]] = w1
        A[e2] = A[e2[::-1]] = w2
        edge_set -= {tuple(sorted((a, b))), tuple(sorted((c, d)))}
        edge_set |= {e1, e2}
        edges[i], edges[j] = e1, e2
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.5, help="arrival threshold, fraction of regional max")
    ap.add_argument("--n-rewire", type=int, default=200)
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    A, labels = load()
    stages = np.array([BRAAK.get(base_name(l), 0) for l in labels])
    mask = stages > 0
    times = np.linspace(0, 40, 801)

    model = NDM(A)
    x0 = seed_vector(labels, {"entorhinal"})
    X = model.run(x0, times)
    arr = arrival_times(X, times, args.frac)
    rho_ec = braak_score(arr, stages, mask)

    # Robustness to the arrival threshold.
    thr_sweep = {f: braak_score(arrival_times(X, times, f), stages, mask) for f in (0.2, 0.3, 0.5, 0.7)}

    # Baseline 1: every region (bilateral pair) as the seed.
    names = sorted({base_name(l) for l in labels})
    seed_scores = {}
    for nm in names:
        Xs = model.run(seed_vector(labels, {nm}), times)
        seed_scores[nm] = braak_score(arrival_times(Xs, times, args.frac), stages, mask)
    ranked = sorted(seed_scores.items(), key=lambda kv: -kv[1])
    ec_rank = [k for k, _ in ranked].index("entorhinal") + 1

    # Baseline 2: degree-preserving rewired connectomes, same entorhinal seed.
    rng = np.random.default_rng(args.seed)
    null = []
    for _ in range(args.n_rewire):
        Xr = NDM(rewire(A, rng)).run(x0, times)
        null.append(braak_score(arrival_times(Xr, times, args.frac), stages, mask))
    null = np.array(null)
    p_rewire = float((1 + np.sum(null >= rho_ec)) / (1 + len(null)))

    # Baseline 3: no diffusion, just "well-connected regions first" (high strength -> early).
    strength = A.sum(1)
    rho_hub = braak_score(-strength, stages, mask)

    # Per-stage mean arrival time (entorhinal seed).
    per_stage = {int(s): float(np.mean(arr[stages == s])) for s in sorted(set(stages[mask]))}

    res = {
        "connectome": "ENIGMA Toolbox HCP group-average structural connectivity, Desikan-Killiany 68 cortical + 14 subcortical (BSD-3)",
        "model": "Network diffusion model, x(t)=expm(-L t) x0, normalised Laplacian",
        "seed": "bilateral entorhinal cortex",
        "arrival_threshold_frac": args.frac,
        "n_regions_scored": int(mask.sum()),
        "spearman_rho_entorhinal_seed": rho_ec,
        "spearman_rho_by_threshold": thr_sweep,
        "mean_arrival_time_by_braak_stage": per_stage,
        "seed_sweep": {
            "entorhinal_rank": ec_rank,
            "n_seeds": len(names),
            "top5": ranked[:5],
            "median_rho_all_seeds": float(np.median(list(seed_scores.values()))),
        },
        "rewired_null": {
            "n": len(null),
            "mean_rho": float(null.mean()),
            "p95_rho": float(np.percentile(null, 95)),
            "p_value": p_rewire,
        },
        "hub_only_baseline_rho": rho_hub,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ndm_braak.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    if args.plot:
        plot(X, times, labels, stages, null, rho_ec, seed_scores)


def plot(X, times, labels, stages, null, rho_ec, seed_scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {1: "#7b3294", 3: "#c2a5cf", 4: "#5aae61", 5: "#1b7837", 6: "#e08214"}
    names = {1: "Braak I-II", 3: "III", 4: "IV", 5: "V", 6: "VI"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for s in sorted(colors):
        m = stages == s
        Xn = X[:, m] / X[:, m].max(0)
        ax[0].plot(times, Xn.mean(1), color=colors[s], lw=2.5, label=names[s])
    ax[0].set(xlabel="model time (arbitrary units)", ylabel="tau, fraction of regional max",
              title="Entorhinal seed: mean curve per Braak stage", xlim=(0, 15))
    ax[0].legend(frameon=False)

    ax[1].hist(null, bins=30, color="#bbbbbb")
    ax[1].axvline(rho_ec, color="#7b3294", lw=2.5, label=f"real connectome rho={rho_ec:.2f}")
    ax[1].set(xlabel="Spearman rho with Braak stage", ylabel="count",
              title="Real wiring vs rewired connectomes")
    ax[1].legend(frameon=False)

    items = sorted(seed_scores.items(), key=lambda kv: kv[1])
    ax[2].barh(range(len(items)), [v for _, v in items],
               color=["#7b3294" if k == "entorhinal" else "#bbbbbb" for k, _ in items])
    ax[2].set_yticks(range(len(items)), [k for k, _ in items], fontsize=6)
    ax[2].set(xlabel="Spearman rho with Braak stage", title="Which seed region fits Braak best?")
    fig.tight_layout()
    fig.savefig(OUT / "ndm_braak.png", dpi=110)


if __name__ == "__main__":
    main()
