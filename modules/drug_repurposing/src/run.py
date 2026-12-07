"""Rank approved drugs for Alzheimer's disease on Hetionet, and test whether the ranking is any good.

Steps
1. Hide every Alzheimer's drug edge (treats + palliates) so the methods cannot see the answer.
2. Network proximity (unsupervised): validated on all other diseases, then z-scores for AD.
3. Metapath model (supervised, Rephetio-style): 5-fold cross-validation grouped by disease,
   then a final model trained on all diseases except AD.
4. Benchmark the AD ranking: where do the 4 approved AD drugs land, and where do drugs that
   already FAILED in AD trials land?

Output: results/drug_repurposing/{summary.json, ad_ranking.csv, cv_per_disease.csv}
Usage:  python modules/drug_repurposing/src/run.py [--reps 1000]
Runtime: a few minutes on a laptop CPU, < 3 GB RAM.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import hetionet  # noqa: E402
import metapaths  # noqa: E402
from proximity import Proximity  # noqa: E402

ROOT = hetionet.ROOT
OUT = ROOT / "results" / "drug_repurposing"
BENCH = Path(__file__).resolve().parents[1] / "benchmark" / "ad_drugs.csv"
SEED = 0


def hide_disease_edges(g, disease_rows):
    """Remove treats + palliates edges of the given diseases."""
    for me in ("CtD", "CpD"):
        m = g.mats[me].tocoo()
        pairs = [(r, c) for r, c in zip(m.row, m.col) if c in set(disease_rows)]
        g = g.without_pairs(me, pairs)
    return g


def pct_rank(scores: np.ndarray) -> np.ndarray:
    """Rank 1 = best (highest score). NaN scores go last."""
    s = np.where(np.isnan(scores), -np.inf, scores)
    order = np.argsort(-s, kind="stable")
    rank = np.empty(len(s), dtype=int)
    rank[order] = np.arange(1, len(s) + 1)
    return rank


def fit(X, y):
    """Standardised L2 logistic regression, classes balanced."""
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000))
    return model.fit(X, y)


def drug_target_genes(g, d):
    """Genes that are targets of drugs known to treat disease column d."""
    drugs = g.mats["CtD"][:, d].nonzero()[0]
    return set(np.concatenate([g.mats["CbG"][c].indices for c in drugs])) if len(drugs) else set()


def strip_target_genes(g, diseases):
    """'Strict' graph: drop disease-gene links to genes targeted by that disease's own known drugs."""
    pairs = [(d, j) for d in diseases for j in set(g.mats["DaG"][d].indices) & drug_target_genes(g, d)]
    return g.without_pairs("DaG", pairs)


def proximity_validation(g, prox, ad_col, strict=False):
    rows = []
    ctd, dag = g.mats["CtD"], g.mats["DaG"]
    has_target = np.array([len(t) > 0 for t in prox.targets])
    for d, did in enumerate(g.nodes["D"]):
        if d == ad_col:
            continue
        pos = ctd[:, d].toarray().ravel() > 0
        genes = dag[d].indices
        if strict:
            genes = np.array(sorted(set(genes) - drug_target_genes(g, d)), dtype=int)
        if pos[has_target].sum() < 3 or len(genes) < 5:
            continue
        dc = prox.closest(genes)
        rows.append({"disease": g.names[did], "n_treats": int(pos[has_target].sum()),
                     "auroc": roc_auc_score(pos[has_target], -dc[has_target])})
    return pd.DataFrame(rows)


def metapath_cv(g, ad_col, n_folds=5, strict=False):
    n_c, n_d = len(g.nodes["C"]), len(g.nodes["D"])
    ctd, cpd = g.mats["CtD"].toarray() > 0, g.mats["CpD"].toarray() > 0
    diseases = np.array([d for d in range(n_d) if d != ad_col and ctd[:, d].any()])
    rng = np.random.default_rng(SEED)
    fold_of = dict(zip(rng.permutation(diseases), np.arange(len(diseases)) % n_folds))
    rows = []
    for k in range(n_folds):
        test = [d for d in diseases if fold_of[d] == k]
        train = [d for d in diseases if fold_of[d] != k]
        gf = strip_target_genes(g, test) if strict else g
        gf = hide_disease_edges(gf, test + [ad_col])
        X, names, _ = metapaths.design(metapaths.features(gf), gf)
        X = X.reshape(n_c, n_d, -1)
        tr_mask = ~cpd[:, train]
        Xtr = X[:, train][tr_mask]
        ytr = ctd[:, train][tr_mask]
        pop = names.index("log_n_indications")
        model = fit(Xtr, ytr)
        model_np = fit(np.delete(Xtr, pop, axis=1), ytr)
        for d in test:
            keep = ~cpd[:, d]
            y = ctd[keep, d]
            p = model.predict_proba(X[keep, d])[:, 1]
            rows.append({"disease": g.names[g.nodes["D"][d]], "fold": k, "n_treats": int(y.sum()),
                         "auroc_model": roc_auc_score(y, p),
                         "auroc_model_no_popularity": roc_auc_score(
                             y, model_np.predict_proba(np.delete(X[keep, d], pop, axis=1))[:, 1]),
                         "auroc_popularity_only": roc_auc_score(y, X[keep, d, pop])})
    return pd.DataFrame(rows)


def score_ad(g_hidden, prox_seed_graph, ad_col, reps):
    """Score every compound for AD with proximity z, metapath model (+/- popularity prior)."""
    n_c, n_d = len(g_hidden.nodes["C"]), len(g_hidden.nodes["D"])
    prox = Proximity(prox_seed_graph.mats["GiG"], g_hidden.mats["CbG"], seed=SEED)
    dc, z = prox.zscores(g_hidden.mats["DaG"][ad_col].indices, reps=reps)
    X, names, _ = metapaths.design(metapaths.features(g_hidden), g_hidden)
    X = X.reshape(n_c, n_d, -1)
    pop = names.index("log_n_indications")
    ctd = g_hidden.mats["CtD"].toarray() > 0
    cpd = g_hidden.mats["CpD"].toarray() > 0
    train = [d for d in range(n_d) if d != ad_col and ctd[:, d].any()]
    mask = ~cpd[:, train]
    Xtr, ytr = X[:, train][mask], ctd[:, train][mask]
    model = fit(Xtr, ytr)
    model_np = fit(np.delete(Xtr, pop, axis=1), ytr)
    out = {
        "n_targets_in_ppi": np.array([len(t) for t in prox.targets]),
        "proximity_dc": dc, "proximity_z": z,
        "model_score": model.predict_proba(X[:, ad_col])[:, 1],
        "model_no_pop_score": model_np.predict_proba(np.delete(X[:, ad_col], pop, axis=1))[:, 1],
        "n_known_indications": np.asarray(g_hidden.mats["CtD"].sum(1)).ravel().astype(int),
    }
    coefs = dict(zip(names, model[-1].coef_[0].round(3).tolist()))
    return out, coefs


def add_ranks(df, o, suffix=""):
    df[f"rank_model{suffix}"] = pct_rank(o["model_score"])
    df[f"rank_model_no_popularity{suffix}"] = pct_rank(o["model_no_pop_score"])
    df[f"rank_proximity{suffix}"] = pct_rank(-o["proximity_z"])
    df[f"rank_combined{suffix}"] = pct_rank(
        -(df[f"rank_model_no_popularity{suffix}"] + df[f"rank_proximity{suffix}"]).to_numpy().astype(float))


def ad_stats(df, col, n_c):
    r = df[col].to_numpy()
    appr = df.category.eq("approved_for_AD").to_numpy()
    failed = df.category.eq("failed_rct").to_numpy()
    return {"approved_AD_drug_ranks": dict(zip(df.name[appr], r[appr].tolist())),
            "auroc_approved_vs_all": round(roc_auc_score(appr, -r), 3),
            "failed_rct_median_percentile": round(float(np.median(r[failed]) / n_c * 100), 1),
            "failed_rct_in_top_10pct": int((r[failed] <= 0.1 * n_c).sum()),
            "failed_rct_n": int(failed.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000, help="random sets for proximity z-scores")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    g = hetionet.load()
    ad_col = g.index["D"][hetionet.AD]
    n_c = len(g.nodes["C"])
    ad_palliates = g.mats["CpD"][:, ad_col].toarray().ravel() > 0
    approved = g.mats["CtD"][:, ad_col].nonzero()[0]
    print(f"compounds={n_c} diseases={len(g.nodes['D'])} AD treats={len(approved)} palliates={ad_palliates.sum()}")

    g_hidden = hide_disease_edges(g, [ad_col])
    assert g_hidden.mats["CtD"][:, ad_col].nnz == 0 and g_hidden.mats["CpD"][:, ad_col].nnz == 0

    # Sensitivity: the curated AD gene list contains the targets of the approved AD drugs
    # (e.g. ACHE, BCHE, GRIN2B), partly *because* those drugs exist. Remove them and re-score.
    leaked = sorted(set(g.mats["DaG"][ad_col].indices) & drug_target_genes(g, ad_col))
    g_strict = hide_disease_edges(strip_target_genes(g, [ad_col]), [ad_col])
    leaked_names = [g.names[g.nodes["G"][j]] for j in leaked]
    print("AD genes that are targets of approved AD drugs (removed in strict setting):", leaked_names)

    # ---- 1. network proximity validated on other diseases
    prox = Proximity(g.mats["GiG"], g.mats["CbG"], seed=SEED)
    pv = proximity_validation(g, prox, ad_col)
    pv_s = proximity_validation(g, prox, ad_col, strict=True)
    pv.merge(pv_s[["disease", "auroc"]], on="disease", suffixes=("", "_strict")).to_csv(
        OUT / "proximity_per_disease.csv", index=False)
    print(f"proximity, other diseases: n={len(pv)} mean AUROC={pv.auroc.mean():.3f} strict={pv_s.auroc.mean():.3f}")

    # ---- 2. metapath model cross-validated on other diseases
    cv = metapath_cv(g, ad_col)
    cv_s = metapath_cv(g, ad_col, strict=True)
    cv = cv.merge(cv_s.drop(columns=["fold", "n_treats"]), on="disease", suffixes=("", "_strict"))
    cv.to_csv(OUT / "cv_per_disease.csv", index=False)
    print(f"metapath CV: n={len(cv)} mean AUROC model={cv.auroc_model.mean():.3f} "
          f"no-popularity={cv.auroc_model_no_popularity.mean():.3f} popularity-only={cv.auroc_popularity_only.mean():.3f} | "
          f"strict: model={cv.auroc_model_strict.mean():.3f} no-popularity={cv.auroc_model_no_popularity_strict.mean():.3f}")

    # ---- 3. score AD (standard and strict)
    o, coefs = score_ad(g_hidden, g, ad_col, args.reps)
    o_s, _ = score_ad(g_strict, g, ad_col, args.reps)
    df = pd.DataFrame({"hetionet_id": [c.split("::")[1] for c in g.nodes["C"]],
                       "name": [g.names[c] for c in g.nodes["C"]]})
    for k in ("n_targets_in_ppi", "proximity_dc", "proximity_z", "model_score", "model_no_pop_score", "n_known_indications"):
        df[k] = np.round(o[k], 5) if o[k].dtype.kind == "f" else o[k]
    ad_genes = set(g.mats["DaG"][ad_col].indices)
    df["ad_genes_targeted"] = [";".join(sorted(g.names[g.nodes["G"][j]] for j in set(g.mats["CbG"][c].indices) & ad_genes))
                               for c in range(n_c)]
    add_ranks(df, o)
    add_ranks(df, o_s, "_strict")
    df["rank_popularity"] = pct_rank(df.n_known_indications.to_numpy() + 1e-6 * o["model_score"])
    bench = pd.read_csv(BENCH)
    df = df.merge(bench[["hetionet_id", "category", "reference"]], on="hetionet_id", how="left")
    df.loc[ad_palliates & df.category.isna().to_numpy(), "category"] = "palliates_AD_symptoms"
    df = df.sort_values("rank_combined")
    df.to_csv(OUT / "ad_ranking.csv", index=False)

    methods = ("popularity", "proximity", "model", "model_no_popularity", "combined")
    summary = {
        "data": "Hetionet v1.0 (CC0); AD = DOID:10652; all AD treats/palliates edges hidden before scoring",
        "n_compounds": n_c, "n_AD_genes": int(g.mats["DaG"][ad_col].nnz),
        "n_compounds_with_targets_in_ppi": int((df.n_targets_in_ppi > 0).sum()),
        "proximity_validation_other_diseases": {"n": len(pv), "mean_auroc": round(pv.auroc.mean(), 3),
                                                "median_auroc": round(pv.auroc.median(), 3),
                                                "mean_auroc_strict": round(pv_s.auroc.mean(), 3),
                                                "median_auroc_strict": round(pv_s.auroc.median(), 3)},
        "metapath_cv_other_diseases": {"n": len(cv),
                                       "mean_auroc_model": round(cv.auroc_model.mean(), 3),
                                       "mean_auroc_model_no_popularity": round(cv.auroc_model_no_popularity.mean(), 3),
                                       "mean_auroc_popularity_only": round(cv.auroc_popularity_only.mean(), 3),
                                       "mean_auroc_model_strict": round(cv.auroc_model_strict.mean(), 3),
                                       "mean_auroc_model_no_popularity_strict": round(cv.auroc_model_no_popularity_strict.mean(), 3)},
        "model_coefficients_standardized": coefs,
        "AD_standard": {m: ad_stats(df, f"rank_{m}", n_c) for m in methods},
        "AD_strict_gene_list_removed": leaked_names,
        "AD_strict": {m: ad_stats(df, f"rank_{m}_strict", n_c) for m in methods if m != "popularity"},
        "proximity_reps": args.reps, "seed": SEED,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("AD_standard", "AD_strict")}, indent=1))
    show = ["name", "category", "rank_combined", "rank_model_no_popularity", "rank_proximity",
            "rank_combined_strict", "proximity_z", "n_known_indications"]
    print(df[show].head(30).to_string(index=False))
    print(df[df.category.notna()][show].to_string(index=False))


if __name__ == "__main__":
    main()
