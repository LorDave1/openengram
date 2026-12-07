"""ds005048 (Tehran, 40 Hz auditory task, eyes open) vs the ds004504 AD-vs-healthy model.

Version 2, after review on PR #24 (paul188): average reference for every dataset (done in
features_harmonized.py), balanced accuracy as the main number, AUC with a bootstrap 95%
interval over people, sensitivity/specificity, Brier score and log loss, a label-permutation
test, and the features whose direction flips between sites.

Conventions: one probability per person = mean over that person's windows; label 1 = AD,
so the probability is P(AD), sensitivity = AD people found, specificity = healthy people
found. Only AD (A) and healthy (C) people are used. Every split is by person.

Parts (each writes its own file in results/ds005048/, overwritten on every run):
  age        age + sex only, both datasets
  E1_rest, E1_stim, E1_both
             within ds005048: nested CV (5 folds x 3 repeats, 3-fold inner model choice)
  E2         ds005048 as an external test set: train on all of ds004504 (or ds006036),
             test on all of ds005048 without any tuning there; also the reverse direction.
             Both with and without per-dataset z-scoring.
  E3_alone, E3_pooled
             v2 nested protocol on ds004504, without / with all ds005048 people in training
  E4         same folds, fixed linear models, with vs without the other dataset (20 repeats)
  E5         permutation test within ds005048 (fixed linear models, shuffled labels)
  E6         per-feature direction (person-level AUC) at each site; features that flip

"zds": each feature is z-scored within its own dataset (and task segment), over everybody
in it, without labels. This removes site offsets but never looks at diagnoses.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = ["dataset", "site", "subject", "group", "segment", "window"]
SPECTRAL = ("rel_", "theta_alpha", "slow_fast", "peak_freq")
LOG_COLS = ("rel_", "theta_alpha", "slow_fast")
CLASSES = ["A", "C"]
TRAIN_EVERY = {"ds004504": 4, "ds006036": 1, "ds005048": 1}  # ~same number of windows per person
MODEL_NAMES = ["logreg_spectral", "logreg_all", "boosting_all", "ensemble"]


def models():
    return {
        "logreg_spectral": (True, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))),
        "logreg_all": (False, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))),
        "boosting_all": (False, lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                                                       l2_regularization=1.0, random_state=0)),
    }


class Data:
    def __init__(self, root, zds):
        dfs = []
        for ds in ["ds004504", "ds006036", "ds005048"]:
            d = pd.read_parquet(root / f"features_harmonized_{ds}.parquet")
            d = d[d.group.isin(CLASSES)].reset_index(drop=True)
            feat = [c for c in d.columns if c not in META]
            for c in feat:
                if c.startswith(LOG_COLS):
                    d[c] = np.log(d[c] + 1e-6)
            if zds:
                for _, idx in d.groupby("segment").groups.items():
                    v = d.loc[idx, feat]
                    d.loc[idx, feat] = ((v - v.mean()) / (v.std() + 1e-9)).astype("float32")
            dfs.append(d)
        self.df = pd.concat(dfs, ignore_index=True)
        self.feat = [c for c in self.df.columns if c not in META]
        self.spec = np.array([c.startswith(SPECTRAL) for c in self.feat])
        self.X = self.df[self.feat].to_numpy(np.float32)
        self.y = (self.df.group == "A").astype(int).to_numpy()  # 1 = AD
        self.g = self.df.subject.to_numpy()
        self.ymap = dict(zip(self.g, self.y))

    def rows(self, dataset, segments=("rest", "stim")):
        d = self.df
        return np.where((d.dataset == dataset) & d.segment.isin(segments))[0]

    def train_rows(self, rows):
        d = self.df.iloc[rows]
        keep = np.array([w % TRAIN_EVERY[ds] == 0 for ds, w in zip(d.dataset, d.window)])
        return rows[keep]


def fit_predict(D, tr, te, names=None, y=None):
    """Per-person P(AD) for the people in te. y: optional label vector (permutation test)."""
    y = D.y if y is None else y
    tr = D.train_rows(tr)
    cnt = pd.Series(D.g[tr]).value_counts()
    sw = 1.0 / cnt[D.g[tr]].to_numpy()  # every person gets equal total weight
    sw *= len(sw) / sw.sum()           # mean weight 1, so regularization matches v2
    need = set(names or MODEL_NAMES)
    if "ensemble" in need:
        need |= {"logreg_all", "boosting_all"}
    probs = {}
    for name, (spec, mk) in models().items():
        if name not in need:
            continue
        Xa = D.X[:, D.spec] if spec else D.X
        m = mk()
        if hasattr(m, "steps"):
            m.fit(Xa[tr], y[tr], logisticregression__sample_weight=sw)
        else:
            m.fit(Xa[tr], y[tr], sample_weight=sw)
        probs[name] = pd.Series(m.predict_proba(Xa[te])[:, 1], index=D.g[te]).groupby(level=0).mean()
    if "logreg_all" in probs and "boosting_all" in probs:
        probs["ensemble"] = (probs["logreg_all"] + probs["boosting_all"]) / 2
    return {k: v for k, v in probs.items() if names is None or k in names}


METRICS = ["bal_acc", "auc", "sens", "spec", "acc", "brier", "log_loss"]


def metrics(p, ymap):
    yt = np.array([ymap[s] for s in p.index])
    pr = np.clip(p.to_numpy(), 1e-6, 1 - 1e-6)
    pred = (pr > 0.5).astype(int)
    return {"bal_acc": balanced_accuracy_score(yt, pred), "auc": roc_auc_score(yt, pr),
            "sens": recall_score(yt, pred, pos_label=1, zero_division=0),
            "spec": recall_score(yt, pred, pos_label=0, zero_division=0),
            "acc": accuracy_score(yt, pred), "brier": brier_score_loss(yt, pr), "log_loss": log_loss(yt, pr, labels=[0, 1])}


def auc_ci(p, ymap, n=2000, seed=0):
    """Bootstrap 95% interval for AUC, resampling people within each class."""
    yt = np.array([ymap[s] for s in p.index]); pr = p.to_numpy()
    rng = np.random.default_rng(seed)
    i1, i0 = np.where(yt == 1)[0], np.where(yt == 0)[0]
    b = []
    for _ in range(n):
        idx = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
        b.append(roc_auc_score(yt[idx], pr[idx]))
    return [round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def r3(x):
    return round(float(x), 3)


def summarize(plist, ymap):
    """plist: one per-person prediction Series per repeat."""
    m = pd.DataFrame([metrics(p, ymap) for p in plist])
    out = {k: [r3(m[k].mean()), r3(m[k].std(ddof=0))] for k in METRICS}
    out["auc_ci95"] = auc_ci(pd.concat(plist).groupby(level=0).mean(), ymap)  # repeat-averaged
    return out


def single(p, ymap):
    out = {k: r3(v) for k, v in metrics(p, ymap).items()}
    out["auc_ci95"] = auc_ci(p, ymap)
    return out


def people(D, rows):
    subj = pd.unique(D.g[rows])
    return subj, np.array([D.ymap[s] for s in subj])


def nested_cv(D, test_rows, extra_train_rows=None, folds=5, repeats=3, inner_folds=3):
    subj, ys = people(D, test_rows)
    row_subj = D.g[test_rows]
    nested, picks, per_model = [], [], {}
    for rep in range(repeats):
        rep_n, rep_m = [], {}
        for tr_i, te_i in StratifiedKFold(folds, shuffle=True, random_state=rep).split(subj, ys):
            tr = test_rows[np.isin(row_subj, subj[tr_i])]
            te = test_rows[np.isin(row_subj, subj[te_i])]
            sc = {}
            for itr, ite in StratifiedKFold(inner_folds, shuffle=True, random_state=100 + rep).split(subj[tr_i], ys[tr_i]):
                a = test_rows[np.isin(row_subj, subj[tr_i][itr])]
                b = test_rows[np.isin(row_subj, subj[tr_i][ite])]
                if extra_train_rows is not None:
                    a = np.concatenate([a, extra_train_rows])
                for k, p in fit_predict(D, a, b).items():
                    sc.setdefault(k, []).append(metrics(p, D.ymap)["bal_acc"])
            best = max(sc, key=lambda k: np.mean(sc[k]))
            picks.append(best)
            trx = tr if extra_train_rows is None else np.concatenate([tr, extra_train_rows])
            op = fit_predict(D, trx, te)
            rep_n.append(op[best])
            for k, p in op.items():
                rep_m.setdefault(k, []).append(p)
        nested.append(pd.concat(rep_n))
        for k, v in rep_m.items():
            per_model.setdefault(k, []).append(pd.concat(v))
    return {"n_people": {"AD": int(ys.sum()), "healthy": int((1 - ys).sum())},
            "chance": {"acc_always_AD": r3(ys.mean()), "bal_acc": 0.5, "auc": 0.5},
            "nested": summarize(nested, D.ymap), "picks": {k: picks.count(k) for k in set(picks)},
            "per_model_outer_only": {k: summarize(v, D.ymap) for k, v in per_model.items()}}


def fixed_cv(D, rows, names, repeats, extra=None, y=None, seed0=0):
    """Repeated 5-fold CV with fixed models. Returns {name: [per-repeat person predictions]}."""
    yy = D.y if y is None else y
    subj = pd.unique(D.g[rows])
    ymap = dict(zip(D.g[rows], yy[rows]))
    ys = np.array([ymap[s] for s in subj])
    row_subj = D.g[rows]
    out = {n: [] for n in names}
    for rep in range(repeats):
        pr = {n: [] for n in names}
        for tr_i, te_i in StratifiedKFold(5, shuffle=True, random_state=seed0 + rep).split(subj, ys):
            tr = rows[np.isin(row_subj, subj[tr_i])]
            te = rows[np.isin(row_subj, subj[te_i])]
            if extra is not None:
                tr = np.concatenate([tr, extra])
            for n, p in fit_predict(D, tr, te, names=names, y=yy).items():
                pr[n].append(p)
        for n in names:
            out[n].append(pd.concat(pr[n]))
    return out, ymap


def paired(D, test_rows, extra_train_rows, names=("logreg_spectral", "logreg_all"), repeats=20):
    names = list(names)
    alone, ymap = fixed_cv(D, test_rows, names, repeats)
    pooled, _ = fixed_cv(D, test_rows, names, repeats, extra=extra_train_rows)
    out = {}
    for n in names:
        out[f"{n}_alone"] = summarize(alone[n], ymap)
        out[f"{n}_pooled"] = summarize(pooled[n], ymap)
        diff = {}
        for k in ["bal_acc", "auc", "sens", "spec", "brier", "log_loss"]:
            d = [metrics(b, ymap)[k] - metrics(a, ymap)[k] for a, b in zip(alone[n], pooled[n])]
            diff[k] = [r3(np.mean(d)), r3(np.std(d))]
        out[f"{n}_pooled_minus_alone"] = diff
    return out


def permutation(D, rows, names=("logreg_spectral", "logreg_all"), repeats=3, n_perm=300, seed=0):
    """Shuffle diagnoses across people (not windows), rerun the same CV, compare."""
    names = list(names)
    obs, ymap = fixed_cv(D, rows, names, repeats)
    subj = pd.unique(D.g[rows])
    lab = np.array([ymap[s] for s in subj])
    rng = np.random.default_rng(seed)
    null = {n: {"bal_acc": [], "auc": []} for n in names}
    for i in range(n_perm):
        perm = dict(zip(subj, rng.permutation(lab)))
        y = D.y.copy()
        y[rows] = [perm[s] for s in D.g[rows]]
        res, pm = fixed_cv(D, rows, names, repeats, y=y)
        for n in names:
            m = pd.DataFrame([metrics(p, pm) for p in res[n]]).mean()
            null[n]["bal_acc"].append(m.bal_acc); null[n]["auc"].append(m.auc)
    out = {"n_perm": n_perm, "repeats": repeats}
    for n in names:
        m = pd.DataFrame([metrics(p, ymap) for p in obs[n]]).mean()
        out[n] = {}
        for k in ["bal_acc", "auc"]:
            nl = np.array(null[n][k])
            out[n][k] = {"observed": r3(m[k]), "null_mean": r3(nl.mean()),
                         "null_2.5_97.5": [r3(np.percentile(nl, 2.5)), r3(np.percentile(nl, 97.5))],
                         "p_greater": r3((1 + (nl >= m[k]).sum()) / (1 + len(nl))),
                         "p_less": r3((1 + (nl <= m[k]).sum()) / (1 + len(nl)))}
    return out


def feature_directions(root):
    """Person-level univariate AUC of every feature for AD (1) vs healthy (0), per site.
    AUC > 0.5: higher in AD. Uses raw features (no z-scoring needed for a within-site AUC)."""
    sites = {"ds004504": ("ds004504", "rest"), "ds006036": ("ds006036", "rest"),
             "ds005048_rest": ("ds005048", "rest"), "ds005048_stim": ("ds005048", "stim")}
    auc = {}
    for name, (ds, seg) in sites.items():
        d = pd.read_parquet(root / f"features_harmonized_{ds}.parquet")
        d = d[d.group.isin(CLASSES) & (d.segment == seg)]
        feat = [c for c in d.columns if c not in META]
        per = d.groupby("subject")[feat].median()
        y = (d.groupby("subject").group.first() == "A").astype(int).loc[per.index]
        auc[name] = per.apply(lambda col: roc_auc_score(y, col))
        if name == "ds004504":
            pass
        # channel-mean markers used in the README
        cm = {}
        for f in ["rel_delta", "rel_theta", "rel_alpha", "rel_beta", "theta_alpha", "peak_freq"]:
            cols = [c for c in feat if c.startswith(f + "_")]
            v = d[cols].mean(axis=1).groupby(d.subject).median().loc[per.index]
            cm[f] = {"auc": r3(roc_auc_score(y, v)), "auc_ci95": auc_ci(v, dict(zip(per.index, y)))}
        auc[name + "__channel_mean"] = cm
    A, B = auc["ds004504"], auc["ds005048_rest"]
    fam = lambda c: c.rsplit("_", 1)[0] if not c.startswith(("coh_", "wpli_")) else "_".join(c.split("_")[:2])
    df = pd.DataFrame({"athens": A, "tehran_rest": B, "athens_eyes_open": auc["ds006036"]})
    df["family"] = [fam(c) for c in df.index]
    strong = df[(df.athens - 0.5).abs() >= 0.15]  # features the Athens model can lean on
    flip = strong[np.sign(strong.athens - 0.5) != np.sign(strong.tehran_rest - 0.5)]
    by_fam = df.groupby("family").apply(lambda g: pd.Series({
        "n": len(g), "strong_in_athens": int(((g.athens - 0.5).abs() >= 0.15).sum()),
        "flipped_of_strong": int((((g.athens - 0.5).abs() >= 0.15) & (np.sign(g.athens - 0.5) != np.sign(g.tehran_rest - 0.5))).sum()),
        "corr_athens_tehran": r3(np.corrcoef(g.athens, g.tehran_rest)[0, 1]) if len(g) > 2 else None}))
    flip = flip.assign(gap=(flip.athens - flip.tehran_rest).abs()).sort_values("gap", ascending=False)
    return {"how": "person-level AUC (median over windows), AD=1; >0.5 means higher in AD. "
                   "'strong' = |AUC-0.5| >= 0.15 in Athens (ds004504).",
            "corr_all_features_athens_vs_tehran": r3(np.corrcoef(df.athens, df.tehran_rest)[0, 1]),
            "corr_athens_closed_vs_open_same_people": r3(np.corrcoef(df.athens, df.athens_eyes_open)[0, 1]),
            "n_strong_in_athens": int(len(strong)), "n_flipped": int(len(flip)),
            "by_family": by_fam.to_dict("index"),
            "top_flipped": flip.head(25)[["athens", "tehran_rest", "athens_eyes_open"]].round(3).to_dict("index"),
            "channel_mean_markers": {k.split("__")[0]: v for k, v in auc.items() if k.endswith("__channel_mean")}}


def age_only(parts_tsv, repeats=10):
    p = pd.read_csv(parts_tsv, sep="\t")
    p["g"] = p.Group.map({"Mild AD": "A", "Moderate AD": "A", "Normal": "C", "A": "A", "C": "C"})
    p = p.dropna(subset=["g"]).reset_index(drop=True)
    X = np.c_[p.Age.to_numpy(float), (p.Gender.astype(str).str[0] == "M").to_numpy(float)]
    y = (p.g == "A").astype(int).to_numpy()
    plist = []
    for rep in range(repeats):
        pr = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            pr[te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        plist.append(pd.Series(pr, index=range(len(y))))
    return {"age_sex_only": summarize(plist, dict(enumerate(y))),
            "age_alone_auc": r3(roc_auc_score(y, p.Age)),
            "age_by_group": p.groupby("g").Age.agg(["mean", "std", "min", "max"]).round(1).to_dict("index")}


def external(D, train_rows, test_rows, ages=None):
    out = {}
    for k, p in fit_predict(D, train_rows, test_rows).items():
        out[k] = single(p, D.ymap)
        if ages is not None:  # is the transferred score just age?
            a = ages.loc[[s.split("_", 1)[1] for s in p.index]].to_numpy()
            yt = np.array([D.ymap[s] for s in p.index])
            out[k]["spearman_score_vs_age"] = {
                "all": r3(spearmanr(p, a)[0]),
                "AD_only": r3(spearmanr(p[yt == 1], a[yt == 1])[0]),
                "healthy_only": r3(spearmanr(p[yt == 0], a[yt == 0])[0])}
    return out


PARTS = ["age", "E1_rest", "E1_stim", "E1_both", "E2", "E3_alone", "E3_pooled", "E4", "E5", "E6"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--outdir", type=Path, default=Path("results/ds005048"))
    ap.add_argument("--only", nargs="*", default=PARTS, choices=PARTS)
    ap.add_argument("--n-perm", type=int, default=300)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)

    def save(part, val):  # one file per part, overwritten: results always match the code
        (a.outdir / f"{part}.json").write_text(json.dumps(val, indent=2))
        print(part, "saved", flush=True)

    if "age" in a.only:
        save("age", {ds: age_only(a.data / ds / "participants.tsv") for ds in ["ds005048", "ds004504"]})
    if "E6" in a.only:
        save("E6", feature_directions(a.data))
    D = Data(a.data, zds=True)
    T, Ar, As = D.rows("ds005048"), D.rows("ds005048", ("rest",)), D.rows("ds005048", ("stim",))
    S, P = D.rows("ds004504"), D.rows("ds006036")
    for part, rows in [("E1_rest", Ar), ("E1_stim", As), ("E1_both", T)]:
        if part in a.only:
            save(part, nested_cv(D, rows))
    if "E2" in a.only:
        parts = pd.read_csv(a.data / "ds005048/participants.tsv", sep="\t").set_index("participant_id").Age
        res = {}
        for zds in [True, False]:
            Dz = D if zds else Data(a.data, zds=False)
            tag = "zds" if zds else "raw"
            res[f"{tag}_train_ds004504_test_ds005048_rest"] = external(Dz, S, Ar, parts)
            res[f"{tag}_train_ds004504_test_ds005048_stim"] = external(Dz, S, As, parts)
            res[f"{tag}_train_ds006036_test_ds005048_rest"] = external(Dz, P, Ar, parts)
            res[f"{tag}_train_ds005048_rest_test_ds004504"] = external(Dz, Ar, S)
        save("E2", res)
    if "E3_alone" in a.only:
        save("E3_alone", nested_cv(D, S))
    if "E3_pooled" in a.only:
        save("E3_pooled", nested_cv(D, S, extra_train_rows=Ar))
    if "E4" in a.only:
        save("E4", {"test_ds005048_rest": paired(D, Ar, S), "test_ds004504": paired(D, S, Ar)})
    if "E5" in a.only:
        save("E5", {"ds005048_rest": permutation(D, Ar, n_perm=a.n_perm)})
