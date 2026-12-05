"""Does ds005048 (Tehran, 40 Hz auditory task, eyes open) help the AD-vs-healthy EEG model?

All splits are by person; one probability per person = mean over that person's windows.
Inputs: data/features_harmonized_*.parquet (features_harmonized.py). Only AD (A) and
healthy (C) people are used. Four experiments:

E1  within ds005048: nested CV (5 folds x 3 repeats) on its 27 people,
    for the rest windows, the 40 Hz stimulus windows, and both. Age-only reference.
E2  cross-dataset: train on ALL of one dataset, test on ALL of the other, no tuning on
    the test data. Model fixed in advance (logreg_all, the model v2 picked most often).
E3  pooling, judged on ds004504: the v2 nested protocol (5x3 outer, 3-fold inner model
    choice) with and without all ds005048 people added to every training fold.
E4  paired pooling check, fast: the same folds and the same fixed linear models,
    trained with vs without the other dataset; judged on ds005048 and on ds004504.

Domain shift handling ("zds"): each feature is z-scored within its own dataset, using
that dataset's windows without labels (mean/sd over everybody in it). This removes
offsets in amplitude/reference/eyes-open vs closed, but never looks at diagnoses.
Results with and without it are both reported.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

META = ["dataset", "subject", "group", "segment", "window"]
SPECTRAL = ("rel_", "theta_alpha", "slow_fast", "peak_freq")
LOG_COLS = ("rel_", "theta_alpha", "slow_fast")
CLASSES = ["A", "C"]
TRAIN_EVERY = {"ds004504": 4, "ds006036": 1, "ds005048": 1}  # ~same number of windows per person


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
            p = root / f"features_harmonized_{ds}.parquet"
            if not p.exists():
                continue
            d = pd.read_parquet(p)
            d = d[d.group.isin(CLASSES)].reset_index(drop=True)
            feat = [c for c in d.columns if c not in META]
            for c in feat:
                if c.startswith(LOG_COLS):
                    d[c] = np.log(d[c] + 1e-6)
            if zds:  # label-free, per dataset (and per task segment for ds005048)
                for _, idx in d.groupby("segment").groups.items():
                    v = d.loc[idx, feat]
                    d.loc[idx, feat] = ((v - v.mean()) / (v.std() + 1e-9)).astype("float32")
            dfs.append(d)
        self.df = pd.concat(dfs, ignore_index=True)
        self.feat = [c for c in self.df.columns if c not in META]
        self.spec = np.array([c.startswith(SPECTRAL) for c in self.feat])
        self.X = self.df[self.feat].to_numpy(np.float32)
        self.y = (self.df.group == "C").astype(int).to_numpy()  # 1 = healthy, 0 = AD
        self.g = self.df.subject.to_numpy()
        self.ymap = dict(zip(self.g, self.y))
        self.age = {}

    def rows(self, dataset, segments=("rest", "stim")):
        d = self.df
        return np.where((d.dataset == dataset) & d.segment.isin(segments))[0]

    def train_rows(self, rows):
        d = self.df.iloc[rows]
        keep = np.array([w % TRAIN_EVERY[ds] == 0 for ds, w in zip(d.dataset, d.window)])
        return rows[keep]


def fit_predict(D, tr, te, names=None):
    tr = D.train_rows(tr)
    # every person gets equal total weight, whatever their number of windows
    cnt = pd.Series(D.g[tr]).value_counts()
    sw = 1.0 / cnt[D.g[tr]].to_numpy()
    sw *= len(sw) / sw.sum()  # mean weight 1, so regularization strength matches v2
    probs = {}
    for name, (spec, mk) in models().items():
        if names and name not in names and not (name in ("logreg_all", "boosting_all") and "ensemble" in names):
            continue
        Xa = D.X[:, D.spec] if spec else D.X
        m = mk()
        if hasattr(m, "steps"):
            m.fit(Xa[tr], D.y[tr], logisticregression__sample_weight=sw)
        else:
            m.fit(Xa[tr], D.y[tr], sample_weight=sw)
        probs[name] = pd.Series(m.predict_proba(Xa[te])[:, 1], index=D.g[te]).groupby(level=0).mean()
    if "logreg_all" in probs and "boosting_all" in probs:
        probs["ensemble"] = (probs["logreg_all"] + probs["boosting_all"]) / 2
    return probs


def score(p, ymap):
    yt = np.array([ymap[s] for s in p.index])
    pred = (p.to_numpy() > 0.5).astype(int)
    return accuracy_score(yt, pred), balanced_accuracy_score(yt, pred), roc_auc_score(yt, p.to_numpy())


def summarize(plist, ymap):
    s = np.array([score(p, ymap) for p in plist])
    return {k: [round(float(s[:, i].mean()), 3), round(float(s[:, i].std()), 3)] for i, k in enumerate(["acc", "bal_acc", "auc"])}


def people(D, rows):
    subj = pd.unique(D.g[rows])
    return subj, np.array([D.ymap[s] for s in subj])


def nested_cv(D, test_rows, extra_train_rows=None, folds=5, repeats=3, inner_folds=3):
    """Outer CV over the people of test_rows. extra_train_rows (other dataset) join every training fold."""
    subj, ys = people(D, test_rows)
    row_subj = D.g[test_rows]
    nested, picks = [], []
    per_model = {}
    for rep in range(repeats):
        outer = StratifiedKFold(folds, shuffle=True, random_state=rep)
        rep_n, rep_m = [], {}
        for tr_i, te_i in outer.split(subj, ys):
            trp, tep = set(subj[tr_i]), set(subj[te_i])
            tr = test_rows[np.isin(row_subj, list(trp))]
            te = test_rows[np.isin(row_subj, list(tep))]
            # inner model choice, training people only
            inner = StratifiedKFold(inner_folds, shuffle=True, random_state=100 + rep)
            sc = {}
            for itr, ite in inner.split(subj[tr_i], ys[tr_i]):
                a = test_rows[np.isin(row_subj, subj[tr_i][itr])]
                b = test_rows[np.isin(row_subj, subj[tr_i][ite])]
                if extra_train_rows is not None:
                    a = np.concatenate([a, extra_train_rows])
                for k, p in fit_predict(D, a, b).items():
                    sc.setdefault(k, []).append(score(p, D.ymap)[1])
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
    return {"n_people": {"AD": int((ys == 0).sum()), "healthy": int((ys == 1).sum())},
            "chance_acc": round(float(max(ys.mean(), 1 - ys.mean())), 3),
            "nested": summarize(nested, D.ymap), "picks": {k: picks.count(k) for k in set(picks)},
            "per_model_outer_only": {k: summarize(v, D.ymap) for k, v in per_model.items()}}


def paired(D, test_rows, extra_train_rows, names=("logreg_spectral", "logreg_all"), folds=5, repeats=20):
    """Same folds, same fixed models, trained with vs without the other dataset. Fast (no boosting)."""
    subj, ys = people(D, test_rows)
    row_subj = D.g[test_rows]
    acc = {f"{n}_{arm}": [] for n in names for arm in ("alone", "pooled")}
    for rep in range(repeats):
        pr = {k: [] for k in acc}
        for tr_i, te_i in StratifiedKFold(folds, shuffle=True, random_state=rep).split(subj, ys):
            tr = test_rows[np.isin(row_subj, subj[tr_i])]
            te = test_rows[np.isin(row_subj, subj[te_i])]
            for arm, trx in (("alone", tr), ("pooled", np.concatenate([tr, extra_train_rows]))):
                for n, p in fit_predict(D, trx, te, names=list(names)).items():
                    pr[f"{n}_{arm}"].append(p)
        for k in acc:
            acc[k].append(pd.concat(pr[k]))
    out = {k: summarize(v, D.ymap) for k, v in acc.items()}
    for n in names:  # paired difference in accuracy, per repeat
        d = [score(b, D.ymap)[0] - score(a, D.ymap)[0] for a, b in zip(acc[f"{n}_alone"], acc[f"{n}_pooled"])]
        out[f"{n}_pooled_minus_alone_acc"] = [round(float(np.mean(d)), 3), round(float(np.std(d)), 3)]
    return out


def age_only(parts_tsv, folds=5, repeats=10):
    p = pd.read_csv(parts_tsv, sep="\t")
    p["g"] = p.Group.map({"Mild AD": "A", "Moderate AD": "A", "Normal": "C", "A": "A", "C": "C"})
    p = p.dropna(subset=["g"])
    X = np.c_[p.Age.to_numpy(float), (p.Gender.astype(str).str[0] == "M").to_numpy(float)]
    y = (p.g == "C").astype(int).to_numpy()
    res = []
    for rep in range(repeats):
        pr = np.zeros(len(y))
        for tr, te in StratifiedKFold(folds, shuffle=True, random_state=rep).split(X, y):
            m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr])
            pr[te] = m.predict_proba(X[te])[:, 1]
        res.append(score(pd.Series(pr, index=range(len(y))), dict(enumerate(y))))
    r = np.array(res)
    ages = p.groupby("g").Age.agg(["mean", "std", "min", "max"]).round(1).to_dict("index")
    return {"age_sex_only": {k: round(float(r[:, i].mean()), 3) for i, k in enumerate(["acc", "bal_acc", "auc"])},
            "age_by_group": ages}


def cross(D, train_rows, test_rows):
    out = {}
    for k, p in fit_predict(D, train_rows, test_rows).items():
        a, b, c = score(p, D.ymap)
        out[k] = {"acc": round(a, 3), "bal_acc": round(b, 3), "auc": round(c, 3)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/ds005048.json"))
    ap.add_argument("--only", nargs="*", default=["E1", "E2", "E3", "E4"])
    ap.add_argument("--e3", default="both", choices=["both", "alone", "pooled"])
    ap.add_argument("--e1", nargs="*", default=[], help="E1 segments to run (default: all)")
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}

    def save(key, val):
        res[key] = val
        print(key, json.dumps(val), flush=True)
        a.out.write_text(json.dumps(res, indent=2))

    for zds in [True, False]:
        D = Data(a.data, zds)
        tag = "zds" if zds else "raw"
        T, Ar, As = D.rows("ds005048", ("rest", "stim")), D.rows("ds005048", ("rest",)), D.rows("ds005048", ("stim",))
        S, P = D.rows("ds004504"), D.rows("ds006036")
        if "E1" in a.only and zds:  # z-scoring within one dataset changes nothing for E1
            if not a.e1:
                save("E1_age_sex_only_ds005048", age_only(a.data / "ds005048/participants.tsv"))
                save("E1_age_sex_only_ds004504", age_only(a.data / "ds004504/participants.tsv"))
            for name, rows in [("rest", Ar), ("stim", As), ("rest+stim", T)]:
                if a.e1 and name not in a.e1:
                    continue
                save(f"E1_within_ds005048_{name}", nested_cv(D, rows, repeats=3))
        if "E2" in a.only:
            save(f"E2_{tag}_train_ds004504_test_ds005048_rest", cross(D, S, Ar))
            save(f"E2_{tag}_train_ds004504_test_ds005048_stim", cross(D, S, As))
            save(f"E2_{tag}_train_ds006036_test_ds005048_rest", cross(D, P, Ar))
            save(f"E2_{tag}_train_ds005048_rest_test_ds004504", cross(D, Ar, S))
            save(f"E2_{tag}_train_ds005048_all_test_ds004504", cross(D, T, S))
        if "E3" in a.only and zds:
            if a.e3 in ("both", "alone"):
                save("E3_ds004504_alone", nested_cv(D, S, repeats=3))
            if a.e3 in ("both", "pooled"):
                save("E3_ds004504_plus_ds005048_rest", nested_cv(D, S, extra_train_rows=Ar, repeats=3))
        if "E4" in a.only and zds:
            save("E4_paired_test_ds005048_rest", paired(D, Ar, S))
            save("E4_paired_test_ds004504", paired(D, S, Ar))
