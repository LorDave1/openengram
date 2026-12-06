"""Step 3 of the Curtin 2026 replication: the paper's evaluation, plus leakage checks.

Paper protocol (arXiv:2609.22092, Sec. 3-4), fitted on TRAINING PEOPLE ONLY in every split:
  1) drop features with variance < 1e-6
  2) drop redundant features (|Spearman| > 0.95), keeping the one with higher mutual information
  3) z-score
  4) mutual-information top-k, k in {50, 100, 200, 400}
  5) linear SVM, class_weight="balanced", C in {0.01, 0.1, 1, 10}
     (k and C picked by an inner 5-fold GroupKFold over training people)
  6) sigmoid (Platt) calibration inside the training part
  7) per-person probability = mean of that person's epoch probabilities; outer loop = LOSO.
  Augmented epoch copies are used only for training people.

Shortcuts we took for compute (they do not let test people leak in):
  - mutual information and Spearman are computed on the original (non-augmented),
    non-overlapping epochs of the training people (every 2nd epoch), not on all epochs.
  - inner model choice uses the SVM decision value averaged per person (no calibration);
    score = person-level balanced accuracy.

Parts (each writes results/curtin/<part>.json):
  loso        the paper's protocol, all four tasks           (main replication)
  nested      same pipeline, but our usual 5-fold x 3 repeats outer split
  perm        label-permutation test for AD vs FTD (fixed k=100, C from loso, 5-fold by person)
  leak_epoch  LEAKY on purpose: epochs of one person spread over train and test (StratifiedKFold)
  leak_select LEAKY on purpose: mutual-information selection fitted on ALL people before LOSO
Run with --source clean (our ASR+ICA of the raw data, as in the paper) or derivatives
(dataset authors' cleaned files, which the rest of this repo uses).
"""
import argparse
import ast
import json
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score,
                             log_loss, matthews_corrcoef, recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")
TASKS = {"AD_vs_CN": ["A", "C"], "FTD_vs_CN": ["F", "C"], "AD_vs_FTD": ["A", "F"], "3class": ["A", "F", "C"]}
K_GRID = [50, 100, 200, 400]
C_GRID = [0.01, 0.1, 1, 10]
META = ["subject", "group", "epoch", "aug", "n_rejected"]


class Data:
    def __init__(self, path, task):
        df = pd.read_parquet(path)
        df = df[df.group.isin(TASKS[task])].reset_index(drop=True)
        self.classes = TASKS[task]
        self.X = np.array(df.drop(columns=META).to_numpy(np.float64), copy=True)
        self.X[~np.isfinite(self.X)] = 0.0
        self.names = df.drop(columns=META).columns.to_numpy()
        self.y = df.group.map({g: i for i, g in enumerate(self.classes)}).to_numpy()
        self.subj = df.subject.to_numpy()
        self.aug = df.aug.to_numpy()
        self.epoch = df.epoch.to_numpy()
        self.people = np.array(sorted(set(self.subj)))
        lab = df.groupby("subject").group.first()
        self.plabel = np.array([self.classes.index(lab[s]) for s in self.people])

    def rows(self, people, train):
        m = np.isin(self.subj, people)
        return np.where(m if train else (m & (self.aug == 0)))[0]


def select(X, y, stat_rows, names=None):
    """Steps 1-2 + MI ranking on training rows. Returns kept columns ordered by MI (desc)."""
    var = X[stat_rows].var(0)
    cols = np.where(var >= 1e-6)[0]
    Xs = X[np.ix_(stat_rows, cols)]
    mi = mutual_info_classif(Xs, y[stat_rows], random_state=0, n_neighbors=3)
    order = np.argsort(-mi)
    R = np.apply_along_axis(rankdata, 0, Xs[:, order])
    R = (R - R.mean(0)) / (R.std(0) + 1e-12)
    keep = []
    for j in range(len(order)):
        if keep and np.max(np.abs(R[:, keep].T @ R[:, j]) / len(R)) > 0.95:
            continue
        keep.append(j)
        if len(keep) >= max(K_GRID):
            break
    return cols[order[keep]]


def stat_rows(D, rows):
    r = rows[(D.aug[rows] == 0) & (D.epoch[rows] % 2 == 0)]
    return r


def fit_svm(D, rows, cols, C, calibrate, groups=None, y=None):
    y = D.y if y is None else y
    X = D.X[np.ix_(rows, cols)]
    mu, sd = X.mean(0), X.std(0) + 1e-12
    X = (X - mu) / sd
    svm = LinearSVC(C=C, class_weight="balanced", dual="auto", max_iter=5000)
    if calibrate:
        cv = list(GroupKFold(3).split(X, y[rows], D.subj[rows]))
        m = CalibratedClassifierCV(svm, method="sigmoid", cv=cv).fit(X, y[rows])
    else:
        m = svm.fit(X, y[rows])
    return m, mu, sd


def person_scores(D, m, mu, sd, rows, cols, proba):
    X = (D.X[np.ix_(rows, cols)] - mu) / sd
    s = m.predict_proba(X) if proba else m.decision_function(X)
    if s.ndim == 1:
        s = np.c_[-s, s]
    return pd.DataFrame(s).groupby(D.subj[rows]).mean()


def inner_choice(D, train_people, y=None):
    y = D.y if y is None else y
    plab = dict(zip(D.people, D.plabel))
    tp = np.array(train_people)
    gkf = GroupKFold(5)
    scores = np.zeros((len(K_GRID), len(C_GRID)))
    for itr, ite in gkf.split(tp, groups=tp):
        trr, ter = D.rows(tp[itr], True), D.rows(tp[ite], False)
        cols_all = select(D.X, y, stat_rows(D, trr))
        for a, k in enumerate(K_GRID):
            cols = cols_all[:k]
            for b, C in enumerate(C_GRID):
                m, mu, sd = fit_svm(D, trr, cols, C, False, y=y)
                s = person_scores(D, m, mu, sd, ter, cols, False)
                pred = s.to_numpy().argmax(1)
                scores[a, b] += balanced_accuracy_score([plab[p] for p in s.index], pred) / 5
    a, b = np.unravel_index(np.argmax(scores), scores.shape)
    return K_GRID[a], C_GRID[b]


def outer_fold(D, train_people, test_people, fixed=None, y=None, cols_override=None):
    y = D.y if y is None else y
    k, C = fixed if fixed else inner_choice(D, train_people, y)
    trr, ter = D.rows(train_people, True), D.rows(test_people, False)
    cols = cols_override[:k] if cols_override is not None else select(D.X, y, stat_rows(D, trr))[:k]
    m, mu, sd = fit_svm(D, trr, cols, C, True, y=y)
    p = person_scores(D, m, mu, sd, ter, cols, True)
    return p, (k, C), list(D.names[cols[:20]])


def metrics(P, D):
    """P: DataFrame person x class probability (averaged over that person's epochs)."""
    plab = dict(zip(D.people, D.plabel))
    yt = np.array([plab[s] for s in P.index])
    pr = P.to_numpy()
    pr = pr / pr.sum(1, keepdims=True)
    pred = pr.argmax(1)
    out = {"n_people": int(len(yt)), "acc": accuracy_score(yt, pred), "bal_acc": balanced_accuracy_score(yt, pred),
           "f1_macro": f1_score(yt, pred, average="macro"), "mcc": matthews_corrcoef(yt, pred),
           "log_loss": log_loss(yt, np.clip(pr, 1e-6, 1), labels=list(range(pr.shape[1])))}
    if pr.shape[1] == 2:
        pos = 0  # paper: positive class = first named (AD, or FTD in FTD vs CN)
        ypos = (yt == pos).astype(int)
        out.update({"auc": roc_auc_score(ypos, pr[:, pos]), "sens": recall_score(ypos, pred == pos),
                    "spec": recall_score(1 - ypos, pred != pos), "brier": brier_score_loss(ypos, pr[:, pos]),
                    "f1_pos": f1_score(ypos, (pred == pos).astype(int))})
        rng = np.random.default_rng(0)
        aucs, accs, bals = [], [], []
        for _ in range(2000):
            i = rng.integers(0, len(yt), len(yt))
            accs.append(accuracy_score(yt[i], pred[i])); bals.append(balanced_accuracy_score(yt[i], pred[i]))
            if len(set(ypos[i])) == 2:
                aucs.append(roc_auc_score(ypos[i], pr[i, pos]))
        out["auc_ci95"] = list(np.percentile(aucs, [2.5, 97.5]))
        out["acc_ci95"] = list(np.percentile(accs, [2.5, 97.5]))
        out["bal_acc_ci95"] = list(np.percentile(bals, [2.5, 97.5]))
    else:
        out["auc_ovr_macro"] = roc_auc_score(yt, pr, multi_class="ovr", average="macro")
        out["brier_multi"] = float(np.mean(np.sum((pr - np.eye(pr.shape[1])[yt]) ** 2, 1)))
    out["chance_majority"] = max(Counter(yt).values()) / len(yt)
    return {k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else round(float(v), 4)) for k, v in out.items()}


def run_loso(D, jobs):
    t = time.time()
    res = Parallel(n_jobs=jobs)(delayed(outer_fold)(D, np.setdiff1d(D.people, [p]), np.array([p]))
                                for p in D.people)
    P = pd.concat([r[0] for r in res])
    choices = Counter(map(str, [r[1] for r in res]))
    feats = Counter(f for r in res for f in r[2])
    return {"metrics": metrics(P, D), "chosen_k_C": dict(choices),
            "top_features_most_often_in_top20": feats.most_common(25),
            "per_person_prob_first_class": P[0].div(P.sum(1)).round(4).to_dict(),
            "minutes": round((time.time() - t) / 60, 1)}


def run_nested(D, jobs, repeats=3):
    out = []
    for r in range(repeats):
        skf = StratifiedKFold(5, shuffle=True, random_state=r)
        splits = list(skf.split(D.people, D.plabel))
        res = Parallel(n_jobs=jobs)(delayed(outer_fold)(D, D.people[tr], D.people[te]) for tr, te in splits)
        out.append(metrics(pd.concat([x[0] for x in res]), D))
    keys = [k for k in out[0] if not isinstance(out[0][k], list)]
    return {"mean": {k: round(float(np.mean([o[k] for o in out])), 4) for k in keys},
            "std": {k: round(float(np.std([o[k] for o in out])), 4) for k in keys}, "repeats": out}


def run_perm(D, jobs, fixed, n_perm):
    def one(seed):
        rng = np.random.default_rng(seed)
        plab = D.plabel if seed == 0 else rng.permutation(D.plabel)
        ymap = dict(zip(D.people, plab))
        y = np.array([ymap[s] for s in D.subj])
        skf = StratifiedKFold(5, shuffle=True, random_state=seed)
        Ps = [outer_fold(D, D.people[tr], D.people[te], fixed=fixed, y=y)[0] for tr, te in skf.split(D.people, plab)]
        P = pd.concat(Ps)
        yt = np.array([ymap[s] for s in P.index])
        return balanced_accuracy_score(yt, P.to_numpy().argmax(1))
    vals = Parallel(n_jobs=jobs)(delayed(one)(s) for s in range(n_perm + 1))
    obs, null = vals[0], np.array(vals[1:])
    return {"fixed_k_C": list(fixed), "observed_bal_acc_5fold": round(obs, 4), "null_mean": round(float(null.mean()), 4),
            "null_95th": round(float(np.percentile(null, 95)), 4), "n_perm": n_perm,
            "p_value": round(float((1 + (null >= obs).sum()) / (1 + n_perm)), 4)}


def run_leak_epoch(D, fixed):
    """Leaky on purpose: split EPOCHS, not people. Scored per epoch AND per person."""
    rows = np.where(D.aug == 0)[0]
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    pe, ye, se = [], [], []
    for tr, te in skf.split(rows, D.y[rows]):
        trr, ter = rows[tr], rows[te]
        cols = select(D.X, D.y, stat_rows(D, trr))[:fixed[0]]
        m, mu, sd = fit_svm(D, trr, cols, fixed[1], False)
        X = (D.X[np.ix_(ter, cols)] - mu) / sd
        pe.append(m.predict(X)); ye.append(D.y[ter]); se.append(D.subj[ter])
    pe, ye, se = map(np.concatenate, (pe, ye, se))
    return {"epoch_bal_acc": round(balanced_accuracy_score(ye, pe), 4),
            "person_majority_bal_acc": round(balanced_accuracy_score(
                pd.Series(ye).groupby(se).first(), pd.Series(pe).groupby(se).agg(lambda v: v.mode()[0])), 4)}


def run_leak_select(D, jobs, fixed):
    """Leaky on purpose: feature selection sees all people, then LOSO."""
    cols = select(D.X, D.y, stat_rows(D, np.arange(len(D.y))))
    res = Parallel(n_jobs=jobs)(delayed(outer_fold)(D, np.setdiff1d(D.people, [p]), np.array([p]), fixed=fixed,
                                                    cols_override=cols) for p in D.people)
    return {"fixed_k_C": list(fixed), "metrics": metrics(pd.concat([r[0] for r in res]), D)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["loso", "nested", "perm", "leak_epoch", "leak_select"])
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--source", default="clean", choices=["clean", "derivatives"])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--n_perm", type=int, default=100)
    ap.add_argument("--fixed", default="auto",
                    help="k,C for perm / leak parts; auto = the most common inner choice in the loso run "
                         "(falls back to the paper's k=100, C=1)")
    ap.add_argument("--outdir", type=Path, default=Path("results/curtin"))
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)
    out_path = a.outdir / f"{a.part}_{a.source}.json"
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for task in a.tasks:
        D = Data(Path(f"data/curtin/features_{a.source}.parquet"), task)
        if a.fixed == "auto":
            lp = a.outdir / f"loso_{a.source}.json"
            ch = json.loads(lp.read_text()).get(task, {}).get("chosen_k_C") if lp.exists() else None
            k, C = (ast.literal_eval(max(ch, key=ch.get)) if ch else (100, 1.0))
        else:
            k, C = a.fixed.split(",")
        fixed = (int(k), float(C))
        f = {"loso": lambda: run_loso(D, a.jobs), "nested": lambda: run_nested(D, a.jobs),
             "perm": lambda: run_perm(D, a.jobs, fixed, a.n_perm), "leak_epoch": lambda: run_leak_epoch(D, fixed),
             "leak_select": lambda: run_leak_select(D, a.jobs, fixed)}[a.part]
        res[task] = f()
        out_path.write_text(json.dumps(res, indent=1))
        m = res[task].get("metrics", res[task])
        print(task, {kk: m[kk] for kk in list(m)[:6]} if isinstance(m, dict) else m, flush=True)
