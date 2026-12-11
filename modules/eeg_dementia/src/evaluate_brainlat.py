"""BrainLat (Argentina + Chile, 128-ch Biosemi) as more people for AD, FTD and healthy.

Question: ds004504 (Athens) has only 23 FTD people and AD vs FTD is at chance. BrainLat adds
35 AD, 19 bvFTD and 46 healthy, eyes-closed rest, from two new sites. Does it help, and does a
model trained at one site work at another?

Inputs (features_harmonized.py --hf 40 --datasets brainlat ds004504):
  data/features_harmonized_hf40_brainlat.parquet, data/features_harmonized_hf40_ds004504.parquet
  data/brainlat/<group>/Demographics_*_EEG_data.csv (for the age/sex baseline)

Conventions as in evaluate_ds005048.py: balanced accuracy is the main number, one probability
per person (mean over windows), every split is by person, bootstrap AUC intervals. Each feature
is z-scored within its own dataset over everybody in it (AD + FTD + healthy), without labels.
For each task, label 1 = the first group named (AD vs HC: AD; FTD vs HC: FTD; AD vs FTD: AD).

Parts (one JSON each in results/brainlat/, overwritten on every run):
  demog   people per group and site, age/sex per group, age+sex-only baseline
  B1      within BrainLat: nested CV (5 folds x 3 repeats, inner 3-fold model choice)
  B2      within BrainLat, across its sites: train Argentina -> test Chile, and back
  B3      across datasets, no tuning on the test side: ds004504 -> BrainLat, and back
  B4      ds004504 nested CV with / without all BrainLat people added to training
          (the main question: does AD vs FTD on ds004504 improve?), and the reverse
  B5      paired comparison with fixed linear models, 20 repeats, same folds (pooled - alone)
  B6      permutation test within BrainLat (shuffled diagnoses)
  B7      site check: can the EEG tell which site a healthy person was recorded at?
  B8      which feature families separate the groups inside BrainLat (logistic regression on one
          family at a time, 5-fold x 5 repeats). In BrainLat the patients' files are a different
          processing version ("rs-HEP") from the controls' ("rs"); a family that separates patients
          from controls almost perfectly, while not doing so in ds004504, is picking up that
          difference rather than the disease.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
import evaluate_ds005048 as E  # noqa: E402

E.TRAIN_EVERY["brainlat"] = 4  # ~10 min recordings, like ds004504: every 4th 2 s-step window
TASKS = {"AD_vs_HC": ("A", "C"), "FTD_vs_HC": ("F", "C"), "AD_vs_FTD": ("A", "F")}
DATASETS = ["ds004504", "brainlat"]
GROUP_DIRS = {"A": "1_AD", "F": "2_bvFTD", "C": "5_HC"}


def load_all(root, tag="_hf40"):
    dfs = []
    for ds in DATASETS:
        d = pd.read_parquet(root / f"features_harmonized{tag}_{ds}.parquet")
        if "site" not in d.columns:
            d.insert(1, "site", ds)
        d = d[d.group.isin(["A", "C", "F"])].reset_index(drop=True)
        feat = [c for c in d.columns if c not in E.META]
        for c in feat:
            if c.startswith(E.LOG_COLS):
                d[c] = np.log(d[c] + 1e-6)
        v = d[feat]
        d[feat] = ((v - v.mean()) / (v.std() + 1e-9)).astype("float32")  # per dataset, label-free
        dfs.append(d)
    return pd.concat(dfs, ignore_index=True)


class TaskData:
    """Same interface as evaluate_ds005048.Data, for one two-group task."""

    def __init__(self, full, task):
        pos, neg = TASKS[task]
        self.df = full[full.group.isin([pos, neg])].reset_index(drop=True)
        self.feat = [c for c in self.df.columns if c not in E.META]
        self.spec = np.array([c.startswith(E.SPECTRAL) for c in self.feat])
        self.X = self.df[self.feat].to_numpy(np.float32)
        self.y = (self.df.group == pos).astype(int).to_numpy()
        self.g = self.df.subject.to_numpy()
        self.ymap = dict(zip(self.g, self.y))

    def rows(self, dataset=None, site=None):
        m = np.ones(len(self.df), bool)
        if dataset:
            m &= (self.df.dataset == dataset).to_numpy()
        if site:
            m &= (self.df.site == site).to_numpy()
        return np.where(m)[0]

    def train_rows(self, rows):
        d = self.df.iloc[rows]
        keep = np.array([w % E.TRAIN_EVERY[ds] == 0 for ds, w in zip(d.dataset, d.window)])
        return rows[keep]


def relabel(res, task):
    """nested_cv names the classes AD/healthy; use the task's names."""
    pos, neg = task.split("_vs_")
    if "n_people" in res:
        res["n_people"] = {pos: res["n_people"]["AD"], neg: res["n_people"]["healthy"]}
        res["chance"] = {f"acc_always_{pos}": res["chance"]["acc_always_AD"], "bal_acc": 0.5, "auc": 0.5}
    return res


def demographics(root, full):
    """BrainLat Demographics CSVs (columns: path, id EEG, diagnosis, sex 0/1, Age, years_education),
    matched by ID to the people whose EEG was usable."""
    out = {"people_with_usable_eeg": full.groupby(["site", "group"]).subject.nunique().unstack(fill_value=0).to_dict("index")}
    d = pd.concat([pd.read_csv(next((root / "brainlat" / gd).glob("Demographics_*.csv"))).assign(g=g)
                   for g, gd in GROUP_DIRS.items()], ignore_index=True)
    have = set(full.loc[full.dataset == "brainlat", "subject"].str.replace("brainlat_", "", regex=False))
    d = d[d["id EEG"].isin(have)].reset_index(drop=True)
    out["n_matched"] = int(len(d))
    out["by_group"] = d.groupby("g").agg(n=("Age", "size"), age_mean=("Age", "mean"), age_sd=("Age", "std"),
                                         sex1_share=("sex", "mean"), education_years=("years_education", "mean")).round(1).to_dict("index")
    base = {}
    for task, (pos, neg) in TASKS.items():
        q = d[d.g.isin([pos, neg])].reset_index(drop=True)
        X = q[["Age", "sex"]].to_numpy(float)
        y = (q.g == pos).astype(int).to_numpy()
        plist = []
        for rep in range(10):
            pr = np.zeros(len(y))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
                pr[te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            plist.append(pd.Series(pr, index=range(len(y))))
        base[task] = E.summarize(plist, dict(enumerate(y)))
    out["age_sex_only"] = base
    return out


def external(D, tr, te):
    return {k: E.single(p, D.ymap) for k, p in E.fit_predict(D, tr, te).items()}


def site_check(full, repeats=5):
    """Healthy people only, label = site. If this is easy, site differences are large and
    pooled models can learn 'where' instead of 'what'."""
    out = {}
    for name, a, b in [("athens_vs_brainlat", "ds004504", "brainlat"),
                       ("argentina_vs_chile", "brainlat_AR", "brainlat_CL")]:
        col = "dataset" if name.startswith("athens") else "site"
        d = full[(full.group == "C") & full[col].isin([a, b])].reset_index(drop=True)
        D = TaskData.__new__(TaskData)
        D.df, D.feat = d, [c for c in d.columns if c not in E.META]
        D.spec = np.array([c.startswith(E.SPECTRAL) for c in D.feat])
        D.X = d[D.feat].to_numpy(np.float32)
        D.y = (d[col] == a).astype(int).to_numpy()
        D.g = d.subject.to_numpy(); D.ymap = dict(zip(D.g, D.y))
        D.train_rows = lambda rows, D=D: TaskData.train_rows(D, rows)
        res, ymap = E.fixed_cv(D, np.arange(len(d)), ["logreg_spectral", "logreg_all"], repeats)
        out[name] = {n: E.summarize(v, ymap) for n, v in res.items()}
        out[name]["note"] = ("features z-scored per dataset, so athens_vs_brainlat measures what is left "
                             "after removing each dataset's mean and spread")
    return out


FAMILIES = {"abs_power": ("abs_",), "rel_power_ratios_peak": ("rel_", "theta_alpha", "slow_fast", "peak_freq"),
            "spectral_entropy": ("spec_entropy",), "aperiodic_slope": ("aperiodic_slope",),
            "hjorth": ("hjorth_",), "coherence": ("coh_",), "wpli": ("wpli_",)}


def family_check(full, repeats=5):
    out = {}
    for task in TASKS:
        D = TaskData(full, task)
        out[task] = {}
        for ds in DATASETS:
            rows = D.rows(ds)
            res = {}
            for fam, pre in FAMILIES.items():
                cols = np.array([c.startswith(pre) for c in D.feat])
                D2 = TaskData.__new__(TaskData)
                D2.__dict__.update(D.__dict__)
                D2.spec = cols  # "logreg_spectral" then uses exactly this family
                r, ymap = E.fixed_cv(D2, rows, ["logreg_spectral"], repeats)
                m = E.summarize(r["logreg_spectral"], ymap)
                res[fam] = {"bal_acc": m["bal_acc"][0], "auc": m["auc"][0], "n_features": int(cols.sum())}
            out[task][ds] = res
    return out


PARTS = ["demog", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--outdir", type=Path, default=Path("results/brainlat"))
    ap.add_argument("--only", nargs="*", default=PARTS, choices=PARTS)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--linear-only", action="store_true",
                    help="nested CV chooses between the two logistic regressions only (no boosting). "
                         "Boosting takes ~6 min per fit on 4 cloud cores, so the full grid did not fit in a session.")
    a = ap.parse_args()
    if a.linear_only:
        E.MODEL_NAMES = ["logreg_spectral", "logreg_all"]
        _models = E.models
        E.models = lambda: {k: v for k, v in _models().items() if k in E.MODEL_NAMES}
    a.outdir.mkdir(parents=True, exist_ok=True)

    def save(part, val):  # merge per task, so running one --tasks at a time keeps the others
        f = a.outdir / f"{part}.json"
        old = json.loads(f.read_text()) if f.exists() and part not in ("demog", "B7", "B8") else {}
        old.update(val)
        f.write_text(json.dumps(old, indent=2, default=str))
        print(part, "saved", flush=True)

    full = load_all(a.data)
    if "demog" in a.only:
        save("demog", demographics(a.data, full))
    if "B7" in a.only:
        save("B7", site_check(full))
    if "B8" in a.only:
        save("B8", family_check(full))
    res = {p: {} for p in PARTS}
    for task in a.tasks:
        D = TaskData(full, task)
        S, L = D.rows("ds004504"), D.rows("brainlat")
        AR, CL = D.rows(site="brainlat_AR"), D.rows(site="brainlat_CL")
        if "B1" in a.only:
            res["B1"][task] = relabel(E.nested_cv(D, L), task)
        if "B2" in a.only:
            res["B2"][task] = {"train_AR_test_CL": external(D, AR, CL), "train_CL_test_AR": external(D, CL, AR)}
        if "B3" in a.only:
            res["B3"][task] = {"train_ds004504_test_brainlat": external(D, S, L),
                               "train_brainlat_test_ds004504": external(D, L, S)}
        if "B4" in a.only:
            res["B4"][task] = {"test_ds004504_alone": relabel(E.nested_cv(D, S), task),
                               "test_ds004504_plus_brainlat": relabel(E.nested_cv(D, S, extra_train_rows=L), task),
                               "test_brainlat_plus_ds004504": relabel(E.nested_cv(D, L, extra_train_rows=S), task)}
        if "B5" in a.only:
            res["B5"][task] = {"test_ds004504": E.paired(D, S, L), "test_brainlat": E.paired(D, L, S)}
        if "B6" in a.only:
            res["B6"][task] = E.permutation(D, L, n_perm=a.n_perm)
        for p in ["B1", "B2", "B3", "B4", "B5", "B6"]:
            if p in a.only:  # save after every task so a long run keeps partial results
                save(p, res[p])
