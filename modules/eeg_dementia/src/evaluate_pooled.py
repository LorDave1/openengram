"""One multi-site training set from every open EEG dataset we have: does pooling beat one dataset?

Datasets (features_harmonized.py --hf 40): ds004504 (Athens: 36 AD, 23 FTD, 29 healthy),
BrainLat (Argentina 16/13/19, Chile 19/6/13), ds005048 rest windows (Tehran: 17 AD, 10 healthy).
Tehran has no FTD, so it only enters AD vs healthy.

One row per person: the median over windows of each v2 feature. Everything else is fitted on
training people only, except the label-free per-site z-score (see below).

Removing scale and site
  recording normalization  the person's mean log absolute power (all channels and bands) is
             subtracted from the abs_* features. This is identical to dividing the whole signal by
             one number, so it removes any constant amplitude scale, including the ~16x between
             BrainLat patients and controls. All other features are scale-free already.
             "raw" below means without this step.
  none       recording normalization only
  zsite      each feature z-scored within its site over everybody there, without labels
             (transductive: the test people's features, never their labels, set the site mean)
  combat     ComBat (Johnson 2007; empirical-Bayes site mean and variance), with diagnosis as a
             protected covariate, fitted on training people only. Test people get their site's
             training correction. A site absent from training is aligned label-free to the pool.

BrainLat patients and controls also differ in processing version (rs-HEP vs rs), which is the same
split as the diagnosis. No harmonization can separate the two, so patient-vs-healthy scores *on*
BrainLat are not evidence of disease signal. The clean tests are the ones on ds004504 and ds005048.

Parts (one JSON each in results/pooled/):
  confounds  site-only, age+sex-only, amplitude-only (raw and normalized), same folds as the model
  site       can the features tell the site of healthy people, before and after harmonization?
  main       nested CV on the pool, scored per site, against training on that dataset alone,
             same test people and same folds
  lodo       leave one dataset out / leave one site out
  curve      learning curve on ds004504: how much do its own people help, how much do outside ones?
  windows    the module's earlier v2 protocol (one row per 4 s window, linear models, 5 folds x 3
             repeats) on ds004504, alone and with everybody else added to training, so the
             result can be compared with the numbers reported before
  perm       permutation test of the pooled model, labels shuffled within each site
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

META = ["dataset", "site", "subject", "group", "segment", "window"]
SPECTRAL = ("rel_", "theta_alpha", "slow_fast", "peak_freq")
LOG_COLS = ("rel_", "theta_alpha", "slow_fast")
TASKS = {"AD_vs_HC": ("A", "C"), "AD_vs_FTD": ("A", "F"), "FTD_vs_HC": ("F", "C")}
SITES = {"ds004504": "Athens", "ds005048": "Tehran", "brainlat_AR": "Argentina", "brainlat_CL": "Chile"}
HARM = ["none", "zsite", "combat"]
GRID = [(fs, c) for fs in ("spectral", "all") for c in (0.001, 0.01, 0.1)]


def person_table(root, datasets):
    """One row per person: median of each feature over that person's (rest) windows."""
    out = []
    for ds in datasets:
        d = pd.read_parquet(root / f"features_harmonized_hf40_{ds}.parquet")
        if "site" not in d.columns:
            d["site"] = ds
        d = d[d.group.isin(["A", "C", "F"]) & (d.segment == "rest")]
        feat = [c for c in d.columns if c not in META]
        g = d.groupby("subject")
        t = g[feat].median()
        for c in feat:
            if c.startswith(LOG_COLS):
                t[c] = np.log(t[c] + 1e-6)
        t = t.copy().assign(site=g.site.first().map(SITES), group=g.group.first(), dataset=ds)
        out.append(t)
    return pd.concat(out).reset_index().copy()


def demographics(root, df):
    """Age and sex (1 = male) per person, aligned to df. BrainLat sex is coded 0/1 in its CSVs."""
    rows = {}
    for ds in ("ds004504", "ds005048"):
        p = pd.read_csv(root / ds / "participants.tsv", sep="\t")
        for r in p.itertuples():
            rows[f"{ds}_{r.participant_id}"] = (float(r.Age), float(str(r.Gender)[0] == "M"))
    for f in (root / "brainlat").glob("*/Demographics_*.csv"):
        for _, r in pd.read_csv(f).iterrows():
            rows[f"brainlat_{r['id EEG']}"] = (float(r["Age"]), float(r["sex"]))
    return np.array([rows.get(s, (np.nan, np.nan)) for s in df.subject])


def combat_fit(X, site, cov):
    """ComBat with empirical-Bayes priors (Johnson et al. 2007). cov: protected covariates."""
    sites = np.unique(site)
    B = (site[:, None] == sites[None]).astype(float)
    design = np.c_[B, cov]
    beta = np.linalg.lstsq(design, X, rcond=None)[0]
    nb = B.sum(0)
    grand = (nb / nb.sum()) @ beta[:len(sites)]
    sd = np.sqrt(((X - design @ beta) ** 2).mean(0)) + 1e-9
    Z = (X - grand - cov @ beta[len(sites):]) / sd
    par = {}
    for i, s in enumerate(sites):
        z = Z[site == s]
        n, gh, dh = len(z), z.mean(0), z.var(0, ddof=1) + 1e-9
        gbar, t2 = gh.mean(), gh.var() + 1e-9
        m, v = dh.mean(), dh.var() + 1e-9
        a, b = (2 * v + m ** 2) / v, (m * v + m ** 3) / v
        gs, ds = gh, dh
        for _ in range(100):
            g2 = (n * t2 * gh + ds * gbar) / (n * t2 + ds)
            d2 = (b + 0.5 * ((z - g2) ** 2).sum(0)) / (n / 2 + a - 1)
            done = max(np.abs(g2 - gs).max(), np.abs(d2 - ds).max()) < 1e-4
            gs, ds = g2, d2
            if done:
                break
        par[s] = (gs, np.sqrt(ds))
    return {"grand": grand, "sd": sd, "par": par}


def combat_apply(m, X, site):
    """Diagnosis is not used here. Unseen sites: label-free alignment of mean and spread."""
    Z = (X - m["grand"]) / m["sd"]
    out = np.empty_like(Z)
    for s in np.unique(site):
        i = site == s
        g, d = m["par"][s] if s in m["par"] else (Z[i].mean(0), Z[i].std(0) + 1e-9)
        out[i] = (Z[i] - g) / d
    return out


class Pool:
    def __init__(self, df, task, rec_norm=True):
        pos, neg = TASKS[task]
        # zsite statistics use everybody at the site for this task, no labels
        self.df = df = df[df.group.isin([pos, neg])].reset_index(drop=True)
        self.df = df = df[df.groupby("site").group.transform("nunique") == 2].reset_index(drop=True)
        feat = [c for c in df.columns if c not in META]
        X = df[feat].to_numpy(float, copy=True)
        ab = np.array([c.startswith("abs_") for c in feat])
        self.amp = X[:, ab].mean(1)
        if rec_norm:
            X[:, ab] -= self.amp[:, None]
        self.X, self.y = X, (df.group == pos).astype(int).to_numpy()
        self.site, self.ds = df.site.to_numpy(), df.dataset.to_numpy()
        self.spec = np.array([c.startswith(SPECTRAL) for c in feat])
        self.Z = np.empty_like(X)
        for s in np.unique(self.site):
            i = self.site == s
            self.Z[i] = (X[i] - X[i].mean(0)) / (X[i].std(0) + 1e-9)

    def strata(self):
        return np.array([f"{s}{y}" for s, y in zip(self.site, self.y)])


def harmonize(P, tr, te, how, y):
    if how == "zsite":
        return P.Z[tr], P.Z[te]
    if how == "combat":
        m = combat_fit(P.X[tr], P.site[tr], y[tr][:, None].astype(float))
        return combat_apply(m, P.X[tr], P.site[tr]), combat_apply(m, P.X[te], P.site[te])
    return P.X[tr], P.X[te]


def weights(site, y):
    """Class-balanced within every site, so 'which site' carries no information about the label."""
    k = pd.Series([f"{s}{v}" for s, v in zip(site, y)])
    w = 1 / k.map(k.value_counts()).to_numpy()
    return w * pd.Series(site).map(pd.Series(site).value_counts()).to_numpy() / 2


def fit_score(P, tr, te, how, fs, c, y):
    a, b = harmonize(P, tr, te, how, y)
    if fs == "spectral":
        a, b = a[:, P.spec], b[:, P.spec]
    sc = StandardScaler().fit(a)
    m = LogisticRegression(C=c, max_iter=2000).fit(sc.transform(a), y[tr], sample_weight=weights(P.site[tr], y[tr]))
    return m.predict_proba(sc.transform(b))[:, 1]


def site_auc(y, p, site):
    """Within-site AUC averaged over sites, weighted by people. A model that only knows the site
    gives everybody at a site the same score, so it gets exactly 0.5."""
    a = [(roc_auc_score(y[site == s], p[site == s]), (site == s).sum()) for s in np.unique(site)
         if len(np.unique(y[site == s])) == 2]
    return float(np.average([v for v, _ in a], weights=[n for _, n in a]))


def choose(P, tr, hows, y, seed):
    """Inner 3-fold choice of harmonization, feature set and C, on training people only."""
    st = np.array([f"{s}{v}" for s, v in zip(P.site[tr], y[tr])])
    oof = {(h, fs, c): np.zeros(len(tr)) for h in hows for fs, c in GRID}
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(tr, st):
        for k in oof:
            oof[k][b] = fit_score(P, tr[a], tr[b], k[0], k[1], k[2], y)
    return max(oof, key=lambda k: site_auc(y[tr], oof[k], P.site[tr]))


def score(y, p, site):
    pred = (p > 0.5).astype(int)
    return {"bal_acc": balanced_accuracy_score(y, pred), "auc": roc_auc_score(y, p),
            "within_site_auc": site_auc(y, p, site), "brier": brier_score_loss(y, p),
            "sens": float(pred[y == 1].mean()), "spec": float(1 - pred[y == 0].mean())}


def boot_ci(y, p, n=2000):
    rng = np.random.default_rng(0)
    i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
    b = [roc_auc_score(np.r_[np.ones(len(i1)), np.zeros(len(i0))],
                       np.r_[p[rng.choice(i1, len(i1))], p[rng.choice(i0, len(i0))]]) for _ in range(n)]
    return [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]


def summary(y, plist, site):
    m = pd.DataFrame([score(y, p, site) for p in plist])
    out = {k: [round(float(m[k].mean()), 3), round(float(m[k].std(ddof=0)), 3)] for k in m}
    out["auc_ci95"] = boot_ci(y, np.mean(plist, axis=0))
    out["n"] = [int(y.sum()), int((1 - y).sum())]
    return out


def outer_folds(P, rep):
    """Stratified by site and diagnosis. The same folds serve the pooled and single-dataset runs."""
    return list(StratifiedKFold(5, shuffle=True, random_state=rep).split(P.X, P.strata()))


def main_rep(P, rep, hows, y=None):
    """Out-of-fold predictions: {regime: p}. 'alone' trains on the test person's dataset only."""
    y = P.y if y is None else y
    res, picks = {}, []
    dsets = np.unique(P.ds)
    for tr, te in outer_folds(P, rep):
        for h in hows + ["nested"]:
            k = choose(P, tr, hows if h == "nested" else [h], y, 100 + rep)
            if h == "nested":
                picks.append("/".join(map(str, k)))
            res.setdefault(f"pooled_{h}", np.zeros(len(y)))[te] = fit_score(P, tr, te, *k, y)
        for d in dsets:
            trd, ted = tr[P.ds[tr] == d], te[P.ds[te] == d]
            k = choose(P, trd, hows, y, 100 + rep)
            res.setdefault("alone_nested", np.zeros(len(y)))[ted] = fit_score(P, trd, ted, *k, y)
    return res, picks


def part_main(P, reps, jobs):
    runs = Parallel(jobs)(delayed(main_rep)(P, r, HARM) for r in range(reps))
    out = {"picks_nested": pd.Series(sum([r[1] for r in runs], [])).value_counts().to_dict()}
    masks = {"all": np.ones(len(P.y), bool), **{d: P.ds == d for d in np.unique(P.ds)}}
    for nm, m in masks.items():
        out[nm] = {k: summary(P.y[m], [r[0][k][m] for r in runs], P.site[m]) for k in runs[0][0]}
        d = [{k: v - score(P.y[m], r[0]["alone_nested"][m], P.site[m])[k]
              for k, v in score(P.y[m], r[0]["pooled_nested"][m], P.site[m]).items()} for r in runs]
        out[nm]["pooled_minus_alone"] = {k: [round(float(np.mean([x[k] for x in d])), 3),
                                             round(float(np.std([x[k] for x in d])), 3)] for k in d[0]}
        # people-level uncertainty of the difference: bootstrap people, repeat-averaged predictions
        a, b = (np.mean([r[0][k][m] for r in runs], axis=0) for k in ("alone_nested", "pooled_nested"))
        y, rng = P.y[m], np.random.default_rng(0)
        i1, i0 = np.where(y == 1)[0], np.where(y == 0)[0]
        bs = []
        for _ in range(2000):
            i = np.r_[rng.choice(i1, len(i1)), rng.choice(i0, len(i0))]
            bs.append([roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]),
                       balanced_accuracy_score(y[i], b[i] > .5) - balanced_accuracy_score(y[i], a[i] > .5)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        out[nm]["pooled_minus_alone"]["people_bootstrap_ci95"] = {
            "auc": [round(float(lo[0]), 3), round(float(hi[0]), 3)],
            "bal_acc": [round(float(lo[1]), 3), round(float(hi[1]), 3)]}
    return out


def part_confounds(P, dem, reps):
    S = (P.site[:, None] == np.unique(P.site)[None]).astype(float)
    dem = np.where(np.isnan(dem), np.nanmean(dem, 0), dem)
    A = P.amp[:, None]
    An = np.zeros_like(A)  # recording normalization makes the overall amplitude a constant
    sets = {"site_only": S, "age_sex_only": dem, "site_age_sex": np.c_[S, dem],
            "amplitude_only_raw": A, "amplitude_and_site_raw": np.c_[S, A, S * A],
            "amplitude_only_after_normalization": An}
    out = {}
    for k, F in sets.items():
        ps = []
        for r in range(reps):
            p = np.zeros(len(P.y))
            for tr, te in outer_folds(P, r):
                sc = StandardScaler().fit(F[tr])
                p[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                    sc.transform(F[tr]), P.y[tr]).predict_proba(sc.transform(F[te]))[:, 1]
            ps.append(p)
        out[k] = {nm: summary(P.y[m], [p[m] for p in ps], P.site[m])
                  for nm, m in {"all": np.ones(len(P.y), bool), **{d: P.ds == d for d in np.unique(P.ds)}}.items()}
    return out


def part_site(df, reps):
    """Healthy people only, label = site. Balanced accuracy, chance = 1 / number of sites."""
    d = df[df.group == "C"].reset_index(drop=True)
    out = {}
    for rn in (False, True):
        P = Pool(df[df.group.isin(["A", "C"])], "AD_vs_HC", rec_norm=rn)
        hc = np.where(P.y == 0)[0]
        s = P.site[hc]
        for how in (HARM if rn else ["none"]):
            ac = []
            for r in range(reps):
                pr = np.empty(len(hc), dtype=object)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=r).split(hc, s):
                    a, b = harmonize(P, hc[tr], hc[te], how, P.y)
                    sc = StandardScaler().fit(a)
                    pr[te] = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(
                        sc.transform(a), s[tr]).predict(sc.transform(b))
                ac.append(balanced_accuracy_score(s, pr.astype(str)))
            out[("normalized_" if rn else "raw_") + how] = [round(float(np.mean(ac)), 3), round(float(np.std(ac)), 3)]
    out["chance"] = round(1 / d.site.nunique(), 3)
    out["n_healthy"] = d.site.value_counts().to_dict()
    return out


def part_lodo(P):
    out = {}
    for col, name in ((P.ds, "dataset"), (P.site, "site")):
        for v in np.unique(col):
            te, tr = np.where(col == v)[0], np.where(col != v)[0]
            if len(tr) == 0:
                continue
            r = {}
            for h in HARM + ["nested"]:
                k = choose(P, tr, HARM if h == "nested" else [h], P.y, 0)
                r[h] = summary(P.y[te], [fit_score(P, tr, te, *k, P.y)], P.site[te])
                r[h]["picked"] = "/".join(map(str, k))
            out[f"leave_out_{name}_{v}"] = r
    return out


def curve_rep(P, rep, home, fracs):
    rng = np.random.default_rng(rep)
    H, O = np.where(P.ds == home)[0], np.where(P.ds != home)[0]
    res = {}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=rep).split(H, P.y[H]):
        tr, te = H[a], H[b]
        for f in fracs:
            sub = np.concatenate([rng.permutation(tr[P.y[tr] == c])[:round(f * (P.y[tr] == c).sum())] for c in (0, 1)])
            for nm, t in (("home", sub), ("home+outside", np.r_[sub, O])):
                if len(t) == 0:
                    continue
                k = f"{nm}_{f}"
                # fixed model (zsite, all features, C = 0.01): the curve is about people, not tuning
                res.setdefault(k, np.full(len(P.y), np.nan))[te] = fit_score(P, t, te, "zsite", "all", 0.01, P.y)
    return {k: v[H] for k, v in res.items()}


def part_curve(P, reps, jobs, home="ds004504", fracs=(0, 0.25, 0.5, 0.75, 1.0)):
    runs = Parallel(jobs)(delayed(curve_rep)(P, r, home, fracs) for r in range(reps))
    H = P.ds == home
    out = {"n_home_train_at_1.0": int(round(H.sum() * 0.8)), "n_outside": int((~H).sum())}
    out.update({k: summary(P.y[H], [r[k] for r in runs], P.site[H]) for k in runs[0]})
    return out


def perm_one(P, how, reps, seed):
    y = P.y.copy()
    if seed is not None:
        rng = np.random.default_rng(seed)
        for s in np.unique(P.site):
            i = np.where(P.site == s)[0]
            y[i] = rng.permutation(y[i])
    r = []
    for rep in range(reps):
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(
                P.X, [f"{s}{v}" for s, v in zip(P.site, y)]):
            p[te] = fit_score(P, tr, te, how, "all", 0.01, y)
        r.append(site_auc(y, p, P.site))
    return float(np.mean(r))


def part_perm(P, n, jobs, how="combat", reps=3):
    obs = perm_one(P, how, reps, None)
    null = np.array(Parallel(jobs)(delayed(perm_one)(P, how, reps, s) for s in range(n)))
    return {"model": f"{how}, all features, C=0.01", "n_perm": n, "within_site_auc": round(obs, 3),
            "null_mean": round(float(null.mean()), 3),
            "null_95": [round(float(v), 3) for v in np.percentile(null, [2.5, 97.5])],
            "p": round(float((1 + (null >= obs).sum()) / (1 + n)), 4)}


def windows_cv(D, H, extra):
    """Linear models only, as in the BrainLat evaluation. Set here so it also holds in worker processes."""
    import evaluate_ds005048 as E
    E.TRAIN_EVERY["brainlat"] = 4
    E.MODEL_NAMES = ["logreg_spectral", "logreg_all"]
    allm = E.models()
    E.models = lambda: {k: allm[k] for k in E.MODEL_NAMES}
    return E.nested_cv(D, H, extra)


def part_windows(root, datasets, task, home="ds004504"):
    """evaluate_ds005048.nested_cv unchanged, on recording-normalized, per-site z-scored windows."""
    import evaluate_ds005048 as E
    pos, neg = TASKS[task]
    dfs = []
    for ds in datasets:
        d = pd.read_parquet(root / f"features_harmonized_hf40_{ds}.parquet")
        if "site" not in d.columns:
            d["site"] = ds
        d = d[d.group.isin([pos, neg]) & (d.segment == "rest")]
        if d.group.nunique() < 2:
            continue
        d = d.reset_index(drop=True)
        feat = [c for c in d.columns if c not in META]
        V = d[feat].to_numpy(np.float32, copy=True)
        lg = np.array([c.startswith(LOG_COLS) for c in feat])
        ab = np.array([c.startswith("abs_") for c in feat])
        V[:, lg] = np.log(V[:, lg] + 1e-6)
        V[:, ab] -= pd.Series(V[:, ab].mean(1)).groupby(d.subject).transform("mean").to_numpy()[:, None]
        for i in d.groupby("site").indices.values():
            V[i] = (V[i] - V[i].mean(0)) / (V[i].std(0) + 1e-9)
        dfs.append(pd.concat([d[META], pd.DataFrame(V, columns=feat)], axis=1))
    D = E.Data.__new__(E.Data)
    D.df = pd.concat(dfs, ignore_index=True)
    D.feat = [c for c in D.df.columns if c not in META]
    D.spec = np.array([c.startswith(SPECTRAL) for c in D.feat])
    D.X = D.df[D.feat].to_numpy(np.float32)
    D.y, D.g = (D.df.group == pos).astype(int).to_numpy(), D.df.subject.to_numpy()
    D.ymap = dict(zip(D.g, D.y))
    H = np.where(D.df.dataset == home)[0]
    O = np.where(D.df.dataset != home)[0]
    # nested_cv labels its counts AD/healthy; here they mean first/second group of the task
    return dict(zip(("alone", "pooled"), Parallel(2)(delayed(windows_cv)(D, H, x) for x in (None, O))))


PARTS = ["confounds", "site", "main", "lodo", "curve", "windows", "perm"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--outdir", type=Path, default=Path("results/pooled"))
    ap.add_argument("--datasets", nargs="+", default=["ds004504", "brainlat", "ds005048"])
    ap.add_argument("--only", nargs="*", default=PARTS, choices=PARTS)
    ap.add_argument("--tasks", nargs="*", default=list(TASKS), choices=list(TASKS))
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--n-perm", type=int, default=500)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    a.outdir.mkdir(parents=True, exist_ok=True)

    def save(part, val):
        (a.outdir / f"{part}.json").write_text(json.dumps(val, indent=1))
        print(part, "saved", flush=True)

    df = person_table(a.data, a.datasets)
    print(df.groupby(["site", "group"]).size().unstack(fill_value=0), flush=True)
    if "windows" in a.only:
        save("windows", {t: part_windows(a.data, a.datasets, t) for t in a.tasks})
    if "site" in a.only:
        save("site", part_site(df, a.repeats))
    pools = {t: Pool(df, t) for t in a.tasks}
    fns = {"confounds": lambda P: part_confounds(P, demographics(a.data, P.df), a.repeats),
           "main": lambda P: part_main(P, a.repeats, a.jobs), "lodo": part_lodo,
           "curve": lambda P: part_curve(P, a.repeats, a.jobs), "perm": lambda P: part_perm(P, a.n_perm, a.jobs)}
    for part, fn in fns.items():
        if part in a.only:
            save(part, {t: fn(P) for t, P in pools.items() if len(np.unique(P.ds)) > 1})
