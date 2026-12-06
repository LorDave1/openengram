"""Step 2 of the Curtin 2026 replication: 10 s epochs -> 1,596 features per epoch.

Paper (arXiv:2609.22092), selected pipeline:
  10 s epochs, 50 % overlap; reject epochs with peak-to-peak > 150 uV on any channel or
  log-variance > 3.5 SD from the person's median; training-only augmentation = one extra
  copy of each epoch with channel gains ~ U(0.95, 1.05) plus Gaussian noise
  (SD = 0.01 x channel SD in that epoch), made BEFORE feature extraction.
  Features (1,596):
    spectral   14 per channel x 19 = 266  (Welch, Hann 4 s, 50 % overlap, nfft 1024)
    complexity 25 per channel x 19 = 475  (Hjorth, sample entropy m=2 r=0.2 SD,
                                           Higuchi FD kmax=8, multiscale entropy 1-5, ...)
    wPLI       171 pairs x 5 bands  = 855 (delta 0.5-4, theta 4-8, alpha 8-13,
                                           beta 13-30, low gamma 30-45 Hz)
The paper lists only part of the 14 spectral and 25 complexity features. Our choice for
the rest is marked "(our guess)" below; the counts match the paper exactly.

Augmented copies are computed for every person (fixed seed) and tagged aug=1; the
evaluation uses them only when that person is in the training part of a split.
"""
import argparse
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import antropy as ant
import mne
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, sosfiltfilt, welch
from scipy.stats import kurtosis, skew

SF = 250.0
EPOCH_S = 10.0
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
CH = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
      "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
IU = np.triu_indices(len(CH), 1)
SOS = {b: butter(4, f, btype="band", fs=SF, output="sos") for b, f in BANDS.items()}


def spectral(x):
    f, p = welch(x, fs=SF, window="hann", nperseg=int(4 * SF), noverlap=int(2 * SF), nfft=1024, axis=-1)
    tot_m = (f >= 0.5) & (f <= 45)
    tot = p[:, tot_m].sum(1)
    out = {}
    bp = {}
    for b, (lo, hi) in BANDS.items():
        m = (f >= lo) & (f < hi)
        bp[b] = p[:, m].sum(1)
        out[f"abs_{b}"] = np.log10(bp[b] + 1e-12)
        out[f"rel_{b}"] = bp[b] / tot
    pn = p[:, tot_m] / tot[:, None]
    out["spec_entropy"] = -(pn * np.log2(pn + 1e-20)).sum(1) / np.log2(tot_m.sum())
    am = (f >= 8) & (f <= 13)
    out["alpha_peak"] = f[am][np.argmax(p[:, am], axis=1)]
    out["theta_alpha"] = bp["theta"] / bp["alpha"]
    out["slow_fast"] = (bp["delta"] + bp["theta"]) / (bp["alpha"] + bp["beta"])
    return out  # 14


def coarse(x, s):
    n = len(x) // s
    return x[:n * s].reshape(n, s).mean(1)


def complexity(x):
    keys = ["hj_activity", "hj_mobility", "hj_complexity", "sampen", "higuchi",
            "mse1", "mse2", "mse3", "mse4", "mse5",
            # (our guess) for the 15 the paper does not itemise:
            "perm3", "perm4", "perm5", "svd_ent", "app_ent", "katz", "petrosian", "dfa", "lzc",
            "skew", "kurt", "line_len", "zcr", "rms", "ptp"]
    out = {k: np.empty(len(x)) for k in keys}
    for i, s in enumerate(x):
        d1, d2 = np.diff(s), np.diff(s, 2)
        v0, v1, v2 = s.var(), d1.var(), d2.var()
        out["hj_activity"][i] = np.log10(v0)
        out["hj_mobility"][i] = np.sqrt(v1 / v0)
        out["hj_complexity"][i] = np.sqrt(v2 / v1) / np.sqrt(v1 / v0)
        out["higuchi"][i] = ant.higuchi_fd(s, kmax=8)
        r = 0.2 * s.std()  # r fixed from the original signal across scales (Costa et al.)
        for sc in range(1, 6):
            cs = coarse(s, sc)
            out[f"mse{sc}"][i] = _sampen(cs, r)
        out["sampen"][i] = out["mse1"][i]
        for o in (3, 4, 5):
            out[f"perm{o}"][i] = ant.perm_entropy(s, order=o, normalize=True)
        out["svd_ent"][i] = ant.svd_entropy(s, order=3, delay=1, normalize=True)
        out["app_ent"][i] = ant.app_entropy(s[::2], order=2)  # half-rate to keep it tractable
        out["katz"][i] = ant.katz_fd(s)
        out["petrosian"][i] = ant.petrosian_fd(s)
        out["dfa"][i] = ant.detrended_fluctuation(s)
        out["lzc"][i] = ant.lziv_complexity(s > np.median(s), normalize=True)
        out["skew"][i] = skew(s)
        out["kurt"][i] = kurtosis(s)
        out["line_len"][i] = np.log10(np.abs(d1).sum())
        out["zcr"][i] = np.mean(np.diff(np.sign(s - s.mean())) != 0)
        out["rms"][i] = np.log10(np.sqrt(np.mean(s ** 2)))
        out["ptp"][i] = np.log10(np.ptp(s))
    return out  # 25


def _sampen(s, r, m=2):
    """Sample entropy with an absolute tolerance r (antropy only takes r relative to SD)."""
    from antropy.entropy import _numba_sampen
    return _numba_sampen(np.ascontiguousarray(s, dtype=np.float64), order=m, r=r)


def wpli(x):
    out = {}
    for b, sos in SOS.items():
        z = hilbert(sosfiltfilt(sos, x, axis=-1), axis=-1)
        im = np.imag(z[IU[0]] * np.conj(z[IU[1]]))
        out[f"wpli_{b}"] = np.abs(im.sum(1)) / (np.abs(im).sum(1) + 1e-20)
    return out  # 5 x 171


def epoch_features(x):
    row = {}
    for k, v in {**spectral(x), **complexity(x)}.items():
        row.update({f"{k}_{c}": val for c, val in zip(CH, v)})
    pairs = [f"{CH[i]}-{CH[j]}" for i, j in zip(*IU)]
    for k, v in wpli(x).items():
        row.update({f"{k}_{p}": val for p, val in zip(pairs, v)})
    return row


def make_epochs(data):
    L = int(EPOCH_S * SF)
    starts = range(0, data.shape[1] - L + 1, L // 2)
    ep = np.stack([data[:, s:s + L] for s in starts])
    ptp = np.ptp(ep, axis=-1).max(1)
    lv = np.log(ep.var(-1).mean(1))
    keep = (ptp <= 150) & (np.abs(lv - np.median(lv)) <= 3.5 * lv.std())
    return ep[keep], int((~keep).sum())


def process(job):
    sid, group, path, seed = job
    warnings.filterwarnings("ignore")
    if str(path).endswith(".fif"):
        raw = mne.io.read_raw_fif(path, preload=True, verbose="error")
    else:  # dataset authors' preprocessed derivative: bring it to the same state
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
        raw.resample(SF, verbose="error")
        raw.filter(0.5, 45.0, verbose="error")
        raw.set_eeg_reference("average", verbose="error")
    raw.reorder_channels(CH)
    data = raw.get_data() * 1e6
    ep, n_rej = make_epochs(data)
    rng = np.random.default_rng(seed)
    rows = []
    for e, x in enumerate(ep):
        rows.append({"subject": sid, "group": group, "epoch": e, "aug": 0, **epoch_features(x)})
        g = rng.uniform(0.95, 1.05, size=(len(CH), 1))
        xa = g * x + rng.normal(0, 1, x.shape) * 0.01 * x.std(1, keepdims=True)
        rows.append({"subject": sid, "group": group, "epoch": e, "aug": 1, **epoch_features(xa)})
    df = pd.DataFrame(rows)
    df["n_rejected"] = n_rej
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["clean", "derivatives"], default="clean",
                    help="clean = our ASR+ICA of the raw data (paper); derivatives = dataset authors' cleaning")
    ap.add_argument("--root", type=Path, default=Path("data/ds004504"))
    ap.add_argument("--clean", type=Path, default=Path("data/curtin/clean"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    parts = pd.read_csv(a.root / "participants.tsv", sep="\t")
    jobs = []
    for k, r in enumerate(parts.itertuples()):
        sid = r.participant_id
        p = (a.clean / f"{sid}.fif") if a.source == "clean" else \
            (a.root / "derivatives" / sid / "eeg" / f"{sid}_task-eyesclosed_eeg.set")
        if p.exists():
            jobs.append((sid, r.Group, p, 1000 + k))
    with ProcessPoolExecutor(a.workers) as ex:
        df = pd.concat(list(ex.map(process, jobs)), ignore_index=True)
    feat = df.columns.difference(["subject", "group", "epoch", "aug", "n_rejected"])
    assert len(feat) == 1596, len(feat)
    df[feat] = df[feat].astype("float32")
    out = a.out or Path(f"data/curtin/features_{a.source}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print("saved", out, df.shape, df[df.aug == 0].groupby("group").subject.nunique().to_dict())
