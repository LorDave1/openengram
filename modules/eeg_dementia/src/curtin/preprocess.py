"""Step 1 of the Curtin 2026 replication: preprocess the RAW ds004504 recordings.

Paper: Wang, Madarasingha, Mahmud, Krishna, Takechi (2026), "Leakage-Safe Empirical
Benchmarking of EEG-Based Machine Learning Pipelines for Dementia Classification",
arXiv:2609.22092. Their selected preprocessing (Sec. 3, Table 2 stage A, "ASR + ICA"):

  resample 500 -> 250 Hz; zero-phase FIR band-pass 0.5-45 Hz (no notch);
  bad channels: flatline > 5 s or correlation with neighbours < 0.80, spherical
  interpolation if at most two are bad (recording dropped otherwise);
  ASR burst cutoff 20 SD (max bad-window channel fraction 0.25);
  ICA with n_components = data rank, max_iter 1000, fixed seed; ICLabel removes
  eye / muscle / heart / line-noise / channel-noise components with p > 0.80;
  common average reference AFTER artifact correction.

Things the paper does not name, and what we chose:
  - ICA algorithm: extended Infomax (the one ICLabel was trained on).
  - Channel-correlation check: correlation of each channel with the average of the
    other channels' best-correlated 4, on 5 s windows; bad if the median is < 0.80.
  - ASR implementation: meegkit.asr (Python port of EEGLAB clean_rawdata ASR); asrpy
    does not run on numpy 2.x.
Output: data/curtin/clean/<sub>.fif (one per person), plus a log of what was removed.
"""
import argparse
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np

SF = 250.0
SEED = 97


def bad_channels(raw):
    x = raw.get_data()
    sf = raw.info["sfreq"]
    bads = []
    # flatline: any run > 5 s with (almost) no change
    d = np.abs(np.diff(x, axis=1)) < 1e-9
    for i, ch in enumerate(raw.ch_names):
        run, best = 0, 0
        for v in d[i]:
            run = run + 1 if v else 0
            best = max(best, run)
        if best > 5 * sf:
            bads.append(ch)
    # correlation check
    win = int(5 * sf)
    n = x.shape[1] // win
    meds = []
    for w in range(n):
        c = np.corrcoef(x[:, w * win:(w + 1) * win])
        np.fill_diagonal(c, np.nan)
        meds.append(np.nanmean(np.sort(np.nan_to_num(c, nan=-1), axis=1)[:, -4:], axis=1))
    med = np.median(np.array(meds), axis=0)
    bads += [ch for ch, m in zip(raw.ch_names, med) if m < 0.80 and ch not in bads]
    return bads


def process(job):
    sid, src, outdir = job
    warnings.filterwarnings("ignore")
    from meegkit.asr import ASR
    from mne_icalabel import label_components

    out = outdir / f"{sid}.fif"
    if out.exists():
        return json.loads((outdir / f"{sid}.json").read_text())
    raw = mne.io.read_raw_eeglab(src, preload=True, verbose="error")
    raw.set_montage("standard_1020", on_missing="ignore", verbose="error")
    raw.resample(SF, verbose="error")
    raw.filter(0.5, 45.0, method="fir", phase="zero", verbose="error")
    log = {"subject": sid}
    bads = bad_channels(raw)
    log["bad_channels"] = bads
    if len(bads) > 2:
        log["dropped"] = True
        (outdir / f"{sid}.json").write_text(json.dumps(log))
        return log
    if bads:
        raw.info["bads"] = bads
        raw.interpolate_bads(reset_bads=True, verbose="error")
    x = raw.get_data() * 1e6
    asr = ASR(sfreq=raw.info["sfreq"], cutoff=20, max_bad_chans=0.25)
    asr.fit(x)
    step = int(raw.info["sfreq"])  # stream 1 s blocks, as in meegkit's own example
    y = np.concatenate([asr.transform(x[:, i:i + step]) for i in range(0, x.shape[1], step)], axis=1)
    raw._data[:] = y * 1e-6
    rank = mne.compute_rank(raw, rank="info", verbose="error")["eeg"] if bads else len(raw.ch_names)
    # ICLabel expects average-referenced data for labelling; we label on an average-referenced
    # copy, then remove the same components from the data, then average-reference (paper order).
    ica = mne.preprocessing.ICA(n_components=min(rank, len(raw.ch_names) - len(bads)) if bads else None,
                                method="infomax", fit_params=dict(extended=True),
                                max_iter=1000, random_state=SEED, verbose="error")
    ref = raw.copy().set_eeg_reference("average", verbose="error")
    ica.fit(ref, verbose="error")
    lab = label_components(ref, ica, method="iclabel")
    drop_cls = {"eye blink", "muscle artifact", "heart beat", "line noise", "channel noise"}
    excl = [i for i, (l, p) in enumerate(zip(lab["labels"], lab["y_pred_proba"]))
            if l in drop_cls and p > 0.80]
    log["ica_removed"] = [(i, lab["labels"][i], float(lab["y_pred_proba"][i])) for i in excl]
    log["n_components"] = int(ica.n_components_)
    ica.exclude = excl
    clean = ica.apply(ref.copy(), verbose="error")
    clean.set_eeg_reference("average", verbose="error")
    clean.save(out, overwrite=True, verbose="error")
    (outdir / f"{sid}.json").write_text(json.dumps(log))
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("data/ds004504"))
    ap.add_argument("--out", type=Path, default=Path("data/curtin/clean"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    subs = sorted(p.name for p in a.root.glob("sub-*"))
    jobs = [(s, a.root / s / "eeg" / f"{s}_task-eyesclosed_eeg.set", a.out) for s in subs]
    with ProcessPoolExecutor(a.workers) as ex:
        logs = list(ex.map(process, jobs))
    (a.out / "_log.json").write_text(json.dumps(logs, indent=1))
    print("dropped:", [l["subject"] for l in logs if l.get("dropped")])
    print("interpolated:", {l["subject"]: l["bad_channels"] for l in logs if l["bad_channels"] and not l.get("dropped")})
    print("mean ICs removed:", np.mean([len(l.get("ica_removed", [])) for l in logs if not l.get("dropped")]))
