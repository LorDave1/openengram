"""v2 features on a harmonized pipeline, so different datasets can be compared or pooled.

Why: ds005048 (Tehran, 40 Hz auditory entrainment) differs from ds004504 (Athens,
resting eyes closed) in sampling rate (250 vs 500 Hz), high-pass (1 vs 0.5 Hz) and
channel names (T7/T8/P7/P8 vs T3/T4/T5/T6). Here every recording is
  1) renamed to the old 10-20 names and put in one channel order,
  2) re-referenced to the average of the 19 channels,
  3) band-passed 1-45 Hz and resampled to 250 Hz,
then cut into 4 s windows (2 s step) and passed to the same `window_features` as v2.

For ds005048, each window is tagged with the part of the task it falls in
(`rest` = the 20 s silences between stimuli, `stim` = 40 Hz sound on). Windows
that straddle a boundary are dropped. The first 2 s of each segment are skipped
so the brain's response to the sound switching on/off does not leak in.

Groups: A = Alzheimer's (ds005048: "Mild AD" or "Moderate AD"), C = healthy,
F = FTD (ds004504 only), M = MCI (ds005048 only). Unlabeled people are dropped.
"""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features_v2 import STEP_S, WIN_S, window_features  # noqa: E402

CH_ORDER = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2",
            "F7", "F8", "T3", "T4", "T5", "T6", "Fz", "Cz", "Pz"]
RENAME = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
SF = 250.0
SKIP_S = 2.0
GROUP_MAP = {"Mild AD": "A", "Moderate AD": "A", "Normal": "C", "MCI": "M", "A": "A", "C": "C", "F": "F"}
DATASETS = {
    "ds004504": ("derivatives/{sid}/eeg/{sid}_task-eyesclosed_eeg.set", None),
    "ds006036": ("derivatives/eeglab/{sid}/eeg/{sid}_task-photomark_eeg.set", None),
    "ds005048": ("{sid}/eeg/{sid}_task-40HzAuditoryEntrainment_eeg.set",
                 "{sid}/eeg/{sid}_task-40HzAuditoryEntrainment_events.tsv"),
}


def load(path):
    warnings.filterwarnings("ignore")
    raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
    raw.rename_channels({k: v for k, v in RENAME.items() if k in raw.ch_names})
    raw.reorder_channels(CH_ORDER)
    # ds005048 comes average-referenced; ds004504/ds006036 do not (their channel mean is far
    # from zero, consistent with the A1-A2 reference the authors describe). Connectivity
    # features depend strongly on the reference, so put everybody on the average reference.
    raw.set_eeg_reference("average", verbose="error")
    raw.filter(1.0, 45.0, verbose="error")
    if raw.info["sfreq"] != SF:
        raw.resample(SF, verbose="error")
    return raw.get_data() * 1e6  # volts -> microvolts


def segments(n, events):
    """List of (start, stop, label) in samples."""
    if events is None:
        return [(0, n, "rest")]
    ev = pd.read_csv(events, sep="\t")
    out = []
    for r in ev.itertuples():
        lab = {"Rest": "rest", "Stimulus": "stim"}[r.trial_type]
        s = int((r.onset + SKIP_S) * SF)
        e = min(int((r.onset + r.duration) * SF), n)
        out.append((s, e, lab))
    return out


def process(job):
    ds, sid, group, path, events = job
    data = load(path)
    iu = np.triu_indices(len(CH_ORDER), 1)
    pairs = [f"{CH_ORDER[i]}-{CH_ORDER[j]}" for i, j in zip(*iu)]
    win, step = int(WIN_S * SF), int(STEP_S * SF)
    rows, w = [], 0
    for s0, e0, lab in segments(data.shape[1], events):
        for s in range(s0, e0 - win + 1, step):
            per_ch, conn = window_features(data[:, s:s + win], SF, iu)
            row = {"dataset": ds, "subject": f"{ds}_{sid}", "group": group, "segment": lab, "window": w}
            for k, v in per_ch.items():
                row.update({f"{k}_{c}": val for c, val in zip(CH_ORDER, v)})
            for k, v in conn.items():
                row.update({f"{k}_{p}": val for p, val in zip(pairs, v)})
            rows.append(row); w += 1
    return pd.DataFrame(rows)


def jobs_for(ds, root):
    pat, evpat = DATASETS[ds]
    parts = pd.read_csv(root / "participants.tsv", sep="\t")
    for r in parts.itertuples():
        g = GROUP_MAP.get(str(r.Group))
        if g is None:
            continue
        yield (ds, r.participant_id, g, root / pat.format(sid=r.participant_id),
               root / evpat.format(sid=r.participant_id) if evpat else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ds005048", "ds004504", "ds006036"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    for ds in a.datasets:
        jobs = list(jobs_for(ds, a.data / ds))
        with ProcessPoolExecutor(a.workers) as ex:
            dfs = list(ex.map(process, jobs))
        df = pd.concat(dfs, ignore_index=True)
        num = df.columns.difference(["dataset", "subject", "group", "segment", "window"])
        df[num] = df[num].astype("float32")
        out = a.data / f"features_harmonized_{ds}.parquet"
        df.to_parquet(out)
        print("saved", out, df.shape, df.groupby("group").subject.nunique().to_dict(), flush=True)
