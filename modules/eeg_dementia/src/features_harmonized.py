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
F = FTD (ds004504 and brainlat), M = MCI (ds005048 only). Unlabeled people are dropped.

BrainLat (Synapse syn51549340, CC0; scripts/download_brainlat.py) is recorded with a
128-channel Biosemi cap, not the 19-electrode 10-20 cap. Its recordings are projected onto
the 19 10-20 positions with spherical-spline interpolation (MNE `interpolate_to`), then go
through the same steps as the others. The site (Argentina "AR" / Chile "CL") is kept in the
`site` column so evaluations can test for site effects. BrainLat was band-passed 0.5-40 Hz
by its authors, so use `--hf 40` for every dataset when BrainLat is compared or pooled.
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


BRAINLAT_GROUPS = {"1_AD": "A", "2_bvFTD": "F", "5_HC": "C"}
HF = 45.0  # low-pass edge (Hz), set from --hf


def read_eeglab(path):
    """Continuous recording; an epoched file is returned as a list of epochs (no window may
    cross an epoch boundary)."""
    try:
        raw = mne.io.read_raw_eeglab(path, preload=True, verbose="error")
        return raw, None
    except (TypeError, ValueError):
        ep = mne.read_epochs_eeglab(path, verbose="error")
        info = ep.info
        data = ep.get_data()
        raw = mne.io.RawArray(np.concatenate(list(data), axis=1), info, verbose="error")
        n = data.shape[2]
        return raw, [(i * n, (i + 1) * n) for i in range(len(data))]


def to_1020(raw):
    """Biosemi 128 (A1..D32) -> the 19 10-20 positions by spherical-spline interpolation."""
    biosemi = mne.channels.make_standard_montage("biosemi128")
    cap = [c for c in raw.ch_names if c in biosemi.ch_names]
    if len(cap) >= 100:  # Biosemi names: keep only cap electrodes (drops EXG/ECG), use standard positions
        raw.pick(cap)
        raw.set_montage(biosemi, verbose="error")
    elif raw.get_montage() is None:
        raise ValueError(f"unknown channel names, cannot place electrodes: {raw.ch_names[:8]}...")
    target = mne.channels.make_standard_montage("standard_1020")
    new = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
    pos = target.get_positions()["ch_pos"]
    ch_pos = {c: pos[new.get(c, c)] for c in CH_ORDER}
    sensors = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    if raw.info["bads"]:
        raw.interpolate_bads(verbose="error")
    return raw.interpolate_to(sensors, method="spline")


def load(path, brainlat=False):
    warnings.filterwarnings("ignore")
    if brainlat:
        raw, bounds = read_eeglab(path)
        raw = to_1020(raw)
    else:
        raw, bounds = mne.io.read_raw_eeglab(path, preload=True, verbose="error"), None
    raw.rename_channels({k: v for k, v in RENAME.items() if k in raw.ch_names})
    raw.reorder_channels(CH_ORDER)
    # ds005048 comes average-referenced; ds004504/ds006036 do not (their channel mean is far
    # from zero, consistent with the A1-A2 reference the authors describe). Connectivity
    # features depend strongly on the reference, so put everybody on the average reference.
    raw.set_eeg_reference("average", verbose="error")
    sf0 = raw.info["sfreq"]
    raw.filter(1.0, HF, verbose="error")
    if sf0 != SF:
        raw.resample(SF, verbose="error")
    if bounds is not None:
        bounds = [(int(a * SF / sf0), int(b * SF / sf0)) for a, b in bounds]
    return raw.get_data() * 1e6, bounds  # volts -> microvolts


def segments(n, events, bounds=None):
    """List of (start, stop, label) in samples."""
    if bounds is not None:
        return [(a, b, "rest") for a, b in bounds]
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
    ds, sid, group, path, events, site = job
    data, bounds = load(path, brainlat=ds == "brainlat")
    iu = np.triu_indices(len(CH_ORDER), 1)
    pairs = [f"{CH_ORDER[i]}-{CH_ORDER[j]}" for i, j in zip(*iu)]
    win, step = int(WIN_S * SF), int(STEP_S * SF)
    rows, w = [], 0
    for s0, e0, lab in segments(data.shape[1], events, bounds):
        for s in range(s0, e0 - win + 1, step):
            per_ch, conn = window_features(data[:, s:s + win], SF, iu)
            row = {"dataset": ds, "site": site, "subject": f"{ds}_{sid}", "group": group,
                   "segment": lab, "window": w}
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
               root / evpat.format(sid=r.participant_id) if evpat else None, ds)


def jobs_brainlat(root):
    """root/<1_AD|2_bvFTD|5_HC>/<AR|CL>/sub-X/eeg/*.set, as laid out on Synapse."""
    for gdir, g in BRAINLAT_GROUPS.items():
        for f in sorted((root / gdir).glob("*/sub-*/eeg/*.set")):
            site, sid = f.parts[-4], f.parts[-3]
            try:
                mne.io.read_raw_eeglab(f, preload=False, verbose="error")
            except FileNotFoundError:
                # 14 Chilean controls: only the .set header is on Synapse, no .fdt (checked 2026-12-11)
                print("skip, no signal data on Synapse:", f.name, flush=True)
                continue
            yield ("brainlat", sid, g, f, None, f"brainlat_{site}")


def _set_hf(hf):
    global HF
    HF = hf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ds005048", "ds004504", "ds006036"])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--hf", type=float, default=45.0, help="low-pass edge (Hz); 40 when BrainLat is involved")
    a = ap.parse_args()
    HF = a.hf
    tag = "" if a.hf == 45.0 else f"_hf{int(a.hf)}"
    for ds in a.datasets:
        jobs = list(jobs_brainlat(a.data / ds)) if ds == "brainlat" else list(jobs_for(ds, a.data / ds))
        with ProcessPoolExecutor(a.workers, initializer=_set_hf, initargs=(a.hf,)) as ex:
            dfs = list(ex.map(process, jobs))
        df = pd.concat(dfs, ignore_index=True)
        num = df.columns.difference(["dataset", "site", "subject", "group", "segment", "window"])
        df[num] = df[num].astype("float32")
        out = a.data / f"features_harmonized{tag}_{ds}.parquet"
        df.to_parquet(out)
        print("saved", out, df.shape, df.groupby("group").subject.nunique().to_dict(), flush=True)
