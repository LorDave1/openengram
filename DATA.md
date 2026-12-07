# Datasets

Data files are never committed. Each dataset has a download script in `scripts/`.

| Dataset | Used by | Size | License | Citation |
|---|---|---|---|---|
| OpenNeuro **ds004504** v1.0.9 — resting-state EEG, 88 people: 36 Alzheimer's (A), 23 frontotemporal dementia (F), 29 healthy (C). 19 channels, eyes closed. We use the authors' preprocessed `derivatives/`. | `eeg_dementia` | ~2.9 GB | **CC0** (public domain) | Miltiadous et al. (2023), *Data* 8(6):95, doi:10.3390/data8060095. Dataset doi:10.18112/openneuro.ds004504.v1.0.9 |
| OpenNeuro **ds006036** v1.1.0 — eyes-open EEG with photic stimulation (5–30 Hz) of the **same 88 people** as ds004504. We use the authors' preprocessed `derivatives/eeglab/`. | `eeg_dementia` (v3) | ~1 GB | **CC0** (public domain) | Same authors (Miltiadous et al.). Dataset doi:10.18112/openneuro.ds006036.v1.1.0 |
| OpenNeuro **ds005048** v1.0.1 — EEG during 40 Hz auditory stimulation (eyes open), Tehran University of Medical Sciences: 17 Alzheimer's, 6 MCI, 10 healthy (+2 unlabeled). 19 channels, 250 Hz, preprocessed by the authors. Not used for training (it made the model worse); kept as a secondary external test set, with the caveat that its AD group is 13 years older (see `modules/eeg_dementia/README.md`). Found by paul188 (#19). | `eeg_dementia` (ds005048 test) | ~0.4 GB | **CC0** (public domain) | Paper doi:10.1038/s41598-024-63727-z. Dataset doi:10.18112/openneuro.ds005048.v1.0.1 |
| Figshare **Cejnek EEG dataset** — resting-state, eyes-closed EEG from the Czech Republic. Published cohort: 59 AD, 7 MCI, 102 healthy controls. Deposited files: 471 MATLAB recordings representing 166 potential subject IDs (not independently verified). Documented sampling rates: 128/256 Hz. Research audit only; channel mapping, units, reference and device identities remain unverified. Candidate for external AD vs healthy evaluation, not training. | `eeg_dementia` (Cejnek audit) | ~292 MB (ZIP) | **CC BY 4.0** | Cejnek et al. (2021), *Medical & Biological Engineering & Computing*, 59:2287–2296. Paper doi:10.1007/s11517-021-02427-6. Dataset doi:10.6084/m9.figshare.5450293 |

Even though CC0 doesn't require it, please cite the dataset authors in any write-up.

The Cejnek dataset is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Users must provide appropriate attribution, link to the license, and indicate
whether changes were made. Raw recordings and generated per-recording audits
must remain outside the repository.

## Candidates for future modules (check licenses before use)

- **PrimeKG** (Harvard, drug/disease knowledge graph). Check license on Harvard Dataverse.
- **Hetionet** (CC0).
- **Human Connectome Project** structural connectomes: requires accepting HCP data use terms, so not redistributable here.
- **DementiaBank** (speech): requires membership; can't be redistributed.
