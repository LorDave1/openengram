# Datasets

Data files are never committed. Each dataset has a download script in `scripts/`.

| Dataset | Used by | Size | License | Citation |
|---|---|---|---|---|
| OpenNeuro **ds004504** v1.0.9 — resting-state EEG, 88 people: 36 Alzheimer's (A), 23 frontotemporal dementia (F), 29 healthy (C). 19 channels, eyes closed. We use the authors' preprocessed `derivatives/`. | `eeg_dementia` | ~2.9 GB | **CC0** (public domain) | Miltiadous et al. (2023), *Data* 8(6):95, doi:10.3390/data8060095. Dataset doi:10.18112/openneuro.ds004504.v1.0.9 |
| OpenNeuro **ds006036** v1.1.0 — eyes-open EEG with photic stimulation (5–30 Hz) of the **same 88 people** as ds004504. We use the authors' preprocessed `derivatives/eeglab/`. | `eeg_dementia` (v3) | ~1 GB | **CC0** (public domain) | Same authors (Miltiadous et al.). Dataset doi:10.18112/openneuro.ds006036.v1.1.0 |
| OpenNeuro **ds005048** v1.0.1 — EEG during 40 Hz auditory stimulation (eyes open), Tehran University of Medical Sciences: 17 Alzheimer's, 6 MCI, 10 healthy (+2 unlabeled). 19 channels, 250 Hz, preprocessed by the authors. Not used for training (it made the model worse); kept as a secondary external test set, with the caveat that its AD group is 13 years older (see `modules/eeg_dementia/README.md`). Found by paul188 (#19). | `eeg_dementia` (ds005048 test) | ~0.4 GB | **CC0** (public domain) | Paper doi:10.1038/s41598-024-63727-z. Dataset doi:10.18112/openneuro.ds005048.v1.0.1 |
| **BrainLat** (Synapse syn51549340) — resting-state, eyes-closed EEG from Argentina and Chile: 35 Alzheimer's, 19 behavioural-variant FTD, 32 usable healthy (14 more controls have no signal file on Synapse). 128-channel Biosemi, 512 Hz, preprocessed by the authors. Free Synapse account needed, no access request (`scripts/download_brainlat.py`). Not used for training: patients' and controls' files differ in amplitude scale, and it did not help AD vs FTD (see `modules/eeg_dementia/README.md`). | `eeg_dementia` (BrainLat test) | ~10 GB (AD, FTD, healthy folders) | **CC0** | Prado et al. (2023), *Scientific Data* 10:889, doi:10.1038/s41597-023-02806-8 |
| **Hetionet** v1.0 — biomedical knowledge graph: 47k nodes (1,552 approved small-molecule drugs, 137 diseases, 20,945 genes, pathways, ...), 2.25M links. Files checksum-verified by the download script. | `drug_repurposing` | ~15 MB | **CC0** (public domain) | Himmelstein et al. (2017), *eLife* 6:e26726, doi:10.7554/eLife.26726 |

| **ENIGMA Toolbox HCP connectome** — group-average structural connectivity matrix of Human Connectome Project subjects, Desikan-Killiany parcellation (68 cortical + 14 subcortical regions), shipped as two small CSV files with the ENIGMA Toolbox. | `tau_spread_simulation` | ~26 KB | **BSD 3-Clause** (ENIGMA Toolbox) | Larivière et al. (2021), *Nature Methods* 18:698, doi:10.1038/s41592-021-01186-4. Underlying data: HCP, Van Essen et al. (2013), *NeuroImage* 80:62. |

Even though CC0 doesn't require it, please cite the dataset authors in any write-up.

## Candidates for future modules (check licenses before use)

- **PrimeKG** (Harvard, drug/disease knowledge graph, 2023). Next step for `drug_repurposing`. Check license on Harvard Dataverse.
- **Human Connectome Project** raw structural connectomes: require accepting HCP data use terms, so not redistributable here. The group-average matrix shipped with the ENIGMA Toolbox (above) is used instead.
- **DementiaBank** (speech): requires membership; can't be redistributed.
