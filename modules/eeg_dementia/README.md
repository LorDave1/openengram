# eeg_dementia

**Question:** can a routine 15-minute resting EEG (eyes closed) separate Alzheimer's disease (AD)
and frontotemporal dementia (FTD) from healthy aging?

**Data:** OpenNeuro ds004504 (CC0), 88 people: 36 AD, 23 FTD, 29 healthy controls (CN).
We use the authors' preprocessed recordings. See [DATA.md](../../DATA.md).

## Headline results (v2, nested cross-validation)

Accuracy per **person**, mean ± std over repeats. Every split is by person; model choice is made
inside the training people only (nested CV), so these numbers are not tuned on the test people.

| Task | Chance | Age + sex only | **EEG v2 (nested)** | Balanced acc. | AUC |
|---|---|---|---|---|---|
| AD vs healthy | 55% | 59% | **87.2% ± 3.2** | 87.6% | 0.91 |
| FTD vs healthy | 56% | 58% | **76.3% ± 1.8** | 74.2% | 0.83 |
| AD vs FTD | 61% | 58% | 58.2% ± 0.8 | 51.9% | 0.60 |
| 3 groups | 41% | n/a | **63.3% ± 2.7** | 59.2% | 0.78 |

**In plain words:** from brain-wave patterns alone, the model correctly tells an Alzheimer's
patient from a healthy person in about 7 out of 8 people, where guessing gets about half right.
Age and sex alone only reach ~59%, so the EEG is doing the work. FTD vs healthy is about 3 in 4.
Telling AD and FTD *apart* is still no better than chance with these features: that is the main
open problem in this module.

## Methods

### v1 baseline (`features.py`, `baseline.py`)
4 s windows (2 s step, 34,788 total). Per channel (19): relative band power (delta–gamma),
theta/alpha and slow/fast ratios, alpha peak frequency (152 features). Logistic regression and
random forest, repeated 5-fold `StratifiedGroupKFold` by person.

### v2 features (`features_v2.py`), 1,007 per window
- Per channel: log absolute and relative band power, ratios, peak frequency, **spectral entropy**,
  **aperiodic (1/f) slope**, **Hjorth mobility and complexity**.
- Per channel pair (171 pairs), theta and alpha bands: **coherence** and **weighted phase lag index**
  (wPLI, robust to volume conduction).

### v2 evaluation (`evaluate_v2.py`)
Outer: 5-fold × 3 repeats by person. Inner: 3-fold by person on the training people picks one of
logistic regression (spectral only), logistic regression (all), gradient boosting (all), or their
ensemble. Training uses every 4th window (overlapping windows add little). Test windows are
averaged into one probability per person.

### Small CNN on raw EEG (`cnn.py`)
EEGNet-style network on raw 4 s windows at 125 Hz, trained on Apple-silicon GPU (MPS), fixed
20 epochs, 5-fold × 2 repeats by person.

## All results

| Task | v1 best (not nested) | v2 nested | v2 per model (outer only, for comparison) | CNN raw EEG |
|---|---|---|---|---|
| AD vs healthy | 83.6% | **87.2%** | logreg 89.7%, boosting 89.2%, ensemble 86.7% | 85.4% ± 2.3 (AUC 0.92) |
| FTD vs healthy | 75.0% | **76.3%** | ensemble 78.2%, logreg 74.4%, boosting 74.4% | 69.2% ± 3.8 |
| AD vs FTD | 68.9% (bal. 63%) | 58.2% (bal. 52%) | spectral logreg 66.7% (bal. 60%) | 65.3% (bal. 63%) |
| 3 groups | 64.4% | **63.3%** | ensemble 66.7%, boosting 65.9% | 56.2% ± 6.2 |

The "per model" column picks the best model after seeing the test people, so it is optimistic;
the nested column is the honest number. Raw files: `results/baseline.json`, `results/v2_nested.json`,
`results/cnn.json`.

What we learned:
- Connectivity and complexity features help AD vs healthy (+3.6 points, honestly measured).
- The CNN is close but not better than hand-made features on 88 people. More data or pre-training would likely be needed.
- For AD vs FTD, richer features made things worse (more features, same few people). Simpler,
  targeted features or more data are needed.

## v3 experiments: what we tried to separate AD from FTD (mostly negative)

We tried several ideas aimed at the hardest task, AD vs FTD. All numbers below are nested
(model chosen on training people only), 5 folds × 3 repeats, accuracy per person.

| Task | Chance | v2 nested (current) | v3 nested | v3 + eyes-open recordings, nested |
|---|---|---|---|---|
| AD vs healthy | 55% | **87.2%** (bal. 87.6%) | 86.7% (bal. 87.5%) | 85.1% (bal. 86.1%) |
| FTD vs healthy | 56% | **76.3%** (bal. 74.2%) | 75.6% (bal. 74.4%) | 73.1% (bal. 72.0%) |
| AD vs FTD | 61% | 58.2% (bal. 51.9%) | 60.5% (bal. 57.4%) | **63.3% ± 2.1 (bal. 60.5%)** |
| 3 groups | 41% | **63.3%** (bal. 59.2%) | 62.5% (bal. 59.6%) | 62.5% (bal. 59.3%) |

What we tried (`features_v3.py`, `evaluate_v3.py`):
- **Brain-region features**: channels averaged into frontal, central, temporal, parietal and occipital
  regions, plus frontal-minus-posterior, temporal-minus-posterior and left-minus-right contrasts, and
  connectivity summarised within and between regions (196 features). No gain.
- **Riemannian covariance features** (tangent space, 4 bands, reference fitted on training people only).
  No gain. Below the other models.
- **Feature selection inside each training fold** (top 50 by ANOVA). No clear gain.
- **One row per person** (median, and spread, of each feature over that person's windows) with
  **class-balanced** logistic regression. This is the only thing that helped AD vs FTD:
  balanced accuracy rose from ~52% to ~57–60%.
- **A second recording of the same 88 people** (OpenNeuro ds006036, eyes open with photic
  stimulation, CC0). Combining both recordings gave the best AD vs FTD number (63.3%, bal. 60.5%),
  but slightly lowered the other tasks.

**In plain words:** we tried five more ideas. None of them beat the v2 model at telling dementia
from healthy aging, which seems to be close to what this small dataset allows. For telling
Alzheimer's from FTD, a person-level model that weighs both groups equally, plus the extra
eyes-open recording, moves the result from coin-flip to a bit better than chance (about 6 in 10),
but it's still far from useful. The likely fix is more people, not more clever features.

Caveat: we explored these ideas on the same 88 people, then ran the nested evaluation. The nested
step keeps the model choice honest, but our own choice of which ideas to try adds mild optimism.

Reproduce:
```bash
make data-photic          # download ds006036 (~1 GB, CC0)
make eeg-features-v3      # region + Riemannian features, eyes-open v2 features
make eeg-nested-v3        # ~1.5 h, low priority
make eeg-nested-v3-photic # ~2 h, low priority
```
Raw numbers: `results/v3_nested.json`, `results/v3_nested_photic.json`, exploratory screen of the
region/Riemannian models: `results/v3_screen_full.json`.

## Extra dataset test: ds005048 (40 Hz sound, Tehran) — not used for training, kept as a second test site

Suggested in issue #19 by paul188, who also reviewed the first version of this test (PR #24);
this section is the corrected version. OpenNeuro **ds005048** (CC0): 17 Alzheimer's, 10 healthy,
6 MCI, recorded with eyes open while listening to a 40 Hz sound (40 s on, 20 s silence,
repeated). It is not a resting recording, so the 20 s silences ("rest" windows) and the
sound-on parts ("stim" windows) are used separately. Only Alzheimer's vs healthy is tested.

**Same pipeline for every dataset** (`features_harmonized.py`): same channel names and order,
**average reference** (ds005048 came average-referenced, ds004504/ds006036 did not; the first
version missed this), 1–45 Hz, 250 Hz, then the v2 features. On ds004504 alone this pipeline gives balanced accuracy 85.7% with the
v2 nested protocol (v2, original reference: 87.6%), so it costs about 2 points there.

**Metrics.** The main number is **balanced accuracy** (chance = 50% whatever the group sizes;
plain accuracy is misleading here because saying "AD" to everyone in ds005048 gives 63%).
AUC comes with a bootstrap 95% interval over people. Sensitivity = AD people found,
specificity = healthy people found. Brier score and log loss score the probabilities
(lower is better). All splits are by person.

**The age problem.** In ds005048 the AD group is 13 years older (78.7 vs 65.9). Age alone
ranks AD above healthy with AUC 0.90; age + sex reach balanced accuracy 75%. In ds004504 the
groups have the same age (age + sex: 62%). Anything learned *on* ds005048 can be age, not disease.

### Results

| Question | Balanced acc. | AUC [95% CI] | Sens. / Spec. |
|---|---|---|---|
| **External test**: train on ds004504, test on ds005048 rest, spectral model | 62% | 0.59 [0.35–0.82] | 65% / 60% |
| same, all-features model | 39% | 0.44 [0.18–0.71] | 47% / 30% |
| Train on ds006036 (Athens, eyes open), test on ds005048 rest, spectral | 57% | 0.66 [0.43–0.85] | 53% / 60% |
| Reverse: train on ds005048 rest, test on ds004504 (no z-scoring), ensemble | 74% | 0.77 [0.65–0.88] | 69% / 79% |
| same, with z-scoring (range over the 4 models) | 51–55% | 0.52–0.63 | 75–94% / 10–28% |
| Within ds005048, rest windows, nested CV | 41% ± 8 | 0.38 [0.20–0.64] | 59% / 23% |
| Within ds005048, 40 Hz windows, nested CV | 41% ± 3 | 0.37 [0.16–0.59] | 69% / 13% |
| Within ds005048, rest + 40 Hz windows, nested CV | 41% ± 3 | 0.38 [0.17–0.61] | 63% / 20% |
| ds004504, v2 nested protocol, alone | 85.7% ± 1.6 | 0.91 [0.85–0.98] | 81% / 91% |
| ds004504, v2 nested protocol, + ds005048 in every training fold | 82.0% ± 1.0 | 0.89 [0.82–0.97] | 78% / 86% |
| ds004504, same folds, fixed all-features model, + ds005048 vs alone (20 repeats) | −6.0 pts | −0.03 | +2 / **−14** pts |
| ds004504, same folds, fixed spectral model, + ds005048 vs alone | +2.3 pts | ±0.00 | +1 / +4 pts |

In the nested comparison, adding ds005048 also makes the probabilities worse: Brier 0.115 → 0.133,
log loss 0.36 → 0.41.

External tests use per-dataset z-scoring (label-free) unless stated; results without it are in
`results/ds005048/E2.json` and point the same way for the external test.

**Permutation test** (within ds005048, rest windows, fixed linear models, 300 label shuffles
across people): observed AUC 0.38, the shuffled-label runs give 0.23–0.78 (95% range),
p = 0.83 for "better than chance". So the below-chance score is ordinary noise, and with
27 people even a real, moderate signal could not be detected inside this dataset.

**Which features flip between sites** (`E6.json`: person-level AUC of each feature, AD vs
healthy, in Athens and in Tehran). Of 641 features that clearly separate the groups in Athens,
265 point the other way in Tehran. The simple **power ratios do not flip** (theta/alpha,
slow/fast, relative alpha and delta: 0 of 74). Most flips are in **connectivity** (alpha
coherence 59 of 104, theta wPLI 63 of 104), **Hjorth complexity/mobility**, the **1/f slope**
and **beta power**. That is why the spectral model transfers a little and the all-features
model does not. It is not just eyes open vs closed: in the same Athens people, eyes-closed and
eyes-open feature directions agree almost perfectly (correlation 0.96), while Athens vs Tehran
agree at 0.16. The classic marker, relative theta power averaged over channels, has AUC 0.87
[0.78–0.95] in Athens and 0.49 [0.25–0.72] in Tehran (relative delta: 0.73 and 0.74).

**In plain words:** we keep ds005048 **out of training**: adding it makes the full model
worse on Athens (balanced accuracy 85.7% → 82.0% in the nested test; the fixed full model loses 14 points of specificity, i.e. it calls more healthy people "AD"). The simple
"brain-rhythm balance" part of the model does carry over to Tehran a little (AUC about 0.6),
but the interval is so wide (0.35–0.82) that we can't call it proof, and the Tehran patients'
older age may explain part of it. In the other direction, a model trained only on Tehran
people does pick out Athens patients (AUC 0.77), where age plays no role, so there is some
real shared disease signal. The lesson stays the same: the next dataset should be resting,
eyes-closed, from another site, with groups of similar age. Until then ds005048 is a useful
second test site, with the age caveat.

Caveats: 27 people is very few. The model choices for the external test (spectral vs all
features) were made after seeing the first version of these results, so treat them as
exploratory. The first 8 people had a shorter session with a different recording reference.
ds003800 (same group, may be the same people, no healthy controls) was not used. A clinician
should check the age and eyes-open/closed interpretation (`needs-expert-review`).

Reproduce:
```bash
make data data-photic data-ds005048
make eeg-features-harmonized   # ~2 min on 4 cores
make eeg-ds005048              # several hours on 4 cores; parts can run in parallel with --only
```
Raw numbers: `results/ds005048/*.json`, one file per part, rewritten on every run.

## Replication of the Curtin 2026 benchmark (AD vs FTD 78%?)

A 2026 paper from Curtin University (Wang et al., arXiv:2609.22092) used this same dataset and
reported **78% for AD vs FTD**, far above our ~63%. We rebuilt their pipeline from the paper
(their code link is an empty placeholder): our own ASR + ICA cleaning of the raw recordings,
10 s epochs, 1,596 spectral/complexity/wPLI features, mutual-information selection and a linear
SVM, all fitted inside the training people, leave-one-person-out.

| Task | Paper | Our replication (same protocol) |
|---|---|---|
| AD vs healthy | 87.7% | **89.2%** (balanced 90.3%, AUC 0.92) |
| FTD vs healthy | 82.7% | 74.5% (balanced 72.1%, AUC 0.74) |
| AD vs FTD | 78.0% (balanced 77.2%) | **62.1%** (balanced 51.8%, AUC 0.56), chance 62%, permutation p = 0.59 |
| 3 groups | 70.5% | 58.6% (balanced 53.3%), chance 41% |

**In plain words:** their method works as described for Alzheimer's vs healthy, so our copy is
not broken. But for Alzheimer's vs FTD it does no better than always guessing "Alzheimer's".
We found no sign of the classic leak (splitting one person's EEG between training and test
gives ~100% here, not 78%). Our best reading: small numbers (the two accuracies are not
significantly different, p = 0.07), details missing from the paper, and a pipeline tuned by
looking at outer results. AD vs FTD still needs more people. Full details, leakage checks and
reproduction steps: [src/curtin/README.md](src/curtin/README.md).

## Candidate external dataset: Cejnek EEG (Czech Republic, #19)

The Cejnek dataset provides resting-state, eyes-closed EEG from another
recording site, with broadly age-matched AD and healthy control groups.
It is a candidate for external AD vs healthy evaluation only, not training.

- Dataset: https://doi.org/10.6084/m9.figshare.5450293
- Paper: https://doi.org/10.1007/s11517-021-02427-6
- Dataset license: CC BY 4.0.
- Published cohort: 59 AD, 7 MCI and 102 healthy controls.
- Published mean ages: AD 70.5, MCI 67.0 and healthy controls 72.2 years.
- Documented sampling rates: 128 and 256 Hz.

### Dataset audit

The research loader (`src/cejnek_loader.py`) discovers MATLAB recordings,
assigns provisional subject IDs, validates signal matrices, generates
per-recording audit CSVs and summarizes spectral confounding indicators.

| Group | Published participants | Potential subject IDs | Recordings |
|---|---:|---:|---:|
| AD | 59 | 57 | 305 |
| MCI | 7 | 7 | 56 |
| Healthy controls | 102 | 102 | 110 |
| Total | 168 | 166 | 471 |

AD33 and AD44 contain no recordings. The 100 directly stored control
files receive provisional filename-based subject IDs. Their independence
and correspondence to individual participants remain unverified.

All 471 recordings passed the descriptive metadata and spectral
inspection. This does not establish suitability for model evaluation.

### Signal formats and preprocessing

| MATLAB variable | Provisional channel count | Recordings |
|---|---:|---:|
| export | 17 | 1 |
| export | 18 | 6 |
| export | 19 | 361 |
| export | 20 | 3 |
| segmenty | 22 | 84 |
| segmenty | 25 | 16 |

The smaller matrix dimension is treated as the provisional channel axis.
This is an orientation heuristic, not verified electrode metadata.

The audit records matrix shape, documented sampling rate, amplitude
range, constant rows, nonfinite values, and exploratory indicators of
z-scoring and detrending.

The export and segmenty formats show substantial differences in amplitude,
integer-valued samples, centering and constant rows. Signal units and
preprocessing history are not established. Extra rows must not be
assumed to be non-EEG channels without confirmation.

### Device and spectral confounding

The paper describes two recording systems and reports that all healthy
controls were recorded on one system, while AD and MCI recordings came
from both systems. Individual device assignments are not verified.

Welch spectral analysis examines:

- Relative power around 50 Hz.
- Power around 50 Hz relative to neighboring frequency bands.
- Relative power between 40 and 60 Hz.
- Relative power between 64 and 120 Hz for documented 256 Hz recordings.

The 128 Hz export recordings show strong suppression around 50 Hz,
consistent with possible notch filtering. The 256 Hz export recordings
and 128 Hz segmenty recordings have different spectral signatures.
These differences may reflect devices, preprocessing or both.

Spectral summaries report recording-level statistics and subject-level
statistics. Subject-level summaries first calculate the median within
each potential subject, then aggregate across subjects within each
format group. Seven potential subjects occur in multiple format groups,
so those groups are not independent.

The 128 Hz, 19-row export subset contains 107 AD recordings from 24
potential subjects and 10 control recordings from two potential subjects.
This subset is too small on the control side for robust external
validation and is not a verified same-device cohort.

### Reproduce the research audit

Download the pinned Figshare version 1 archive using the provided script
from the repository root:

```bash
bash scripts/download_cejnek.sh "$HOME/cejnek-data"
```

The script verifies the archive size, the published Figshare MD5 checksum
and a locally established SHA-256 checksum. It refuses to overwrite
existing archives or download into the repository.

The script requires Bash, curl, Git, mktemp, Python 3.9 or newer, and a
destination filesystem supporting hard links.

Manually extract the verified archive outside the repository.
The extracted dataset directory must contain AD, MCI, CONTROL
and readme.txt.

The download script has passed simulated successful-download and
corrupted-archive integration tests. Live network execution of the
script has not been tested.

Use Python 3.12 and the repository's pinned NumPy and SciPy versions.

```bash
python -m pip install numpy==2.5.5 scipy==1.18.1

python -m unittest discover -s modules/eeg_dementia/tests -p "test_*.py" -v

python -m modules.eeg_dementia.src.cejnek_loader audit \
    --data /path/to/dataset \
    --output /path/outside/repository/cejnek_audit.csv

python -m modules.eeg_dementia.src.cejnek_loader spectra \
    --data /path/to/dataset
```

Audit CSVs must remain outside the repository and dataset directory.
Existing output files are not overwritten.

### Engineering verification

- 471 of 471 recordings inspected successfully by both audit commands.
- 166 potential subject IDs discovered.
- 11 spectral format groups identified.
- 65 automated tests covering discovery, validation, numerical errors,
  subject aggregation, output protection and CLI behavior.
- Windows test run: 60 passed, five skipped because symbolic links
  were unavailable. Pinned-version Linux CI verification remains pending.
- No raw recordings or generated per-recording audits are committed.

### Scientific limitations and evaluation status

The following remain unresolved:

- Exact electrode names and channel order.
- Identity and purpose of additional signal rows.
- Signal units and scaling.
- Original reference montage and preprocessing history.
- Stored sampling-rate verification.
- Recording device assignments.
- Independence of provisional control subject IDs.

The dataset authors have been contacted for clarification.

No electrode harmonization, average re-referencing, model training or
external model evaluation has been performed on this dataset.

All 471 recordings remain marked as not evaluation-ready. Any future
external evaluation requires verified metadata, a defensible device
confounding assessment and maintainer approval.

Research only; see [SAFETY.md](../../SAFETY.md).

## Reproduce (v1/v2)

```bash
make eeg-features-v2   # ~5 min
make eeg-nested        # ~45 min, low priority
make eeg-cnn           # ~30 min on Apple-silicon GPU
```

## Limitations

- Only 88 people from one hospital, so results may not carry over to other populations or devices.
- The groups differ in sex balance (AD 33% male vs healthy 62%); age and sex alone reach ~59%.
  The EEG result is far above that, but adjusting for these confounds properly is still to do.
- Research only, see [SAFETY.md](../../SAFETY.md).

## Good next contributions

- Confidence intervals by bootstrap over people.
- Features aimed at AD vs FTD (frontal vs posterior asymmetry, frontal theta).
- Pre-trained EEG foundation models, or adding other open dementia EEG datasets for **more people** (the main bottleneck, see v3).
- Use the photic-stimulation event markers in ds006036 to measure the brain's response at each flash frequency, instead of treating the recording as one block.
