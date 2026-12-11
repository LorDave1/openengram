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

## Extra dataset test: BrainLat (Argentina + Chile) — AD vs FTD does not improve; not used for training

**Why this dataset.** AD vs FTD is at chance on ds004504 and the bottleneck is people, above all
FTD (23). BrainLat (Prado et al. 2023, *Scientific Data*, doi:10.1038/s41597-023-02806-8;
Synapse syn51549340, **CC0**) has resting-state, **eyes-closed** EEG of AD, behavioural-variant
FTD and healthy people from two new sites. EEG needs no access request, only a free Synapse
account (`scripts/download_brainlat.py`). It was the only openly downloadable dataset with FTD
that we found (survey in issue #19 and `DATA.md`).

**What we actually got.** 100 recordings are listed (35 AD, 19 FTD, 46 healthy), but for
14 Chilean healthy people only the EEGLAB header is on Synapse, without the signal file
(checked 2026-12-11). Usable: **35 AD, 19 FTD, 32 healthy** (Argentina 16/13/19, Chile 19/6/13).
128-channel Biosemi, 512 Hz, already average-referenced and band-passed 0.5–40 Hz by the
authors, 1–10 min per person.

**Harmonization** (`features_harmonized.py --hf 40`). The 128 channels are projected onto the 19
10-20 positions with spherical-spline interpolation (MNE `interpolate_to`); then the same steps
as ds004504 (average reference, 1–40 Hz, 250 Hz, v2 features on 4 s windows). Because BrainLat
stops at 40 Hz, ds004504 was recomputed with the same 40 Hz edge for these tests. Each feature is
z-scored within its own dataset over all its people (no labels used).

**Model choice.** Nested CV here chooses between the two logistic regressions only
(`--linear-only`). Gradient boosting took about 6 minutes per fit on the 4 cloud cores, which
made the full grid impractical; in earlier rounds boosting never helped AD vs FTD.

### A data problem: patients and controls were processed differently

In BrainLat the patients' files are a different processing version (`s6_*_rs-HEP_eeg.set`) from
the controls' (`s6_*_rs_eeg.set`), and their **absolute power is about 16 times higher, with almost no
overlap** between groups at either site (mean log10 alpha power: AD 5.3–5.4, FTD 5.3, healthy
4.1). A difference this large and this clean is not plausible as biology; it looks like a
scaling difference between the two file versions. As a result:

- Inside BrainLat, **patient vs healthy is meaningless**: the all-features model reaches 100%
  (also when trained in Argentina and tested in Chile), and absolute power alone gives AUC 1.0
  (`B8.json`). Scale-free features (relative power, ratios) reach only AUC 0.66 (AD) and 0.40 (FTD).
- **AD vs FTD is not affected**: both patient groups have the same file version.
- Patient-vs-healthy numbers involving BrainLat below are reported for completeness only.

### Results (balanced accuracy; AUC [95% CI]; nested CV 5 folds × 3 repeats unless stated)

| Question | AD vs FTD | AD vs healthy | FTD vs healthy |
|---|---|---|---|
| ds004504 alone (same 40 Hz pipeline, linear models) | 56.5% ± 7.5; 0.60 [0.48–0.78] | 84.1%; 0.90 | 71.4%; 0.83 |
| ds004504, **+ all BrainLat people in every training fold** | **59.3% ± 2.8; 0.64 [0.51–0.82]** | 78.4%; 0.86 | 71.2%; 0.75 |
| Within BrainLat, nested CV | 52.6%; 0.52 [0.35–0.67] | (100%, artifact) | (99.5%, artifact) |
| Within BrainLat, + ds004504 in training | 52.1%; 0.51 | (artifact) | (artifact) |
| Train ds004504 → test BrainLat, spectral model | 57.2%; 0.58 [0.40–0.74] | 69.3%; 0.70 [0.58–0.83] | 40.3%; 0.41 |
| Train BrainLat → test ds004504, spectral model | 41.8%; 0.43 [0.28–0.57] | 75.8%; **0.88 [0.79–0.95]** | 51.8%; 0.52 |
| Train Argentina → test Chile (BrainLat), spectral | 53.9%; 0.57 | (artifact) | (artifact) |
| Age + sex only, BrainLat | **68.5%; 0.71** | 57.5%; 0.69 | 52.6%; 0.58 |

**Paired comparison, AD vs FTD on ds004504** (`B5.json`; same folds with and without BrainLat
in training, fixed models, 20 repeats): the all-features logistic regression gains **+6.1 points**
balanced accuracy (± 3.1 across repeats; 56.6% → 62.7%), AUC +0.04 (0.62 → 0.67), Brier
0.257 → 0.233. The spectral-only model loses 1.6 points (59.2% → 57.6%). Tested on BrainLat
instead, pooling changes nothing (−3 to +1.5 points).

**Permutation test, AD vs FTD within BrainLat** (`B6.json`, 200 label shuffles across people):
observed balanced accuracy 50–53%, shuffled runs 36–63% (95% range), p = 0.32–0.50. No signal
detectable inside BrainLat.

**Site check** (`B7.json`, healthy people only, label = site): even after per-dataset z-scoring,
the all-features model tells Athens from BrainLat at AUC 0.98, and Argentina from Chile at 0.79.

### What this means

- **AD vs FTD:** adding 54 BrainLat patients (19 FTD) moves ds004504 from 56.5% to 59.3%
  balanced accuracy in the nested test (AUC 0.60 → 0.64), and the fixed all-features model gains
  about 6 points in the paired test, while the spectral model does not gain. The intervals
  overlap almost completely, so this is at most a **small gain, not a clear one**, and the result
  is still around 60%, far from useful. Inside BrainLat, EEG does not separate AD from FTD at all (52.6%), while age
  and sex alone reach 68.5% there (the AD group is 7 years older). Nothing transfers between
  sites for AD vs FTD.
- **AD vs healthy:** the simple spectral model trained only on BrainLat AD patients and controls
  scores AUC 0.88 on Athens, despite the scaling problem (spectral features are scale-free), so
  the classic slowing signal does carry across continents. Pooling still makes ds004504 slightly
  worse, as with ds005048.
- **Decision:** BrainLat is **not added to training**. Code and results stay so anyone can
  re-check; the scaling difference is worth reporting to the dataset authors, and the 14 missing
  signal files too.
- The honest conclusion from three external datasets: separating AD from FTD with 19-channel
  resting EEG features is not something more of the same kind of data has fixed so far.

Raw numbers: `results/brainlat/*.json` (parts described at the top of `evaluate_brainlat.py`).
Reproduce: `make data-brainlat eeg-features-brainlat eeg-brainlat` (needs a free Synapse account).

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
