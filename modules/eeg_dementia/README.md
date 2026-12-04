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

## Extra dataset test: ds005048 (40 Hz sound, Tehran) — does not help

Suggested in issue #19. OpenNeuro **ds005048** (CC0): 17 Alzheimer's, 10 healthy, 6 MCI, recorded
with eyes open while listening to a 40 Hz sound (40 s on, 20 s silence, repeated). It is not a
resting recording, so we used the 20 s silences ("rest" windows) and the sound-on parts ("stim"
windows) separately. Only Alzheimer's vs healthy is tested (MCI left out, too few people).

To compare like with like, every dataset went through the same pipeline
(`features_harmonized.py`): same channel names and order, 1–45 Hz filter, 250 Hz, then the v2
features. Re-running the v2 protocol on ds004504 with this pipeline gives **86.7%** (v2: 87.2%), so
the pipeline itself costs nothing.

| Question | Result | Chance / reference |
|---|---|---|
| Within ds005048, rest windows, nested CV (27 people) | **45.7% ± 6.3** (AUC 0.38) | 63% (always "AD"); age + sex alone **78%** |
| Within ds005048, 40 Hz stim windows, nested CV | 48.1% ± 3.0 (AUC 0.37) | 63% |
| Train on ds004504 → test on ds005048 (fixed model, logreg all features) | 37% (AUC 0.32) | 63% |
| Same, simple spectral model only | 56% (AUC 0.60) | 63% |
| Train on ds006036 (same Athens people, eyes open) → test on ds005048, spectral model | 63% (AUC 0.74) | 63% |
| Train on ds005048 → test on ds004504 (spectral model) | 72% (AUC 0.77) | 55% |
| ds004504, v2 nested protocol, alone | 86.7% ± 3.2 | 55% |
| ds004504, v2 nested protocol, **+ ds005048 in every training fold** | 87.7% ± 2.2 (AUC 0.91 vs 0.92) — but each of the 4 models on its own gets 2–6 points **worse** (e.g. logreg 88.2% → 84.1%); the +1 comes from which model was picked, and is within noise | 55% |
| ds004504, same folds and fixed model, + ds005048 vs alone (20 repeats) | **−3.6 points** (86.8% → 83.2%) | |

Numbers are accuracy per person (mean ± std over repeats). "Domain shift" handling: each dataset's
features are z-scored within that dataset, without using diagnoses. Results without it are in the
JSON; they are mixed and no better overall.

**In plain words:** adding these 27 people makes our Alzheimer's model slightly *worse*, not better.
On their own, the EEG in this dataset doesn't separate Alzheimer's from healthy people in our
tests at all, while the patients' **age** alone does (they are 13 years older on average: 78.7 vs
65.9). The classic Alzheimer's EEG sign we rely on (more slow theta waves) is strong in the Athens
data (AUC 0.80) and absent here (0.49), likely because of eyes open vs closed, the sound task,
different equipment, and only 27 people. A model trained in one hospital does not carry over to
the other. So: we keep the current model unchanged. The useful lesson is that we need a
**resting-state, eyes-closed** dataset from another site, with age-matched groups, to test whether
our model generalizes.

Caveats: 27 people is very few, so these numbers are noisy (below-chance scores with no real
signal are a known effect of cross-validation on tiny samples). The first 8 people were recorded
in a shorter session with a different reference; the data were re-referenced to the average by
the authors. ds003800 (same group, 13 people with dementia, no healthy controls, may be the same
people) was not used.

Reproduce:
```bash
make data data-photic data-ds005048
make eeg-features-harmonized   # ~2 min on 4 cores
make eeg-ds005048              # ~2-3 h on 4 cores, low priority
```
Raw numbers: `results/ds005048.json`.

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
