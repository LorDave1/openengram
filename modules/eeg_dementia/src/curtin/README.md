# Replication: Curtin 2026 leakage-safe EEG benchmark on ds004504

**Paper:** H. Wang, C. Madarasingha, R. Mahmud, A. Krishna, R. Takechi (2026),
*Leakage-Safe Empirical Benchmarking of EEG-Based Machine Learning Pipelines for Dementia
Classification*, arXiv:[2609.22092](https://arxiv.org/abs/2609.22092).

They use the same dataset as this module (OpenNeuro ds004504, 88 people) and report, with
leave-one-subject-out (LOSO) validation: AD vs healthy 87.7%, FTD vs healthy 82.7%,
**AD vs FTD 78.0%**, 3 groups 70.5% (plain accuracy). Our own best AD vs FTD was 63%
(balanced 60.5%). This folder rebuilds their selected pipeline as faithfully as the paper allows,
to find out where the 15-point gap comes from.

**Their code is not available:** the paper says the implementation "is released at GitHub
Repository", but the link is an empty placeholder (checked 2026-12-06).

## Result in one table

| Task (LOSO) | People | Chance (majority) | Paper: acc / bal. acc / AUC | **Our replication: acc / bal. acc / AUC [95% CI]** |
|---|---|---|---|---|
| AD vs healthy | 65 | 55.4% | 87.7% / 87.6% / 0.91 | 89.2% / 90.3% / 0.92 [0.84-0.98] |
| FTD vs healthy | 51 | 56.9% | 82.7% / n/r / n/r | 74.5% / 72.1% / 0.74 [0.58-0.89] |
| **AD vs FTD** | 58 | 62.1% | 78.0% / 77.2% / 0.82 | 62.1% / 51.8% / 0.56 [0.41-0.71] |
| 3 groups | 87 | 41.4% | 70.5% / 70.4% / 0.79 | 58.6% / 53.3% / 0.74 |

**In plain words:** we copied their method step by step. On Alzheimer's vs healthy it works
as well as they say (89.2% vs their 87.7%), so our copy is not broken. On the question
that matters here, Alzheimer's vs FTD, the same method gets 62.1% accuracy, which is
what you get by always answering "Alzheimer's" (62% of this group has AD). Balanced accuracy is
51.8% and a label-shuffling test finds no real signal (p = 0.59). We could not
reproduce their 78%. FTD vs healthy also comes out lower than theirs (about 75% vs 83%),
close to what our own v2 model already gets (76%). Three groups: 58.6% vs their 70.5%
(our v2 model: 63.3%).

## What we checked about leakage

| Check | AD vs FTD result | What it tells us |
|---|---|---|
| Paper protocol: LOSO, all selection inside training people | 62.1% acc, 51.8% balanced, AUC 0.56 | the honest number for this pipeline |
| Our protocol: 5-fold x 3 repeats by person, same pipeline | 60.3% acc, 50.7% balanced, AUC 0.56 | LOSO vs 5-fold makes no difference |
| Label permutation (100 shuffles, 5-fold by person) | observed balanced 50.0%, null 95th pct 59.5%, p = 0.59 | no signal beyond chance |
| **Leaky on purpose:** feature selection on all 58 people, then LOSO | 62.1% acc, 50.9% balanced, AUC 0.65 | selection leakage alone does not reach 78% here |
| **Leaky on purpose:** split 10 s epochs instead of people | 98.0% per epoch, 100.0% per person | mixing one person's epochs into train and test gives near-perfect scores |
| Dataset authors' cleaned files instead of our ASR + ICA | 63.8% acc, 52.3% balanced, AUC 0.52 | cleaning is not the reason: same result (sub-086 also drops out here, every epoch fails the 150 uV rule) |

The epoch-split check shows what classic leakage looks like on this dataset: close to 100%.
Their 78% is not that, so we see **no sign of the simple epoch-level leak**. The paper states
that all epochs of a person stay in the same fold, that scaling, augmentation, selection,
calibration and tuning use training people only, and the inner tuning uses GroupKFold by person.
We followed all of that.

## So where does the gap come from? (our best reading)

1. **Small numbers.** 59 people. 78.0% is 46 of 59 correct; its 95% interval is 66-87%
   (Wilson). Our 62.1% (36 of 58) has an interval of 49-73% (Wilson). The intervals
   overlap, and the difference between the two accuracies is not statistically significant
   (Fisher exact p = 0.07). So a good part of the gap could be luck of the split and of
   small implementation choices. What is clear is that our number is no better than always
   guessing AD, while theirs would be well above it.
2. **Pipeline chosen by looking at the outer results.** The paper picks each stage (cleaning,
   epoch length, augmentation, features, selector, classifier) by comparing outer LOSO accuracy,
   then reports the final LOSO accuracy of the winning pipeline. That choice was made on
   AD vs healthy, so it adds optimism mainly there; for AD vs FTD it should matter less.
3. **Details the paper leaves out.** 15 of the 25 complexity features per channel are not
   named; the ICA algorithm, the exact ASR implementation and the chosen k and C per task are
   not reported. Any of these could change a borderline task like AD vs FTD, where the signal,
   if any, is weak. Without their code this cannot be settled.
4. **Accuracy vs balanced accuracy.** With 36 AD and 23 FTD, always guessing AD already gives
   61%. Their balanced accuracy (77.2%) is close to their accuracy, so this is not the reason
   for their number, but it is why our own earlier "63%" was really near chance (balanced 60.5%).

What we can say firmly: **on this dataset, with this pipeline implemented from the paper, AD vs FTD
is not separable beyond chance**, while AD vs healthy reproduces well. This matches our earlier
conclusion that AD vs FTD needs more people, not a cleverer model.

## How we followed the paper (and where we had to guess)

| Step | Paper | Here |
|---|---|---|
| Data | raw ds004504, 19 ch, 500 Hz | same (raw files, not the authors' cleaned derivatives) |
| Filter / resample | 0.5-45 Hz zero-phase FIR, 250 Hz, no notch | same |
| Bad channels | flatline > 5 s, correlation < 0.80, interpolate if <= 2 | same idea; correlation = mean of each channel's 4 best correlations over 5 s windows (our guess); sub-086 (FTD) had 3 bad channels and was dropped -> 58 people for AD vs FTD |
| ASR | burst cutoff 20 SD, max bad channels 0.25 | meegkit ASR with these settings (asrpy does not run on numpy 2) |
| ICA + ICLabel | rank components, 1000 iter, fixed seed; remove eye/muscle/heart/line/channel noise > 0.80 | extended Infomax (algorithm not named in paper); same ICLabel rule; 2.4 components removed on average |
| Reference | average, after cleaning | same |
| Epochs | 10 s, 50% overlap; reject p2p > 150 uV or log-variance > 3.5 SD from person median | same |
| Augmentation | 1 copy per training epoch: gain U(0.95, 1.05) + noise 0.01 x channel SD | same, test people never augmented |
| Features | 266 spectral + 475 complexity + 855 wPLI = 1,596 | same counts; 15 of 25 complexity features are our guess (see `features.py`) |
| Selection | variance < 1e-6, Spearman > 0.95 redundancy (keep higher MI), z-score, MI top-k, k in {50,100,200,400} | same; MI and Spearman computed on non-augmented, non-overlapping training epochs (speed) |
| Classifier | linear SVM, balanced class weights, C in {0.01, 0.1, 1, 10}, inner 5-fold GroupKFold | same; inner score = person-level balanced accuracy |
| Probabilities | sigmoid calibration inside the training part | same (3-fold by person) |
| Person decision | mean of epoch probabilities | same |
| Outer | LOSO | same, plus our usual 5-fold x 3 repeats |

## Reproduce

Heavy: about 30 min cleaning, 1 h features per source, and 30-90 min per task for LOSO on
4 cores. Run in the cloud or overnight.

```bash
make data-raw           # raw ds004504 over HTTPS (~2 GB)
make data               # dataset authors' cleaned derivatives (only for the comparison)
make curtin-preprocess  # ASR + ICA + ICLabel -> data/curtin/clean/
make curtin-features    # 1,596 features per 10 s epoch, both sources
make curtin-eval        # all parts; results/curtin/<part>_<source>.json
```

Raw numbers: `results/curtin/loso_clean.json` (per task: metrics with bootstrap 95% CIs,
chosen k and C per fold, most-selected features, per-person probabilities), `nested_clean.json`,
`perm_clean.json`, `leak_select_clean.json`, `leak_epoch_clean.json`, `loso_derivatives.json`.
