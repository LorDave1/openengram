# drug_repurposing

**Status:** ✅ first honest baseline (Hetionet). Open for contributors.

> **Research hypotheses only.** Nothing here is advice to take, stop or change any medication.
> A drug ranking high here means "a computer found links in a database", not "this works".
> See [SAFETY.md](../../SAFETY.md).

**Question:** can open biomedical knowledge graphs point to already-approved drugs worth testing
for Alzheimer's disease (AD), and how much should we trust such rankings?

**Data:** [Hetionet v1.0](https://het.io) (Himmelstein et al., eLife 2017, CC0): 1,552 approved
small-molecule drugs, 137 diseases, 20,945 genes, 2.25 M links. AD has 196 linked genes, 4 drugs
that "treat" it (donepezil, galantamine, rivastigmine, memantine) and 5 that "palliate" symptoms.
PrimeKG (newer, larger) could not be downloaded from our build environment and is the obvious
next step (see below).

## Headline results

**In plain words:** the methods *seem* to work (they put two of the four approved AD drugs in the
top 4%), but that success is mostly circular. The AD gene list already contains the drugs' own
targets (e.g. ACHE, the enzyme donepezil blocks) *because* those drugs exist. Remove just those
8 genes (of 196) and every method finds the approved drugs no better than chance. Meanwhile, drugs
that **already failed** in AD trials rank in the top 10–20%. So these rankings mostly echo what
researchers already believed, including beliefs that turned out wrong. They are a starting point
for reading the literature, not evidence.

### 1. Do the methods work on other diseases? (all AD links hidden)

Mean AUROC for ranking a disease's known treatments among all 1,552 drugs (0.5 = chance).
"Strict" removes, for each test disease, the genes that are targets of its own known drugs.

| Method | Diseases | Standard | Strict |
|---|---|---|---|
| Network proximity (drug targets ↔ disease genes in protein network) | 56 | 0.66 | 0.57 |
| Popularity only ("drugs that already treat many diseases") | 76 | 0.78 | 0.78 |
| Metapath model (Rephetio-style, 5-fold CV grouped by disease) | 76 | 0.85 | 0.80 |
| Metapath model without the popularity feature | 76 | **0.88** | **0.83** |

The supervised model is fairly good on *other* diseases, mainly by spotting drugs similar to
drugs that already treat that disease or a similar disease.

### 2. Alzheimer's: where do the 4 approved drugs land? (rank out of 1,552; lower = better)

| Method | Galantamine | Rivastigmine | Donepezil | Memantine | AUROC | AUROC strict |
|---|---|---|---|---|---|---|
| Popularity only | 388 | 440 | 486 | 508 | 0.71 | n/a |
| Network proximity | 47 | 42 | 420 | 453 | 0.85 | **0.52** |
| Metapath model | 219 | 399 | 461 | 483 | 0.75 | **0.51** |
| Metapath model, no popularity | 90 | 204 | 329 | 423 | 0.83 | **0.32** |
| Combined (proximity + model, no popularity) | 20 | 60 | 293 | 370 | 0.88 | **0.42** |

Strict = the 8 AD genes that are targets of these 4 drugs removed (CHRNA4, CHRNA7, CHRNB2,
CYP2D6, GRIN2B, HTR2A, ACHE, BCHE). AD is harder than most diseases here because its approved
drugs are "first in class": few similar drugs treat any similar disease.

### 3. Alzheimer's: where do drugs that already failed land?

17 approved drugs that were tested in AD randomised trials and failed (NSAIDs, statins,
glitazones, losartan, minocycline, valacyclovir, ...), listed with references in
[`benchmark/ad_drugs.csv`](benchmark/ad_drugs.csv). If a method had real foresight, they would
rank near the middle (50%).

| Method | Median percentile of failed drugs | Failed drugs in top 10% |
|---|---|---|
| Popularity only | 11% | 7 of 17 |
| Network proximity | 34% | 2 of 17 |
| Metapath model, no popularity | 10% | 8 of 17 |
| Combined | 19% | 5 of 17 |

Failed drugs rank *high*. The methods reward drugs that are well studied and hit genes already
linked to AD, which is exactly how those trials were chosen in the first place.

Sildenafil, the famous network-medicine candidate (Fang et al., Nat Aging 2021), ranks only
630th here, and its signal in insurance data was not replicated in a Medicare study
(Desai et al., Brain Commun 2022). Network results depend heavily on which network and gene list
you use.

### 4. The top of the list, read critically

Full ranking: [`results/drug_repurposing/ad_ranking.csv`](../../results/drug_repurposing/ad_ranking.csv)
(column `ad_genes_targeted` shows which AD-linked genes each drug hits directly). Annotations
below are our own reading, not validated:

| Pattern in the top 30 | Examples (combined rank) | Why it is weak evidence |
|---|---|---|
| Same mechanism as existing AD drugs (acetylcholine system) | varenicline 1, physostigmine 6, echothiophate 9, nicotine 15 | Rediscovers the known symptomatic mechanism; vanishes in the strict setting |
| Anti-inflammatory (COX / PTGS1-2) | mesalazine 3, diflunisal 17, aspirin 21 | Naproxen, celecoxib and rofecoxib already failed in AD trials |
| PPARG (glitazones and relatives) | mesalazine 3, balsalazide 19, pioglitazone 25 | Pioglitazone and rosiglitazone already failed |
| **Wrong direction** | candoxatril 2 (blocks neprilysin), bacitracin 7 (blocks IDE) | Both enzymes *break down* amyloid-β; blocking them could plausibly make things worse. Graphs record "linked", not "helps" or "harms" |
| Cancer chemotherapy | cisplatin 11, carboplatin 13, etoposide 23 | Hit hub genes; toxicity rules out long-term use |

A few names in the top 100 match ideas that researchers are already exploring independently,
for example lithium (GSK3; Aron et al., Nature 2025), diflunisal-like transthyretin stabilisers
(e.g. iododiflunisal, J Alzheimers Dis) and maraviroc (CCR5). That overlap is mildly reassuring
about the data, but it is not new evidence for any of them.

## Methods

1. **Hide the answer.** All AD "treats" and "palliates" links are removed before any scoring.
2. **Network proximity** (`proximity.py`; Guney et al., Nat Commun 2016): average shortest
   distance from each drug's protein targets to the nearest AD gene in the protein-interaction
   network, turned into a z-score against 1,000 random target and gene sets of matching degree.
   Validated on every other disease with ≥ 3 treated drugs and ≥ 5 genes.
3. **Metapath model** (`metapaths.py`; simplified Project Rephetio): 12 degree-weighted path
   counts per drug–disease pair (drug targets ↔ disease genes, via pathways or biological
   processes; expression-signature reversal; similar drugs treat the disease; drug treats a
   similar disease), plus an optional popularity feature. L2 logistic regression. Evaluated with
   5-fold cross-validation grouped by disease (a test disease's links are hidden while building
   features). Paths that could pass back through the pair itself are removed, so a pair's own
   label never leaks into its features.
4. **Combined:** average of the proximity and no-popularity model ranks.
5. **Strict sensitivity:** delete disease–gene links to genes that are targets of that disease's
   own known drugs, then repeat everything.
6. **Benchmark** (`benchmark/ad_drugs.csv`): approved AD drugs, failed AD trials, mixed and
   ongoing trials, each with a reference. Semaglutide (failed EVOKE/EVOKE+ 2025), brexpiprazole
   and insulin are not in Hetionet.

## Reproduce

```bash
make data-hetionet      # ~15 MB, checksum verified
make drug-repurposing   # ~30 s on a laptop CPU, < 3 GB RAM
```

Outputs in `results/drug_repurposing/`: `summary.json`, `ad_ranking.csv`,
`cv_per_disease.csv`, `proximity_per_disease.csv`. Seed fixed (0).

## Limitations

- Hetionet is from 2017; newer drug–target and gene data are missing.
- Gene lists are curated from the literature, so popular hypotheses are over-represented.
- Graph links have no direction (activates vs inhibits) and no dose, brain penetration or safety.
- Only 4 true positives for AD, all symptomatic drugs; no approved drug slows AD in this data.
- Small molecules only: antibodies (lecanemab, donanemab) and peptides (semaglutide) are absent.

## Next steps (contributions welcome)

1. **PrimeKG** (2023, includes off-label use and contraindications) and newer drug–target data.
2. **Direction-aware scoring**: use expression signatures (e.g. LINCS / CMap) so that a drug
   must push AD-related genes in the *right* direction.
3. **Time-split test**: build on data up to year X and check whether the ranking predicts trials
   started after X.
4. **Real-world data check** of a handful of hypotheses in open cohort data, with proper
   target-trial emulation (requires partners with data access).
