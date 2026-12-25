# Why the model gets the LATE Braak stages wrong

**Status:** ✅ run and reported. **Headline: we did not fix it, and we now think the honest
answer is that this question cannot be settled at this resolution with this kind of model.**

Follow-up to the baseline in [README.md](README.md) (PR #31). There, plain network diffusion
seeded in the entorhinal cortex matched the Braak staging at Spearman rho **0.65** — the best
of all 41 possible seeds, p = 0.005 against degree-preserving rewired connectomes — but put
Braak stage **VI** (primary visual and motor cortex) *slightly earlier* than stage **V**,
which is the wrong way round.

Code: [`src/late_stages.py`](src/late_stages.py) and [`src/maps.py`](src/maps.py).
Results: `results/tau_spread/late_stages.json`, figure `results/tau_spread/late_stages.png`.

```bash
make setup
make data-connectome      # ~26 KB
make data-regional-maps   # ~21 MB
make tau-late-stages      # ~12 min on 4 cores
```

---

## 1. Part of the "failure" is a disagreement between papers, not a failure of the model

Published tau-PET "Braak ROI" definitions do not agree on which Desikan-Killiany regions are
stage V and which are stage VI. The **cuneus** in particular moves between them depending on
the tracer generation (Macedo et al. 2023, *J Nucl Med* 64:1171 reviews 21 studies and finds
stage V regions "varied considerably"). Most papers avoid the problem entirely and merge the
two into a single "V/VI" ROI.

We re-scored the *same* linear diffusion run under three published conventions:

| Braak ROI convention | rho with Braak stage | AUC: does stage VI arrive after stage V? |
|---|---|---|
| ADNI-Berkeley style (cuneus in VI) — what PR #31 used | 0.652 | **0.437** (wrong order) |
| Therriault et al. 2022 (cuneus in V) | 0.683 | **0.519** (chance, no longer wrong) |
| Schöll 2016 / Maass 2017 / Baker 2017 (V and VI merged) | 0.719 | not applicable |

AUC here is the probability that a randomly picked stage-VI region arrives later than a
randomly picked stage-V region: 1.0 is perfect, 0.5 is chance, below 0.5 is the wrong order.

**Moving one pair of regions removes the entire effect.** The contrast rests on 10 bilateral
stage-VI regions against 34 stage-V regions, and the field has not agreed on the boundary. A
claim that "the model reproduces/does not reproduce Braak V vs VI" at this resolution is
weaker than it sounds, whichever direction it points.

## 2. There *is* a little signal separating V from VI — but it is spatial, not connectomic

Before adding terms to a model, it is worth asking whether the thing being modelled is there
at all. We gave a classifier every topological and geometric feature a spreading model could
possibly use — connection strength, shortest-path distance from the seed, communicability
from the seed, clustering, and straight-line distance from the entorhinal cortex — and let it
fit the true stage V / stage VI labels, with leave-one-out validation.

* Leave-one-out AUC **0.77**, against a label-permutation null of 0.47 (5,000 permutations,
  **p = 0.014**). So the two groups are not identical.
* But the only feature that is individually significant is **straight-line distance from the
  entorhinal cortex** (rho = 0.37, p = 0.013). Connection strength (p = 0.60), path distance
  from the seed (p = 0.36), communicability (p = 0.93) and clustering (p = 0.22) are all at
  chance.

So the little that distinguishes stage VI from stage V in this atlas is **where the regions
are in space**, not how they are wired. A diffusion model on a connectome has no term for
that, and this is a fitted upper bound — a real model has to do worse.

## 3. Adding production and clearance (FKPP) makes it *worse*, not better

The first "obvious next step" we listed in PR #31 was local production and clearance:

`dx/dt = -L x + alpha * x * (1 - x) - gamma * x`

Swept over alpha ∈ {0.25 … 4} and gamma ∈ {0 … 0.5}, picking the best by rho:

| Model | best rho | AUC (VI after V) | fitted parameters |
|---|---|---|---|
| M0 plain linear diffusion (PR #31) | 0.652 | 0.437 | — |
| M1 FKPP (production, saturating) | **0.636** | **0.365** | alpha = 4 |
| M2 FKPP + uniform clearance | **0.644** | **0.391** | alpha = 4, gamma = 0.05 |

Both are *below* plain diffusion, on the overall fit and on the late-stage order. Giving a
model two extra free parameters and watching it get worse is a real result, and it matches
the literature: Raj et al. 2021 (*Brain Connectivity*, doi:10.1089/brain.2020.0841) report
that adding aggregation leaves the regional topography "roughly similar" and mainly changes
the time course, and Chaggar et al. 2025 (*PLoS Biol*, doi:10.1371/journal.pbio.3003241)
find that homogeneous FKPP cannot represent regional differences at all — their winning model
puts a separate carrying capacity into every region, measured from PET, rather than deriving
one.

(The real connectome still matters: searching the same alpha/gamma grid on 200
degree-preserving rewired connectomes gives mean rho 0.37, 95th percentile 0.43, **p =
0.005** against the best FKPP fit. The *wiring* result of PR #31 survives; it is the late
stages that do not.)

## 4. Regional vulnerability: looks like a fix, is not one

We then weighted either the local production rate or the local carrying capacity by a
regional map, `exp(w · z)` with z the z-scored map and w fitted:

* **MAPT** and **APOE** expression — Allen Human Brain Atlas, already parcellated to
  Desikan-Killiany by the ENIGMA developers;
* **PC1 of Desikan-Killiany gene expression** — the data-driven sensory-to-association axis;
* **functional gradients 1 and 2** — diffusion-map embedding of the HCP group-average
  functional connectome;
* **fraction of each region in a primary von Economo-Koskinas cortical type** (agranular motor
  or granular koniocortex) — the cytoarchitectonic stand-in for myelin content, the one factor
  with a published, explicit link to primary-cortex sparing (Rubinski et al. 2022,
  doi:10.1186/s13195-022-01074-9). **This map is a hand-picked prior**: we chose it knowing
  that primary cortex is spared, and we label it as such in the output.

Fitted on everything, several of them look like a fix:

| Vulnerability map | best rho | AUC (VI after V) | spin-test p | **held-out AUC** |
|---|---|---|---|---|
| APOE expression | **0.793** | **0.863** | 0.001 | **0.375** |
| functional gradient 1 | **0.747** | **0.843** | 0.001 | **0.246** |
| gene PC1 | 0.675 | 0.434 | 0.052 | 0.363 |
| MAPT expression | 0.667 | 0.443 | 0.096 | 0.382 |
| functional gradient 2 | 0.679 | 0.503 | 0.043 | 0.375 |
| von Economo primary fraction *(prior)* | 0.662 | 0.437 | 0.806 | 0.375 |
| *(M0, no vulnerability)* | 0.652 | 0.437 | — | — |

Three things in that table matter more than the first column.

**(a) The held-out column kills it.** Everything to its left is fitted on the same 72 numbers
it is scored on. So we refitted alpha, gamma and w on the **early stages (I–IV) only** and
read the late-stage order off as held-out data. **Every single map gives a held-out AUC of
0.25–0.38 — still the wrong order, no better than M0's 0.437.** The late-stage "fix" does not
survive being held out even once. The left panel of the figure shows this directly: the
held-out curve is flat from stage IV on, exactly like plain diffusion.

**(b) Most of the apparent gain is the map, not the model.** With no spreading at all —
simply ranking regions by the map — APOE expression already reaches rho 0.58 against Braak
stage and AUC 0.92 for V vs VI; functional gradient 1 reaches AUC 0.92; even the von Economo
map reaches AUC 0.86. The information needed to separate stage V from stage VI is *in these
maps*. What we could not do is get a network spreading model to convert it into the right
arrival order.

**(c) APOE is not special among genes.** Of the 12,668 stable AHBA genes, **1,105 track Braak
stage at least as strongly as APOE** (|rho| = 0.583, 91st percentile). MAPT is at |rho| =
0.097 — 10,641 genes do better. This is what you would expect if what is being picked up is
the broad sensory-to-association transcriptional axis rather than anything about tau. We
pre-specified MAPT and APOE from the literature rather than mining the transcriptome, but
with 1,105 genes in the same range, naming one of them is not a finding.

**Nulls.** Every map was tested against 1,000 **spatially matched surrogate maps** — a
parcel-level spin test that rotates the region centroids on the conte69 sphere, so the
surrogate keeps the map's spatial autocorrelation. APOE and functional gradient 1 beat their
surrogates (p = 0.001); gene PC1 (0.052), gradient 2 (0.043) and MAPT (0.096) do not survive
the Bonferroni threshold for 12 searched model families (0.0042); the hand-picked von Economo
prior does nothing at all (p = 0.81). So the two maps whose *fitted* numbers look best are
genuinely not just smooth noise — which makes it all the more telling that they still fail
when held out.

---

## What we think the answer is

1. **Plain diffusion gets the early Braak order right and nothing after stage IV.** That part
   of PR #31 stands, and so does its dependence on real wiring (p = 0.005 against rewired
   connectomes, with the parameter search applied to the nulls too).
2. **The specific "V before VI" failure is fragile.** Move the cuneus to stage V, as
   second-generation-tracer papers do, and it disappears. Most of the field merges V and VI
   for exactly this reason.
3. **At Desikan-Killiany resolution, V vs VI is 10 regions against 34, and what separates them
   is spatial position rather than connectivity.** A fitted upper bound over all topology and
   geometry reaches AUC 0.77; connectivity features alone are at chance.
4. **None of the richer models fixes it.** Homogeneous FKPP makes it worse. Vulnerability
   weighting looks like a fix only while the parameters can see the answer; held out, every
   map fails.

Our reading: **this is the wrong question to keep attacking at this resolution.** Something
that separates primary from association cortex clearly exists in the regional maps — they
separate V from VI at AUC 0.86–0.92 on their own — but a one-coefficient coupling inside a
network spreading model on 68 coarse regions cannot turn it into the right arrival order.
Getting further needs either a finer parcellation, or regional parameters estimated from
actual tau-PET rather than from a seed, which is what the models that *do* reproduce
late-stage sparing actually do (Chaggar et al. 2025; Schäfer et al. 2020 initialise from each
person's own first PET scan).

## Honest limits

* The connectome is a group average of **healthy young adults**. Schoonhoven et al. 2023
  (*Brain*) attribute part of the late-stage mismatch to exactly this.
* Braak stages are **post-mortem pathology mapped onto a coarse atlas**. We have no tau-PET
  SUVR per region to compare against: we looked, and found no openly licensed group-average
  table at Desikan-Killiany resolution. The closest candidates (NeuroVault collection 12296
  from Vogel et al. 2021; the Chaggar et al. 2025 Zenodo record) are either unlicensed or we
  could not verify the licence. If you know of one, please open an issue.
* We could not fetch the HCP S1200 **T1w/T2w myelin map** (the factor with the most direct
  published link to primary-cortex sparing): it lives on `files.osf.io`, which this project's
  build environment cannot reach. The von Economo cortical types are a cytoarchitectonic
  stand-in, not the same measurement. **This is the most worthwhile thing a contributor could
  add** — see below.
* Model time is in **arbitrary units**. Nothing here is calibrated to years and nothing here
  applies to any individual person. Research only, not a medical device — see
  [SAFETY.md](../../SAFETY.md).
* All vulnerability maps are **group averages from different people** than the connectome, and
  AHBA has no samples at all in `R_frontalpole` and `R_temporalpole`.

## Open for contributors

1. **The real myelin map.** Fetch the HCP S1200 T1w/T2w map (`hcps1200 myelinmap`, fsLR 32k)
   through `neuromaps`, parcellate it to Desikan-Killiany with the conte69 labels we already
   download, and run it through `late_stages.py` as another vulnerability map — the plumbing
   is there, it only needs the file. Report the **held-out** AUC, not the fitted one.
2. **A finer parcellation.** The ENIGMA Toolbox also ships Schaefer-100/200/300/400 and
   Glasser-360 group-average connectomes. Does the V-vs-VI contrast become separable at 400
   regions? That is a direct test of point 3 above.
3. **Real tau-PET targets.** If an openly licensed per-region group-average SUVR table exists,
   scoring against it instead of coarse Braak stages would make all of this much sharper.
4. **Regional parameters estimated properly.** A hierarchical fit of per-region carrying
   capacity, in the style of Chaggar et al. 2025, rather than one scalar coupling to a map.

Open an issue titled `[tau_spread_simulation] <your idea>` before starting a big piece of
work, and read [CONTRIBUTING.md](../../CONTRIBUTING.md).
