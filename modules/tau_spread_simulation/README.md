# tau_spread_simulation

**Status:** ✅ first baseline working (network diffusion model on an open connectome).

## Question

In Alzheimer's disease, an abnormal form of the protein **tau** builds up in the brain in a
strikingly regular order. Pathologists describe that order as the **Braak stages**: it starts in
the entorhinal cortex (a small patch of medial temporal lobe), then the hippocampus and nearby
temporal areas, then wider temporal and parietal cortex, and only at the end the primary visual
and motor cortex.

One popular explanation is that tau spreads along the brain's own wiring, like something diffusing
through a network. This module asks a concrete version of that:

> If you put tau in the entorhinal cortex of a **healthy** group-average connectome and let it
> simply diffuse, does it reach the other regions in Braak order?

## What we did

* **Connectome:** group-average structural connectivity from the
  [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA) (HCP subjects, BSD-3 licensed, ~26 KB),
  Desikan-Killiany parcellation: 68 cortical + 14 subcortical regions.
* **Model:** the network diffusion model of
  [Raj, Kuceyeski & Weiner (2012)](https://doi.org/10.1016/j.neuron.2011.12.040):
  `x(t) = exp(-L t) x0`, where `L` is the normalised graph Laplacian and `x0` is all tau in the seed.
* **Score:** for each region, the model time at which it reaches half its own maximum ("arrival
  time"); then the Spearman correlation between arrival time and that region's Braak stage, using
  the tau-PET Braak ROI grouping of Schöll et al. 2016 / Cho et al. 2016 (72 of the 82 regions have
  a Braak stage).
* **Honest baselines**, because a single number means nothing on its own:
  1. run the same model from **every** region as the seed (41 bilateral regions);
  2. run it on **200 degree-preserving rewired** connectomes (same regions, same number and
     strength of connections, wiring shuffled);
  3. a model with **no diffusion at all**: regions with more connections simply get tau earlier.

## Results

`results/tau_spread/ndm_braak.json`, figure `results/tau_spread/ndm_braak.png`.

| | Spearman rho with Braak stage |
|---|---|
| **Entorhinal seed, real connectome** | **0.65** |
| Rewired connectomes (200 runs), mean | 0.13 (95th percentile 0.31) → p = 0.005 |
| Median over all 41 possible seeds | 0.05 |
| "More connections = earlier", no diffusion | 0.04 |

* The entorhinal cortex is the **best of all 41 possible seeds** (next: temporal pole 0.51,
  parahippocampal 0.50, fusiform 0.47 — all medial-temporal neighbours).
* The result depends on the **real wiring**: shuffling the connections while keeping each region's
  number and strength of connections destroys it (p = 0.005).
* It is not just "hubs first": the connection-count-only model scores ~0.
* Mean arrival time rises with stage: I-II 0.18, III 0.39, IV 0.91, V 1.91 (arbitrary units).

### What does *not* work

**Braak V and VI are not separated.** Stage VI (primary visual and motor cortex) arrives at 1.82,
*slightly earlier* than stage V (1.91) — the wrong order. Plain diffusion gets the early, medial
temporal part of the Braak sequence right and then flattens out: in the model the whole cortex
fills up at roughly the same late time, while in real brains the primary sensory and motor areas
are spared until the very end. So this baseline reproduces the beginning of the story, not the end.

The score is stable across arrival thresholds (rho 0.63-0.65 for 20%-70% of regional max), so that
gap is a property of the model, not of our scoring choice.

**Follow-up:** we went after this gap in [LATE_STAGES.md](LATE_STAGES.md) — richer models
(production, clearance, saturation), five regional "selective vulnerability" maps, a held-out
test and a spin test. Short version: **we did not fix it, and we no longer think it is fixable
at this resolution with this kind of model.** Adding production and clearance makes the fit
*worse*; vulnerability weighting only helps while the parameters can see the answer; and
moving one region (the cuneus) between stage V and stage VI, as published ROI definitions
disagree about, removes the discrepancy altogether.

## Honest limits

* The connectome is a **group average of healthy young adults**, not of people with dementia.
* Braak stages are **post-mortem pathology grouped into coarse regions**; mapping them onto a
  68-region atlas loses detail, and 10 subcortical regions have no stage at all.
* Diffusion is **linear and passive**: no production of tau, no clearance, no selective
  vulnerability of particular cell types, no amyloid. Models that add those terms (e.g. network
  diffusion with local growth, or "epidemic spreading" models) are the obvious next step.
* Model time is in **arbitrary units**: nothing here is calibrated to years, and nothing here
  applies to any individual person. Research only, not a medical device (see [SAFETY.md](../../SAFETY.md)).

## Reproduce

```bash
make setup
make data-connectome     # ~26 KB
make tau-spread          # ~25 s on 4 cores
```

## Open for contributors

Good next steps, roughly in order of difficulty:

1. ~~**Add tau production and clearance** and check whether Braak V vs VI finally separates.~~
   Done in [LATE_STAGES.md](LATE_STAGES.md) — it makes the fit worse.
2. ~~**Selective vulnerability:** weight regions by an open gene-expression map.~~ Done — MAPT,
   APOE, gene PC1, functional gradients and von Economo cortical types are all in
   [LATE_STAGES.md](LATE_STAGES.md). None of them survives a held-out test.
3. **Compare with real tau-PET:** published group-average tau-PET SUVR per Desikan-Killiany region
   instead of coarse Braak stages. We looked for an openly licensed table and found none — if you
   know of one, please open an issue.
4. **Other connectomes / finer parcellations:** does the result hold on a different atlas or a
   different group average? The ENIGMA Toolbox also ships Schaefer-100/200/300/400 and Glasser-360
   group averages, which would directly test whether Braak V vs VI is separable at finer
   resolution — see [LATE_STAGES.md](LATE_STAGES.md).
5. **The real myelin map** (HCP S1200 T1w/T2w), which our build environment could not download.

Open an issue titled `[tau_spread_simulation] <your idea>` before starting a big piece of work, and
read [CONTRIBUTING.md](../../CONTRIBUTING.md).
