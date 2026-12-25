#!/usr/bin/env bash
# Open regional maps for the late-stage tau-spread analysis
# (modules/tau_spread_simulation/src/late_stages.py). All small, no account needed.
#
#  1. ENIGMA Toolbox (BSD 3-Clause), MICA-MNI/ENIGMA:
#       - HCP group-average FUNCTIONAL connectivity, Desikan-Killiany + subcortex
#         (used to derive the principal functional-connectivity gradient)
#       - Desikan-Killiany and von Economo-Koskinas cytoarchitectonic labels on the
#         conte69 32k surface, plus the conte69 spheres (for the spin test)
#  2. Allen Human Brain Atlas microarray, already parcellated to Desikan-Killiany by the
#     ENIGMA developers (saratheriver/enigma-extra, the file ENIGMA's fetch_ahba() reads).
#     Underlying data (c) Allen Institute for Brain Science, free for research use with
#     citation: https://alleninstitute.org/legal/terms-use/   ~20 MB.
set -euo pipefail

OUT=data/regional_maps
mkdir -p "$OUT"

ENIG=https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox
for f in \
    datasets/matrices/hcp_connectivity/funcMatrix_with_sctx.csv \
    datasets/matrices/hcp_connectivity/funcLabels_with_sctx.csv \
    datasets/parcellations/aparc_conte69.csv \
    datasets/parcellations/economo_koskinas_conte69.csv \
    datasets/surfaces/conte69_32k_lh_sphere.gii \
    datasets/surfaces/conte69_32k_lh.gii \
    datasets/surfaces/conte69_32k_rh.gii \
    datasets/surfaces/conte69_32k_rh_sphere.gii ; do
  curl -sSfL "$ENIG/$f" -o "$OUT/$(basename "$f")"
done

AHBA=https://raw.githubusercontent.com/saratheriver/enigma-extra/master/ahba/allgenes_stable_r0.2.csv
curl -sSfL "$AHBA" -o "$OUT/ahba_dk_allgenes_stable_r0.2.csv"

echo "Saved to $OUT"
ls -la "$OUT"
