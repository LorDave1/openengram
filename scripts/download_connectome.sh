#!/usr/bin/env bash
# Group-average structural connectome (HCP, Desikan-Killiany 68 cortical + 14 subcortical)
# shipped with the ENIGMA Toolbox (BSD 3-Clause). ~26 KB, no account needed.
set -euo pipefail
OUT=data/connectome/enigma_hcp
mkdir -p "$OUT"
BASE=https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/datasets/matrices/hcp_connectivity
for f in strucMatrix_with_sctx.csv strucLabels_with_sctx.csv; do
  curl -sSfL "$BASE/$f" -o "$OUT/$f"
done
echo "Saved to $OUT"
