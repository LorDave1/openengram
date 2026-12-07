#!/usr/bin/env bash
# Downloads Hetionet v1.0 (Himmelstein et al. 2017, eLife; CC0 1.0): ~12 MB edges + 2.5 MB nodes.
# 47k nodes (1,552 approved small-molecule drugs, 137 diseases, 20,945 genes ...), 2.25M edges.
set -euo pipefail
DEST=data/hetionet
mkdir -p "$DEST"
BASE=https://media.githubusercontent.com/media/hetio/hetionet/main/hetnet/tsv
curl -sfL -o "$DEST/hetionet-v1.0-edges.sif.gz" "$BASE/hetionet-v1.0-edges.sif.gz"
curl -sfL -o "$DEST/hetionet-v1.0-nodes.tsv" "https://raw.githubusercontent.com/hetio/hetionet/main/hetnet/tsv/hetionet-v1.0-nodes.tsv"
SUM="sha256sum"; command -v sha256sum >/dev/null || SUM="shasum -a 256"
cat > "$DEST/SHA256SUMS" <<SUMS
611f0411ac666be4e0270e54bbca67407e14720bfc3099311f0f5eec25c5a947  $DEST/hetionet-v1.0-edges.sif.gz
3ad9eb86c031df8bc7d5efefa6edc93562182eb9a6a71e5129d3f18b9d42c50e  $DEST/hetionet-v1.0-nodes.tsv
SUMS
$SUM -c "$DEST/SHA256SUMS"
echo "done: $DEST"
