#!/usr/bin/env bash
# Downloads the RAW (uncleaned) EEG of OpenNeuro ds004504 (~2.1 GB, CC0, no account needed).
# Needed only for the Curtin 2026 replication, which does its own ASR + ICA cleaning.
# Uses plain HTTPS (curl), so the AWS CLI is not required.
set -euo pipefail
DEST=data/ds004504
BASE=https://s3.amazonaws.com/openneuro.org/ds004504
mkdir -p "$DEST"
for f in participants.tsv participants.json; do curl -sf -o "$DEST/$f" "$BASE/$f"; done
seq -f "sub-%03g" 1 88 | xargs -P 8 -I{} sh -c \
  'mkdir -p "'"$DEST"'/{}/eeg" && curl -sf -o "'"$DEST"'/{}/eeg/{}_task-eyesclosed_eeg.set" "'"$BASE"'/{}/eeg/{}_task-eyesclosed_eeg.set"'
echo "done: $DEST"
