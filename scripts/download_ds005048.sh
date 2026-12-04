#!/usr/bin/env bash
# Downloads OpenNeuro ds005048 (~0.4 GB, CC0, no account needed): EEG during 40 Hz auditory
# stimulation, Tehran University of Medical Sciences. 17 AD, 6 MCI, 10 healthy (+2 unlabeled).
set -euo pipefail
DEST=data/ds005048
mkdir -p "$DEST"
aws s3 sync --no-sign-request --only-show-errors --exclude ".datalad/*" s3://openneuro.org/ds005048/ "$DEST/"
echo "done: $DEST"
