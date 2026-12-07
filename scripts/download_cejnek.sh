#!/usr/bin/env bash
# Cejnek EEG dataset, Figshare version 1.
# DOI: 10.6084/m9.figshare.5450293.v1
# Research audit only. Keep raw data outside the repository.

set -euo pipefail

URL="https://ndownloader.figshare.com/files/9423433"
EXPECTED_SIZE=305894766
EXPECTED_MD5="3ebb58a06078679379c871edb2b387fc"
EXPECTED_SHA256="180fd998a5260f20b57a95a5b3c7f7c8e86b00dc35db009d1475a1344e94277f"

if [ "$#" -ne 1 ]; then
    echo "Usage: bash scripts/download_cejnek.sh /path/outside/repository"
    exit 1
fi

for cmd in curl python3 git mktemp; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "Missing required command: $cmd" >&2
        exit 1
    fi
done

REPO_ROOT="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

DEST="$(python3 - "$1" "$REPO_ROOT" <<'PY'
import sys
from pathlib import Path

dest = Path(sys.argv[1]).expanduser().resolve()
repo = Path(sys.argv[2]).resolve()

if dest.is_relative_to(repo):
    sys.exit("Destination must be outside the repository.")

print(dest)
PY
)"

mkdir -p "$DEST"

ARCHIVE="$DEST/dataset.zip"

if [ -e "$ARCHIVE" ] || [ -L "$ARCHIVE" ]; then
    echo "Refusing to overwrite: $ARCHIVE" >&2
    exit 1
fi

TEMP_FILE="$(mktemp "$DEST/.cejnek-download.XXXXXXXX")"
trap 'rm -f -- "$TEMP_FILE"' EXIT

echo "Downloading Cejnek EEG dataset..."

curl --fail --location --retry 3 \
    --proto '=https' --proto-redir '=https' \
    --output "$TEMP_FILE" "$URL"

python3 - "$TEMP_FILE" "$ARCHIVE" \
    "$EXPECTED_SIZE" "$EXPECTED_MD5" "$EXPECTED_SHA256" <<'PY'
import hashlib
import os
import sys
from pathlib import Path

source = Path(sys.argv[1])
target = Path(sys.argv[2])
expected_size = int(sys.argv[3])
expected_md5 = sys.argv[4]
expected_sha256 = sys.argv[5]

if source.stat().st_size != expected_size:
    sys.exit("Archive size verification failed.")

md5 = hashlib.md5(usedforsecurity=False)
sha256 = hashlib.sha256()

with source.open("rb") as file:
    for chunk in iter(lambda: file.read(1024 * 1024), b""):
        md5.update(chunk)
        sha256.update(chunk)

if md5.hexdigest() != expected_md5:
    sys.exit("MD5 verification failed.")

if sha256.hexdigest() != expected_sha256:
    sys.exit("SHA-256 verification failed.")

# Publish the verified archive without overwriting an existing file.
os.link(source, target)

print("Archive size: verified")
print("MD5: verified")
print("SHA-256: verified")
PY

echo "Download complete: $ARCHIVE"
echo "Extract the verified archive outside the repository."
echo "Research audit only; model evaluation is not authorized."