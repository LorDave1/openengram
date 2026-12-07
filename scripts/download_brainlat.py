"""Download the BrainLat resting-state EEG (Synapse syn51549340, CC0) for AD, bvFTD and healthy.

BrainLat: Prado et al. (2023), Scientific Data 10:889, doi:10.1038/s41597-023-02806-8.
EEG needs no access request, only a free Synapse account (https://www.synapse.org).
Never put your token in this repository. Either
  - export SYNAPSE_AUTH_TOKEN=...   (a personal access token with "Download" scope), or
  - run `synapse config` once, which stores it in ~/.synapseConfig.

Result: data/brainlat/<1_AD|2_bvFTD|5_HC>/<AR|CL>/sub-X/eeg/*.set plus the per-group
Demographics/Cognition/Records CSVs. Parkinson's and MS folders are skipped.
"""
import argparse
from pathlib import Path

import synapseclient
import synapseutils

FOLDERS = {"1_AD": "syn53222482", "2_bvFTD": "syn53222483", "5_HC": "syn53222486"}
DICTIONARY = "syn52742636"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=Path("data/brainlat"))
    a = ap.parse_args()
    syn = synapseclient.Synapse(skip_checks=True)
    syn.login(silent=True)  # token from SYNAPSE_AUTH_TOKEN or ~/.synapseConfig
    for name, sid in FOLDERS.items():
        files = synapseutils.syncFromSynapse(syn, sid, path=str(a.dest / name), ifcollision="keep.local")
        print(name, len(files), "files", flush=True)
    syn.get(DICTIONARY, downloadLocation=str(a.dest), ifcollision="keep.local")
    print("done:", a.dest)
