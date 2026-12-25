PY=.venv/bin/python
export PYTORCH_ENABLE_MPS_FALLBACK=1

setup:
	uv venv -p 3.12 .venv && uv pip install --python $(PY) -r requirements.txt

data:
	bash scripts/download_ds004504.sh

eeg-features:
	nice -n 10 $(PY) modules/eeg_dementia/src/features.py

eeg-baseline:
	nice -n 10 $(PY) modules/eeg_dementia/src/baseline.py

eeg-features-v2:
	nice -n 10 $(PY) modules/eeg_dementia/src/features_v2.py

eeg-nested:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_v2.py

eeg-cnn:
	nice -n 10 $(PY) modules/eeg_dementia/src/cnn.py

data-photic:
	bash scripts/download_ds006036.sh

eeg-features-v3:
	nice -n 10 $(PY) modules/eeg_dementia/src/features_v3.py
	nice -n 10 $(PY) modules/eeg_dementia/src/features_v2.py --root data/ds006036 --deriv derivatives/eeglab --task photomark --out data/features_v2_photic.parquet

eeg-nested-v3:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_v3.py --mode nested

eeg-nested-v3-photic:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_v3.py --mode nested --photic

data-ds005048:
	bash scripts/download_ds005048.sh

eeg-features-harmonized:
	nice -n 10 $(PY) modules/eeg_dementia/src/features_harmonized.py

eeg-ds005048:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_ds005048.py --outdir results/ds005048

# Curtin 2026 replication (arXiv:2609.22092). Heavy: ~30 min cleaning + ~1 h features +
# several hours of leave-one-person-out evaluation on 4 cores. Run in the cloud or overnight.
data-raw:
	bash scripts/download_ds004504_raw.sh

curtin-preprocess:
	nice -n 10 $(PY) modules/eeg_dementia/src/curtin/preprocess.py

curtin-features:
	OMP_NUM_THREADS=1 nice -n 10 $(PY) modules/eeg_dementia/src/curtin/features.py --source clean
	OMP_NUM_THREADS=1 nice -n 10 $(PY) modules/eeg_dementia/src/curtin/features.py --source derivatives

curtin-eval:
	for p in loso leak_select leak_epoch nested perm; do \
	  OMP_NUM_THREADS=1 nice -n 10 $(PY) modules/eeg_dementia/src/curtin/evaluate.py --part $$p --tasks AD_vs_FTD; done
	OMP_NUM_THREADS=1 nice -n 10 $(PY) modules/eeg_dementia/src/curtin/evaluate.py --part loso --tasks AD_vs_FTD --source derivatives
	OMP_NUM_THREADS=1 nice -n 10 $(PY) modules/eeg_dementia/src/curtin/evaluate.py --part loso --tasks AD_vs_CN FTD_vs_CN 3class

# Drug repurposing on Hetionet (modules/drug_repurposing). Light: ~30 s, < 3 GB RAM.
data-hetionet:
	bash scripts/download_hetionet.sh

drug-repurposing:
	nice -n 10 $(PY) modules/drug_repurposing/src/run.py

data-brainlat:
	$(PY) scripts/download_brainlat.py

eeg-features-brainlat:
	nice -n 10 $(PY) modules/eeg_dementia/src/features_harmonized.py --hf 40 --datasets brainlat ds004504

eeg-brainlat:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_brainlat.py --linear-only

# Tau spread simulation (modules/tau_spread_simulation). Light: ~25 s, < 1 GB RAM.
data-connectome:
	bash scripts/download_connectome.sh

tau-spread:
	nice -n 10 $(PY) modules/tau_spread_simulation/src/ndm.py --plot

# One multi-site training set from ds004504 + BrainLat + ds005048. ~30 min on 4 cores.
# Needs: make data data-ds005048 data-brainlat
eeg-features-pooled:
	nice -n 10 $(PY) modules/eeg_dementia/src/features_harmonized.py --hf 40 --datasets ds004504 brainlat ds005048

eeg-pooled:
	nice -n 10 $(PY) modules/eeg_dementia/src/evaluate_pooled.py
