# One command rebuilds every published number.
#   make reproduce
#
# No API keys, no accounts, no Kaggle login. The only network access is a
# single clone of the MIT-licensed generator at a pinned commit.
#
# Nothing in src/ imports a third-party package. Faker and numpy are the
# generator's own dependencies and live in a throwaway venv under vendor/.

PY := cd src && PYTHONPATH=. python3

.PHONY: reproduce data describe audit baselines clean distclean

reproduce: data describe audit baselines
	@echo
	@echo "Evening 1 complete."

## 1. fetch the pinned generator and produce the study dataset
data:
	$(PY) sparkov.py
	$(PY) ingest.py

## class balance, the shape of the fraud, and the power check on the split
describe:
	$(PY) describe.py

## can this data support each rule family at all?
audit:
	$(PY) signal_audit.py

## B0: the single amount threshold every method has to beat
baselines:
	$(PY) run_baselines.py

clean:
	rm -f data/fraud.db data/describe.json data/signal_audit.json data/baselines.json

## also discard the 545 MB of generated CSVs and the vendored generator
distclean: clean
	rm -rf data/raw vendor
