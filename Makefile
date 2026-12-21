# One command rebuilds every published number.
#   make reproduce
#
# No API keys, no accounts, no Kaggle login. The only network access is a
# single clone of the MIT-licensed generator at a pinned commit.
#
# The analysis imports no third-party package. Faker and numpy are the
# generator's own dependencies, used only by src/sparkov_driver.py, which runs
# under a throwaway venv in vendor/ and never under this interpreter.

PY := cd src && PYTHONPATH=. python3

.PHONY: reproduce data describe audit baselines rules clean distclean

reproduce: data describe audit baselines rules
	@echo
	@echo "Rebuilt every published number."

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

## the rule set: per-rule and combined metrics, training data only
rules:
	$(PY) run_rules.py

clean:
	rm -f data/fraud.db data/describe.json data/signal_audit.json \
	      data/baselines.json data/rules_train.json data/category_norms.json

## also discard the 545 MB of generated CSVs and the vendored generator
distclean: clean
	rm -rf data/raw vendor
