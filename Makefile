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

.PHONY: reproduce data describe audit baselines rules sweep sets shadow \
        challenger holdout clean distclean

reproduce: data describe audit baselines rules sweep sets shadow challenger holdout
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

## what each rule buys at every price, on its own
sweep:
	$(PY) sweep.py

## three candidate sets at matched budgets; freeze the chosen one
sets:
	$(PY) compare_sets.py

## the question a fraud team actually asks
shadow:
	$(PY) shadow.py off unusual_hour_for_customer

## fit the logistic challenger on training rows and freeze it
challenger:
	$(PY) fit_challenger.py

## open the holdout, against artefacts frozen beforehand
holdout:
	$(PY) evaluate_holdout.py

clean:
	rm -f data/fraud.db data/describe.json data/signal_audit.json \
	      data/baselines.json data/rules_train.json data/category_norms.json \
	      data/sweep.json data/set_comparison.json data/frozen_rules.json \
	      data/shadow.json data/frozen_model.json data/holdout_results.json

## also discard the 545 MB of generated CSVs and the vendored generator
distclean: clean
	rm -rf data/raw vendor
