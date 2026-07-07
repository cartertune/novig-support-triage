PY ?= python3

.PHONY: test eval predict-eval-set

test:
	$(PY) -m pytest -q

# Live targets source .env — the anthropic SDK reads only the process environment.
eval:
	set -a; . ./.env; set +a; $(PY) eval.py --split train

predict-eval-set:
	set -a; . ./.env; set +a; $(PY) eval.py --split eval
