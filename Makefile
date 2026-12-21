PYTHON ?= python3.11
VENV ?= .venv-driver
DRIVER = PYTHONPATH=python:. "$(VENV)/bin/python" -u -m scripts.driver.run
DRIVER_ARGS ?=

.PHONY: help setup check demo evaluate smoke roads forecast
help:
	@echo "make setup     Install dependencies and verify the LC26 weights"
	@echo "make smoke     Drive for one simulated second without a window"
	@echo "make demo      Watch the driver in Chrome"
	@echo "make forecast  Compare Dreamer predictions with 32 game frames"
	@echo "make evaluate  Run a headless lap and save telemetry"
	@echo "make roads     Test road-edge guidance on North Loop"
	@echo "make check     Check public records without installing the game"

setup:
	@$(PYTHON) scripts/driver/setup.py --venv "$(VENV)"
	@$(DRIVER) --prepare

check:
	@$(PYTHON) scripts/limit/verify.py
	@$(PYTHON) scripts/transfer6/results.py
	@$(PYTHON) scripts/showcase/results.py
	@$(PYTHON) scripts/matrix8/results.py
	@$(PYTHON) scripts/matrix8/pace_results.py
	@$(PYTHON) scripts/forecast8/verify.py
	@$(PYTHON) scripts/driver/verify_speed.py
	@$(PYTHON) scripts/guidance8/verify.py
	@$(PYTHON) scripts/guidance8/verify.py --fast

demo evaluate smoke forecast:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@$(DRIVER) $(if $(filter demo,$@),--show) $(DRIVER_ARGS) $(if $(filter smoke,$@),--steps 25) $(if $(filter forecast,$@),--steps 64 --forecast-start 0)

roads:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@PYTHONPATH=python:. "$(VENV)/bin/python" -u -m scripts.driver.roads $(DRIVER_ARGS)
