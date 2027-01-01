PYTHON ?= python3.11
VENV ?= .venv-driver
DRIVER = PYTHONPATH=python:. "$(VENV)/bin/python" -u -m scripts.driver.run
DRIVER_ARGS ?=

.PHONY: help setup check demo evaluate smoke roads forecast compare probe results duel bench
help:
	@echo "make bench     Verify Dreamer Corsa Bench offline with Python alone"
	@echo "make setup     Install dependencies and verify the LC26 weights"
	@echo "make smoke     Drive for one simulated second without a window"
	@echo "make demo      Watch the driver in Chrome"
	@echo "make forecast  Compare Dreamer predictions with 32 game frames"
	@echo "make evaluate  Run a headless lap and save telemetry"
	@echo "make roads     Test road-edge guidance on North Loop"
	@echo "make compare   Drive with and without Dreamer's memory on RISE"
	@echo "make probe     Check the road camera on a black frame"
	@echo "make results   Show matched camera-fault results without the game"
	@echo "make duel      Drive the fallback and memory policies on the same schedule"
	@echo "make check     Check public records without installing the game"

setup:
	@$(PYTHON) scripts/driver/setup.py --venv "$(VENV)"
	@$(DRIVER) --prepare

bench:
	@$(PYTHON) -B -m bench --verify
	@$(PYTHON) -B -m unittest bench.test_bench bench.live.test_live

check: bench
	@$(PYTHON) -B evidence/policy13/verify.py
	@$(PYTHON) -B evidence/smooth11/check.py
	@$(PYTHON) -B evidence/line12/verify.py
	@$(PYTHON) scripts/limit/verify.py
	@$(PYTHON) scripts/transfer6/results.py
	@$(PYTHON) scripts/showcase/results.py
	@$(PYTHON) scripts/matrix8/results.py
	@$(PYTHON) scripts/matrix8/pace_results.py
	@$(PYTHON) scripts/forecast8/verify.py
	@$(PYTHON) scripts/driver/verify_speed.py
	@$(PYTHON) scripts/guidance8/verify.py
	@$(PYTHON) scripts/guidance8/verify.py --fast
	@$(PYTHON) -B scripts/action9/verify.py
	@$(PYTHON) -B scripts/memory9/verify.py
	@$(PYTHON) -B scripts/memory9/swap.py
	@$(PYTHON) -B scripts/closed9/probe.py --check
	@$(PYTHON) -B scripts/closed9/verify.py
	@$(PYTHON) -B scripts/robust10/check_replay.py
	@$(PYTHON) -B scripts/robust10/verify.py
	@$(PYTHON) -B -m scripts.robust10.events
	@$(PYTHON) -B -m scripts.robust10.film.check
	@$(PYTHON) -B -m unittest scripts.robust10.test_replay scripts.robust10.test_verify scripts.robust10.test_events scripts.robust10.test_demo
	@$(PYTHON) -B -m unittest scripts.action9.test_score scripts.memory9.test_swap scripts.closed9.test_verify

demo evaluate smoke forecast:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@$(DRIVER) $(if $(filter demo,$@),--show) $(DRIVER_ARGS) $(if $(filter smoke,$@),--steps 25) $(if $(filter forecast,$@),--steps 64 --forecast-start 0)

roads:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@PYTHONPATH=python:. "$(VENV)/bin/python" -u -m scripts.driver.roads $(DRIVER_ARGS)

compare:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@PYTHONPATH=python:. "$(VENV)/bin/python" -u -m scripts.closed9.compare $(DRIVER_ARGS)

probe:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@PYTHONPATH=python:. "$(VENV)/bin/python" -B -m scripts.closed9.probe

results:
	@$(PYTHON) -B scripts/robust10/demo.py $(DRIVER_ARGS)

duel:
	@test -x "$(VENV)/bin/python" || { echo "Run make setup first."; exit 1; }
	@PYTHONPATH=python:. "$(VENV)/bin/python" -B -u -m scripts.robust10.demo --live $(DRIVER_ARGS)
