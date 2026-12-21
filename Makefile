.PHONY: start-mc-server start_mc_server test validate viewer showcase-runs

MC_RUN ?= mid_century_easy_living_room
MC_SERVER_PORT ?= 25565
MC_RCON_PORT ?= 25575
MC_RCON_PASSWORD ?= minereconstruct
MC_OPEN_CLIENT ?= 1
MC_SHADERS ?= 1
MC_WIDTH ?= 1280
MC_HEIGHT ?= 720

start-mc-server:
	MC_RUN=$(MC_RUN) \
	MC_SERVER_PORT=$(MC_SERVER_PORT) \
	MC_RCON_PORT=$(MC_RCON_PORT) \
	MC_RCON_PASSWORD=$(MC_RCON_PASSWORD) \
	MC_OPEN_CLIENT=$(MC_OPEN_CLIENT) \
	MC_SHADERS=$(MC_SHADERS) \
	MC_WIDTH=$(MC_WIDTH) \
	MC_HEIGHT=$(MC_HEIGHT) \
	python3 bench/scripts/start_mc_server.py

start_mc_server: start-mc-server

test:
	env/.venv/bin/python -c "import sys; sys.path.insert(0, 'env/tests'); import test_dataset_and_rendering as t1, test_principles as t2; [getattr(m, k)() for m in (t1, t2) for k in dir(m) if k.startswith('test_')]; print('All tests passed')"

validate:
	cd env && .venv/bin/vf-validate mine-reconstruct --only-gold --runtime.type subprocess

viewer:
	python3 bench/viewer/serve.py --open

showcase-runs:
	env/.venv/bin/python bench/scripts/render_showcase_runs.py
