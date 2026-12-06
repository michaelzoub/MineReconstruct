# MineReconstruct

**MineReconstruct** is a research project for evaluating and training agents to reconstruct explorable 3D architectural interiors from visual references in Minecraft.

MineReconstruct focuses on **spatial reconstruction capabilities** rather than proficiency with Minecraft-specific tooling. Given visual reference images of an architectural interior, an agent interacts with a bounded Minecraft environment through a minimal interface of fundamental voxel primitives and sandboxed programmatic execution. Upon submission, the trusted environment freezes the world state, renders reference-aligned and coverage-driven interior perspectives, verifies deterministic structural constraints and Minecraft-accurate BFS navigability, and evaluates all viewpoints holistically with a multimodal judge.

See **[`DESIGN.md`](DESIGN.md)** for the architecture specification, design principles, and validation-gated implementation plan.

## Project Structure

Organized cleanly following Prime Intellect Verifiers v1 environment conventions (keeping the publishable `env/` package self-contained and separating benchmarking runs, pre-production experiments, and RL post-training):

```text
MineReconstruct/
├── README.md          # Project overview & root commands
├── DESIGN.md          # Architecture specification, design principles & validation plan
├── Makefile           # Convenience commands (start-mc-server, test, validate)
├── env/               # Standalone Prime Intellect Verifiers v1 environment (`mine-reconstruct`)
│   ├── mine_reconstruct/  # Core package: world, sandbox, verifier, camera planner, renderer, judge, taskset
│   ├── data/eval/         # 33 curated held-out architectural evaluation tasks (bundled with env)
│   ├── rendering/         # Dual-mode rendering stack (Evaluation headless + Showcase Fabric 1.20.4)
│   └── tests/             # Principle, dataset & rendering test suites
├── bench/             # Benchmarking harnesses, scripts & recorded evaluation runs
│   ├── scripts/           # Reusable runners & Minecraft server/client utilities
│   └── runs/              # Per-scene evaluation runs & visual comparison sheets
├── experiments/       # Pre-production feasibility PoCs (01–10), Validation Gates (1–4) & REPORT.md
└── rl/                # Post-training configurations, reward-aggregation ablations & checkpoints (planned)
```

### Components

- **[`env/`](env/README.md)** — Standalone Prime Intellect Verifiers v1 environment package (`mine-reconstruct`), bundled held-out eval dataset (`env/data/eval/`), dual-mode rendering stack (`env/rendering/`), and test suite (`env/tests/`). Compatible with `vf-validate`, `vf-run`, and `prime env push`.
- **[`bench/`](bench/README.md)** — Reusable benchmark/rollout scripts (`bench/scripts/`) and per-scene recorded runs (`bench/runs/`), each producing deterministic metrics, multi-view renders, judge reports, and `comparison_eval_vs_showcase.png`.
- **[`experiments/`](experiments/REPORT.md)** — Technical feasibility benchmarks (`01_minecraft`–`10_atomic_vs_programmatic`), reference environment analyses (`08_reference_envs`), and Validation Gates 1–4 (`gate1_*`–`gate4_*`).
- **[`rl/`](rl/README.md)** — Planned post-training experiment configurations, reward-aggregation ablations, and checkpoints aligned with the evaluation pipeline.
- **[`DESIGN.md`](DESIGN.md)** — Core design principles, trust boundaries, minimal MCP interface, and roadmap.

## Commands

### Start Local Minecraft Server & Open Minecraft

Launch a local **Minecraft 1.20.4** Creative server with a reconstructed scene loaded on `localhost:25565`, and automatically open the local Minecraft 1.20.4 Fabric Showcase client (`ModernArch 128×` + `Rethinking Voxels`) directly inside the room:

```bash
make start-mc-server
```

*(Alias: `make start_mc_server` — defaults to `MC_RUN=mid_century_easy_living_room`)*

- **Inspect another run under `bench/runs/`:**
  ```bash
  make start-mc-server MC_RUN=hard_open_plan_interior
  ```
- **Stop:** Close the Minecraft window (or press `Ctrl+C`) — the local server stops cleanly via RCON.
- **Server only (don't open Minecraft):**
  ```bash
  make start-mc-server MC_OPEN_CLIENT=0
  ```
- **Disable shaders or customize window / ports:**
  ```bash
  make start-mc-server MC_SHADERS=0 MC_WIDTH=1920 MC_HEIGHT=1080 MC_SERVER_PORT=25566
  ```
- **First-time client setup** *(if `env/rendering/runtime/` is not installed yet)*:
  ```bash
  python3 env/rendering/install_showcase.py
  ```

### Run Environment Tests & Verifiers Validation

```bash
make test      # Runs dataset, rendering, and 6-principle test suites
make validate  # Runs `vf-validate mine-reconstruct --only-gold` across all 33 eval tasks
```
