# MineReconstruct Technical Feasibility Report

**Date:** 2026-12-06  
**Host Environment:** macOS arm64 (Apple Silicon), Python 3.12.13 (`uv 0.11.16`), Node.js v22/v25, OpenJDK 17.0.18, Google Chrome (headless via `playwright-core 1.50+`), Prime CLI `0.23.0` (`0.32.0` checked via `uvx`), `verifiers 0.5.0`.

> **Evidence Policy:** Every metric, pass/fail status, and bug reported below was empirically observed by executing reproducible scripts in `env/experiments/`. Unverified projections (such as Linux GPU/SwiftShader cluster throughput or RL training reward-hacking dynamics) are explicitly labeled as **Assumptions / Remaining Unknowns**.

---

## Executive Summary

All seven planned stack feasibility experiments, two Prime Intellect reference environment deep-dives (`primeintellect/runebench` and `divagr/factorio-play` + `factory-sim`), and two architectural comparison benchmarks were executed end-to-end.

**Headline findings:**

1. **Verifiers v1 (`verifiers 0.5.0`) works cleanly end-to-end**, including `vf-validate` (gold + noop, `valid_rate = 1.0`) and a live multi-turn tool-calling rollout (`vf-run` with `qwen/qwen3.6-35b-a3b-fast` via Prime Inference: 9 turns, 38 blocks placed, reward `0.900` in 27.7 s). Note that `prime env init` and `vf-init` no longer exist in `prime 0.23–0.32` / `verifiers 0.5.0`; v1 environments are standard Python packages exporting a `vf.Taskset` via `__all__` and launching MCP tool servers via `Toolset.run()`.
2. **A lightweight voxel-state simulator dominates a live Minecraft server on every RL-scaling metric** (reset: **0.0015 ms** vs 21.5 ms RCON / 5.26 s reboot; build throughput: **6.3M blocks/sec** vs 3,241 RCON / 85.8 chat / 3.7 `placeBlock`; 32 parallel worker processes: **756.7 MB total RSS** vs **1,446.5 MB for just 2 Minecraft servers**), while achieving **100% exact parity** on 3-room BFS navigability and exporting valid 398-byte Sponge `.schem` v2 files in **0.05 ms** that render identically in `schematic-renderer`.
3. **Prismarine Viewer (`1.33.0`) has severe visual/texture-mapping defects on Minecraft 1.20.4** (stone bricks render as yellow scaffolding, carpets and stairs disappear, lanterns render as magenta cubes, missing `canvas` runtime dependency). **Schematic Renderer (`1.6.1`)** produces crisp SSAO-shaded interior and cutaway renders in 150–670 ms/view with zero live Minecraft server—**but is licensed `AGPL-3.0-only`**, which creates a licensing constraint that must be resolved before production adoption.
4. **Sandboxed programmatic execution (`def build(world)` via AST-allowlisted Python + killable worker pool, modeled on `factory-sim`) reduces action tokens by ~45–50× vs atomic `place_block` and turns by 15–23× vs coarse `fill_region`**, while blocking 8/8 tested sandbox escapes and infinite loops.
5. **Multimodal LLM judging (`google/gemma-4-31b-it` on Prime Inference)** cleanly separated accurate vs minor-degraded vs severe-degraded reconstructions (**9.6** vs **6.0** vs **2.2** overall, 2.4–3.8 s and ~1,740 tokens per 4-image evaluation) using actual rendered perspectives against a cross-domain architectural reference image.

---

## 1. Summary of Experiments Executed

| # | Experiment | Directory | Status | Key Artifact(s) |
|---|---|---|---|---|
| 01 | Headless Minecraft 1.20.4 server, reset & parallel isolation | [`01_minecraft/`](01_minecraft/) | **Verified** | [`results.json`](01_minecraft/results.json), [`run_experiment.py`](01_minecraft/run_experiment.py) |
| 02 | Mineflayer 4.39.0 bot ops, inspection & 3-way bulk build | [`02_mineflayer/`](02_mineflayer/) | **Verified** | [`results.json`](02_mineflayer/results.json), [`run_experiment.mjs`](02_mineflayer/run_experiment.mjs) |
| 03 | Voyager repo audit & `node:vm` procedural sandbox | [`03_voyager/`](03_voyager/) | **Verified** | [`results.json`](03_voyager/results.json), [`procedural_sandbox.mjs`](03_voyager/procedural_sandbox.mjs) |
| 04 | Rendering: Prismarine Viewer vs Schematic Renderer | [`04_rendering/`](04_rendering/) | **Verified** | [`prismarine_results.json`](04_rendering/prismarine_results.json), [`schematic_results.json`](04_rendering/schematic_results.json), `renders/` (19 PNGs) |
| 05 | Navigability: Mineflayer Pathfinder + Voxel Graph BFS | [`05_navigability/`](05_navigability/) | **Verified** | [`results.json`](05_navigability/results.json), [`run_experiment.mjs`](05_navigability/run_experiment.mjs) |
| 06 | Multimodal LLM Judge (`google/gemma-4-31b-it`) | [`06_multimodal_judge/`](06_multimodal_judge/) | **Verified** | [`results.json`](06_multimodal_judge/results.json), [`reference_study_interior.png`](06_multimodal_judge/reference_study_interior.png) |
| 07 | Prime Intellect Verifiers v1 load, `vf-validate`, live `vf-run` | [`07_prime_intellect/`](07_prime_intellect/) | **Verified** | [`results.json`](07_prime_intellect/results.json), `rollout_out/latest/traces.jsonl` |
| 08 | Reference environments: `runebench` & `factorio-play` / `factory-sim` | [`08_reference_envs/`](08_reference_envs/) | **Verified** | Source code inspected directly (pulled via `prime env pull` & `git clone`) |
| 09 | Strategy comparison: Live MC vs Lightweight Voxel Simulator | [`09_strategy_comparison/`](09_strategy_comparison/) | **Verified** | [`results.json`](09_strategy_comparison/results.json), [`voxel_sim.py`](09_strategy_comparison/voxel_sim.py), `py_cutaway_*.png` |
| 10 | Interface comparison: Atomic vs Coarse vs Programmatic Sandbox | [`10_atomic_vs_programmatic/`](10_atomic_vs_programmatic/) | **Verified** | [`results.json`](10_atomic_vs_programmatic/results.json), [`run_experiment.py`](10_atomic_vs_programmatic/run_experiment.py) |

---

## 2. Stack Feasibility Findings (Experiments 1–7)

### 2.1 Minecraft Headless Server (`01_minecraft`)
- **Tested:** Vanilla Mojang Minecraft `1.20.4` (`server.jar`, 49.1 MB) on OpenJDK 17 (`-Xms512M -Xmx1G`, superflat, peaceful, offline-mode, RCON enabled, `view-distance=6`).
- **What worked:**
  - Cold boot + superflat world generation to RCON-ready: **4.32 s** (world disk size: **7.95 MB**, RSS: **897.5 MB**).
  - In-place episode reset via RCON `/fill` (3,072-block volume cleared + floor restored): **21.46 ms mean** (range 8.28–40.6 ms across 5 trials), verified via `/execute if block`.
  - Full snapshot-restore + warm reboot cycle: world copy **14.51 ms** + warm startup **4.22 s** + shutdown **1.03 s** = **5.26 s** total (RSS: **1,123.6 MB**).
  - Parallel isolation (2 simultaneous servers in isolated directories on distinct server/RCON ports): concurrent boot **8.17 s**, combined RSS **1,446.5 MB** (784.6 MB + 661.9 MB), cross-world state isolation verified (`gold_block` in Server A remained `air` in Server B).
- **Limitations / Quirks observed:**
  - PaperMC Fill API v2 (`api.papermc.io/v2`) is sunset; Vanilla 1.20.4 JAR from Mojang's `version_manifest_v2.json` works cleanly with zero plugin overhead.
  - Minecraft 1.20.4 superflat spawns players at `y = -60` (bedrock at `-64`), not `y = 4`.
  - Each JVM consumes ~660–1,120 MB RSS even for an empty superflat world—severely capping parallel rollouts per host/VM.

### 2.2 Mineflayer (`02_mineflayer`)
- **Tested:** `mineflayer@4.39.0` connecting to local Minecraft 1.20.4.
- **What worked:**
  - Spawn + initial chunk load: **915.2 ms**.
  - Movement: walking (`setControlState`, 2.51 blocks in 701 ms) and creative flight (`bot.creative.flyTo`, **268.6 ms**) both verified.
  - Single-block ops: `bot.placeBlock` (**54.2 ms**), creative `bot.dig` (**1.65 ms**), and `/setblock` with block states (`oak_stairs[facing=north,half=bottom]`, **25.48 ms**, all properties verified via `block.getProperties()`).
  - In-memory chunk inspection: full 16×12×16 (**3,072-cell**) volume scan via `bot.blockAt()` took **3.67 ms**; `bot.findBlocks` took **37.55 ms**.
- **What failed / Critical quirks discovered:**
  - **Offline-mode OP UUID trap:** Running RCON `op ReconstructBot` before join did not grant command privileges because Vanilla queried an online profile UUID; commands silently failed with `"Unknown or incomplete command"`. Pre-seeding `ops.json` with the MD5 v3 UUID of `"OfflinePlayer:<name>"` fixed this deterministically.
  - **Vanilla chat spam throttle:** Sending 14 `/fill`+`/setblock` commands via `bot.chat()` at 35 ms intervals caused the server to kick the bot (`disconnect.spam`). Pacing at 220 ms succeeded (**3,100.6 ms** for 266 blocks = **85.8 blocks/sec**).
  - **3-way bulk construction benchmark (same 266-block study room):**

| Method | Blocks | Duration | Throughput | Reliability / Notes |
|---|---:|---:|---:|---|
| `bot.placeBlock()` physics API | 15 | 4,026.9 ms | **3.7 blocks/s** | Reach-limited (4.5m), requires adjacent face & inventory slot; failed 5–7/15 when bot wasn't positioned close |
| `bot.chat("/fill ...")` paced (220 ms) | 266 | 3,100.6 ms | **85.8 blocks/s** | Requires offline `ops.json`; kicks bot at ≤35 ms pacing |
| **RCON batch `/fill` + `/setblock`** | 266 | **82.1 ms** | **3,240.7 blocks/s** | Zero spam throttle, synchronous confirmations, full block-state support (`lantern[hanging=true]` verified) |

### 2.3 Voyager (`03_voyager`)
- **Tested:** Cloned and audited `MineDojo/Voyager` (`env/mineflayer/index.js`, `package.json`, `env/bridge.py`, `control_primitives/*.js`, `agents/skill.py`) and built a sandboxed `node:vm` procedural execution prototype (`procedural_sandbox.mjs`).
- **Audit findings:**
  - **Do NOT reuse directly:** Pins 2023 dependencies (`mineflayer ^4.8.1`, `prismarine-block =1.16.3`, `minecraft-data ^3.31.0`, `prismarine-viewer ^1.24.0`, legacy LangChain v0 + ChromaDB). All 11 `control_primitives/` (`craftItem`, `mineBlock`, `killMob`, `smeltItem`, `useChest`, `exploreUntil`, survival `placeItem`) are survival-gameplay oriented (`placeItem` fails on floating blocks and places 1 block via pathfinding). `index.js` uses a single global `let bot = null` and runs raw `eval("(async () => {" + ...)` in host Node scope with zero CPU timeout or host isolation.
  - **Patterns worth adapting:** (1) Process-isolated localhost HTTP/RPC bridge between Python RL harness and worker; (2) line-mapped stack trace formatting (`handleError`) for agent self-correction; (3) code-as-action procedural composition—replaced by a proper sandbox (`node:vm` or AST-allowlisted Python + killable process pool).
  - **Sandbox prototype verified:** `node:vm` executed a 264-block `buildStudyRoom` procedural script in **1.48 ms**, aborted `while(true){}` in **101.4 ms**, blocked `process.exit(1)` in **0.46 ms** with line-1 trace, and blocked out-of-bounds `(99,5,99)` in **0.36 ms**.

### 2.4 Automated Multi-View Rendering (`04_rendering`)
- **Tested:** Rendered the exact same 8×6×8 furnished study interior (oak floor, stone brick walls, spruce ceiling, glass window, 5×3 bookshelves, red carpet, oak/spruce stair desk & chair, crafting table, hanging lantern, doorway) across 5–6 perspectives with both **Prismarine Viewer `1.33.0`** and **Schematic Renderer `1.6.1`** using headless Chrome (`playwright-core`, ANGLE SwiftShader WebGL).

| Criterion | Prismarine Viewer (`1.33.0`) | Schematic Renderer (`1.6.1`, Schem-at) |
|---|---|---|
| **License** | **MIT** | **`AGPL-3.0-only`** (significant licensing risk for hosted/SaaS or closed forks) |
| **Live MC server required?** | Yes (Mineflayer + socket.io) | **No** (loads `.schem` / `.litematic` / `.nbt` directly via Rust/WASM `nucleation`) |
| **Native Node headless mode** | Broken out of box (`node-canvas-webgl` not installed; requires native C++/GL/Cairo compile) | Browser WebGL via Playwright headless Chrome works cleanly |
| **Packaging quirk found** | `viewer/lib/entities.js` unconditionally `require('canvas')` even in web mode, despite `canvas` only being in `devDependencies` | Requires `BlockEntities` & `Entities` empty NBT lists in Sponge `.schem` v2; ES module needs importmap for `three` + `nucleation` |
| **Visual fidelity (MC 1.20.4)** | **DEGRADED / BROKEN:** `stone_bricks` rendered as yellow scaffolding, `red_carpet` & `*_stairs` invisible/dropped, `lantern` rendered as magenta missing-texture box, flat lighting | **EXCELLENT:** Accurate vanilla textures (bundled `pack.zip`), oriented stairs, hanging lantern geometry, red carpet, transparent glass, SSAO + SMAA + gamma |
| **Camera control** | Coupled to bot entity `/tp` + yaw/pitch (1.62m eye offset); top-down cutaway requires mutating live MC world (`/fill ... air`) | Free 6-DoF `activeCamera.setPositionLookAt(pos, target)` + FOV + `isometric` preset + `snapToDirection`; schematic centered at origin (offset via `Box3`) |
| **Ceiling cutaway slicing** | Requires destructive world `/fill` + restore (~809 ms) | `setRenderingBounds` did **not** clip ceiling in `batched` mesh mode; exporting a `max_y_clip` `.schem` (0.14 ms) produced flawless top-down & isometric cutaways |
| **Init latency** | 4.70 s MC boot + 0.10 s viewer + 0.64 s browser + 3.35 s first frame = **~8.8 s** | 0.66 s browser + 0.80–1.04 s WASM/pack/mesh = **~1.5–1.7 s** (reusable browser: **0.8 s/scene**) |
| **Per-view capture latency** | **497–508 ms** (809 ms cutaway) | **133–389 ms** perspective; **613–674 ms** isometric |

*Generated artifacts verified by visual inspection:*
- Prismarine Viewer: [`prismarine_01_reference_interior.png`](04_rendering/renders/prismarine/prismarine_01_reference_interior.png), [`prismarine_04_top_down_cutaway.png`](04_rendering/renders/prismarine/prismarine_04_top_down_cutaway.png) (confirming texture/missing-block defects).
- Schematic Renderer: [`schem_accurate_01_reference_interior.png`](04_rendering/renders/schematic/schem_accurate_01_reference_interior.png), [`schem_accurate_03_diagonal_interior.png`](04_rendering/renders/schematic/schem_accurate_03_diagonal_interior.png), [`schem_degraded_minor_01_reference_interior.png`](04_rendering/renders/schematic/schem_degraded_minor_01_reference_interior.png), [`schem_degraded_severe_01_reference_interior.png`](04_rendering/renders/schematic/schem_degraded_severe_01_reference_interior.png), plus cutaway renders [`py_cutaway_top_down.png`](09_strategy_comparison/py_cutaway_top_down.png) and [`py_cutaway_isometric.png`](09_strategy_comparison/py_cutaway_isometric.png).

### 2.5 Navigability Verification (`05_navigability`)
- **Tested:** 3-room 16×6×9 interior containing Room A (entry, `y=5`), Room B (accessible via 1-wide doorway + 1-block vertical step-up to `y=6`, with bookshelf obstacles), and Room C (inaccessible vault separated by a wall with only a 1-block-tall slit—too short for Minecraft's 1.8m player height).
- **What worked:**
  - **Mineflayer Pathfinder** (`canDig=false, allow1by1towers=false, scafoldingBlocks=[], allowParkour=false`):
    - Room A → Room B: `plan_status="success"` in **2.03 ms** (5 nodes); bot physically walked & climbed into Room B (`8.32, 6.0, 4.5`) in **1,138.2 ms**.
    - Room A → Room C: `plan_status="noPath"` in **4.66 ms** (correctly rejected 1-block crawl slit).
  - **Deterministic Voxel Movement Graph + BFS** (from Mineflayer chunks):
    - Computed full 3D reachability + connected components in **1.49 ms**.
    - Found **81** total standable interior cells, **60** reachable (`coverage = 74.07%`), **21** unreachable, and pinpointed Room C's exact bounding box `[12, 5, 1]..[14, 5, 7]`.
- **Key insight:** Pathfinder only answers point-to-point queries and requires a live bot/server; deterministic voxel-graph BFS computes *global* interior coverage, detects *all* disconnected rooms, runs in **0.43–1.49 ms**, and works identically with zero live Minecraft server.

### 2.6 Multimodal LLM Judge (`06_multimodal_judge`)
- **Tested:** `google/gemma-4-31b-it` via Prime Inference (`https://api.pinference.ai/api/v1`, `response_format={"type": "json_object"}`, `temperature=0.0`, Pydantic validation) scoring 3 Schematic Renderer perspectives + 1 cross-domain architectural reference illustration ([`reference_study_interior.png`](06_multimodal_judge/reference_study_interior.png)) across accurate, minor-degraded, and severe-degraded reconstructions.

| Candidate Variant | Compositional | Spatial | Visual Sim. | Multi-View | **Overall** | Latency | Tokens (In / Out) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`accurate`** | **9.0** | **10.0** | **9.5** | **10.0** | **9.6** | 3.84 s | 1,549 / 195 |
| **`degraded_minor`** | 3.0 | 7.0 | 4.0 | 10.0 | **6.0** | 3.12 s | 1,549 / 216 |
| **`degraded_severe`** | 1.0 | 2.0 | 1.0 | 5.0 | **2.2** | 2.40 s | 1,549 / 166 |

- **What worked:** 100% JSON schema compliance, large clean score separation (`+3.6` accurate→minor, `+3.8` minor→severe), and accurate qualitative defect localization (e.g., caught undersized bookshelf, blue vs red rug, missing lantern/desk on `degraded_minor`, and dirt/cobblestone/missing ceiling on `degraded_severe`).
- **Subtle finding:** `multi_view_coherence` tied at `10.0` for `accurate` and `degraded_minor` because `degraded_minor` *is* a self-consistent 3D room across views (only its contents disagree with the reference). In the final rubric, `multi_view_coherence` should be weighted as a structural consistency check (or gated by compositional fidelity) so a self-consistent empty box cannot harvest free score.

### 2.7 Prime Intellect Verifiers v1 (`07_prime_intellect`)
- **Tested:** `mine-reconstruct` package (`verifiers 0.5.0`) programmatic loading, `vf-validate`, unit reward checks, and live `vf-run` rollout.
- **What worked:**
  - Programmatic load (`vf.import_taskset` + `vf.resolve_env_config` + `vf.load_environment`): **512.3 ms**; resolved to `SingleAgentEnv` + `MineReconstructTaskset`.
  - `vf-validate mine-reconstruct --runtime.type subprocess`: **1.72 s**, `gold: 1/1 valid`, `noop: 1/1 valid`, `valid_rate = 1.0`.
  - Live `vf-run` rollout (`qwen/qwen3.6-35b-a3b-fast`, `--env.agent.harness.id null`, `-n 1 -r 1`): **27.74 s**, `ok=True`, **9 turns / 9 tool calls**, **38 blocks** placed, `submitted=1.0`, **2,239 total tokens**, computed reward **`0.900`** (reflecting 1 constraint violation penalty of `-0.1`).
- **Critical `verifiers 0.5.0` API findings caught empirically:**
  1. `Task` takes **3 generic parameters**: `vf.Task[DataT, StateT, ConfigT]`. Omitting `StateT` broke `vf-validate` noop scoring with `AttributeError: 'State' object has no attribute 'blocks'`.
  2. `Task.toolsets(cls, config)` **must be a `@classmethod`** in `verifiers 0.5.0` (`env.py:466` calls `task_cls.toolsets(...)`).
  3. Every `Toolset` module **must expose** `if __name__ == "__main__": MyToolset.run()` because Verifiers spawns each toolset as a separate MCP HTTP server subprocess via `python -m <module>`. Without it, `env.serving()` hangs waiting on `MCP_PORT_FILE`.

---

## 3. Reference Environment Analysis (`08_reference_envs`)

Pulled and inspected `primeintellect/runebench@0.1.4` (+ `MaxBittker/runebench`) and `divagr/factorio-play@0.3.0` (+ `divagr18/factory-sim`). They represent the two architectural poles of game/simulation RL environments on Prime Intellect Verifiers v1:

| Dimension | `primeintellect/runebench` (`MaxBittker/runebench`) | `divagr/factorio-play` (`divagr18/factory-sim`) | Implications for MineReconstruct |
|---|---|---|---|
| **Verifiers env & task definitions** | `RuneBenchTaskset` (40 tasks: 32 skill-XP + 8 gold), single declared `RuneBenchTask` class (notes `EnvServer._build_task` only runs `@reward` on the declared class, not subclasses!). Custom `RuneBenchEnv` using `prime-agent` (`autonomous: True`) ACP harness. `pyproject.toml` leaves `dependencies = []` (hosted runner supplies `verifiers`). | `FactorioPlayTaskset` (`construct_smelting_line`, `belt_smelting`, `train`/`val`/`holdout` splits), `FactorioPlayTask(vf.Task[Data, WorldState, Config])`, custom `FactorioPlayHarness(NullHarness)` driving OpenAI `/responses` API directly with MCP URLs. Depends on `verifiers>=0.3.1` + `factory-sim>=0.3.0` wheels. | Keep a **single declared `Task` class** with `[DataT, StateT, ConfigT]` and explicit `train`/`val`/`holdout` splits. Prefer `NullHarness`/Responses-compatible loop for pure tool/program RL; reserve `prime-agent` only if full shell/file editing inside a sandbox is required. |
| **Sandbox provisioning, isolation, init & cleanup** | Heavy per-rollout microVM (`2 vCPU, 8 GB RAM, 10 GB disk`, pre-built Docker images `ghcr.io/maxbittker/rs-agent-benchmark:v71` + 5 thin layers). **Key platform finding:** Prime VMs boot under `/sbin/init` and **do NOT execute Docker `ENTRYPOINT`**. `Task.setup()` manually probes with bracketed `pgrep` (`entrypoin[t].sh`), launches `/entrypoint.sh` (~90 s engine boot on 2 vCPU, 600 s setup timeout), and writes a base64 quote-free cleanup script run by `Task.finalize()` to kill orphan `bun`/`ffmpeg` processes. | **Zero game container needed.** Each rollout spawns a lightweight Python MCP subprocess (`WorldToolset.run()`) hosting a `WorldSession` background thread running C-backed `fsim` (`RlEnv`). For program synthesis (`factory-sim/evolve/pool.py`), `EvalPool` uses `multiprocessing.get_context("spawn")` with private per-worker pipes, `PYTHONHASHSEED=0`, hard timeout kills, and automatic worker respawn. | If using a live MC container on Prime VMs, we would inherit `runebench`'s ~8 GB RAM/rollout, microVM boot-hook complexity, and slow startup. A lightweight in-process/subprocess voxel simulator + dedicated rendering service matches `factorio-play`'s fast, clean lifecycle. |
| **MCP integration & programmatic execution** | `RsAgentMCPToolset(Toolset)` (colocated inside VM) spawns upstream stdio MCP (`bun run /app/mcp/server.ts`) and proxies `list_tools`, `call_tool`, `list_resources`, `read_resource` 1:1 over HTTP MCP, stripping `VF_*` wrapper env vars. Agent calls `execute_code` running TypeScript against `bot` (`BotActions`) and `sdk` (`BotSDK`) globals, or spawns background `bun /tmp/script.ts` scripts. | Two companion modes over the **same** simulator API: (1) `factorio-play` exposes atomic/folded `@vf.tool` MCP calls (`WorldToolset` / `BeltWorldToolset` with `move(dir, stride, count)` folding multi-step runs); (2) `factorio-build` / `evolve/sandbox.py` runs LLM-written `def build(world)` Python programs gated by a strict **AST node/attribute/builtin allowlist** (`SAFE_BUILTINS`, `SAFE_ATTRS`, no `_` names, no `format`/`import`/`open`), executed inside `EvalPool` workers. | Adopt `factory-sim`'s **dual-surface design over one shared world API**: support coarse/folded MCP tools AND an AST-allowlisted programmatic `build(world)` tool backed by the exact same bounds/budget engine, so tool-use and program-synthesis experiments share identical scoring. |
| **Game state representation & persistence** | Full LostCity RS server + binary player save files (`/app/server/engine/data/players/main/agent.sav`) + JSON telemetry file (`/logs/tracking/skill_tracking.json`) polled every 5–15 s by a root-owned tracker daemon. | Compact C struct state (`fsim`) initialized deterministically from `(scene_family, seed)`. Episode state counters (`decisions`, `refusals`, `finished`, `verified_output`) are published after every tool call into `vf.State` (`WorldState`) via `_publish()`. | Publishing deterministic build state (voxel map / `.schem` artifact / violation counters) into `vf.State` (or verifier-only artifacts) keeps rollouts stateless on disk, reproducible by seed, and replayable offline. |
| **Reward computation & anti-reward-hacking** | **OS-level privilege separation:** Harness runs as unprivileged `agent` (uid 1000); engine, saves (`chmod 700`), SDK, MCP server, and tracker output (`/logs/tracking`) stay `root`-owned read-only. `setup()` deletes `save-generator.ts` (agents historically forged saves and edited `skill_tracking.json`!). Scoring runs in trusted Python outside agent reach, enforces `MIN_PEAK_WINDOW_MS=12000` (anti-tracker-restart spike), and takes peak gold across tracker + final save. | Simulator runs inside the trusted MCP server / `EvalPool` worker; agent only interacts via narrow RPC or AST-checked facade. Refused actions still record diagnostics and cannot bypass decision budgets; `finish()` triggers a fixed post-build verification window (1–10 min simulated) where the agent cannot act; hand-mined ore doesn't count. `evolve/sandbox.py` blocks CPython attribute/format-string escapes; `EvalPool` kills OOM/infinite loops. | **Critical MineReconstruct lesson:** Never give the agent write access to reference images, verifier scripts, renderer code, or judge prompts. If using programmatic construction, enforce AST allowlist + narrow facade + hard process timeout. Against multimodal judge hacking (e.g., building a 2D billboard facing only the reference camera), combine **multi-view rendering (interior + diagonal + top-down cutaway + random corners)** with **deterministic BFS navigability + structural constraints**. |
| **Parallel rollout support & overhead** | Heavy: 2 vCPU + 8 GB RAM + ~90 s setup per rollout; feasible on Prime hosted VM pools for 15–30 min eval benchmarks, expensive for high-throughput RL post-training. | Ultra-lightweight: C simulator runs **173k decisions/s** (1 thread) / **947k decisions/s** (16 threads) vs 76 decisions/s on real Factorio (~2,280× faster). Each `factorio-play` rollout is one lightweight Python MCP process; scales cleanly to hundreds of concurrent rollouts. | Matches our Experiment 9 findings almost identically: decoupling simulation from the heavy game server unlocks orders-of-magnitude higher parallel RL throughput. |

---

## 4. Execution Strategy Comparison (`09_strategy_comparison`)

Head-to-head empirical benchmark of **Strategy 1 (Live Minecraft 1.20.4 + Mineflayer)** vs **Strategy 2 (Lightweight Voxel-State Simulator + Pure-Python `.schem` v2 Export + `schematic-renderer`)** on the identical 267-block study room and 3-room navigability scene:

| Metric | Strategy 1: Live Minecraft 1.20.4 + Mineflayer | Strategy 2: Voxel-State Simulator + `.schem` + Renderer | Speedup / Delta (S2 vs S1) |
|---|---|---|---|
| **Cold startup** | 4,320 ms (server) + 915 ms (Mineflayer) = **5,235 ms** | **< 1 ms** (Python object init) | **> 5,000× faster** |
| **Episode reset latency** | **21.46 ms** (RCON `/fill`) / **5,263 ms** (snapshot reboot) | **0.00154 ms** (in-memory dict clear) | **13,900×** (vs RCON) / **3.4M×** (vs reboot) |
| **Construction throughput (267 blocks)** | **3.7 blk/s** (`placeBlock`) · **85.8 blk/s** (`chat`) · **3,241 blk/s** (RCON, 82.1 ms) | **6,310,255 blk/s** (0.042 ms) | **1,947×** (vs RCON) · **73,500×** (vs chat) |
| **Sponge `.schem` v2 export** | Requires reading chunks + serializing NBT | **0.049 ms** (398 B full) · **0.140 ms** (386 B ceiling cutaway) | Native, zero-copy |
| **Navigability BFS (3-room scene)** | **1.49 ms** (Mineflayer chunks; +1,138 ms physical Pathfinder walk) | **0.427 ms** (**100% exact parity**: 81 total, 60 reachable, 21 unreachable, 74.07% cov., exact Room C bbox) | **3.5× faster**, exact parity |
| **Multi-view rendering (5–6 views)** | Prismarine Viewer: **~8.8 s** cold + **~500 ms/view** (**broken textures on 1.20.4**) | Schematic Renderer: **~1.5 s** cold (0.8 s warm browser) + **133–389 ms/view** (crisp SSAO + cutaways) | **~2–5× faster** + vastly higher visual fidelity |
| **Memory per rollout (RSS)** | **662–1,124 MB / server** (1,446.5 MB for 2 servers) | **20.1–23.9 MB / spawned Python worker** (18.3 MB single proc) | **~30–40× lower RAM** |
| **Parallel scalability (verified)** | 2 servers = 1,446.5 MB RSS, 8.17 s boot (16 servers ≈ ~12 GB RAM just idle) | **32 concurrent spawned workers** = **756.7 MB total RSS**, **4,386.5 full build+BFS+export episodes/sec** | **32 workers use half the RAM of 2 MC servers** |
| **Simulation fidelity** | **Ground-truth Minecraft engine**: true collision boxes, block-state auto-connections (fences/stairs/doors), gravity (sand/gravel), fluid flow, block lighting, real Pathfinder physics | **Exact voxel + block-state storage**, exact BFS parity for static architectural blocks; **lacks** automatic neighbor state updates (e.g., auto-curving stairs/fences), gravity/fluid physics, and dynamic light-level propagation unless explicitly modeled | S1 wins on dynamic physics; S2 suffices for static architectural interiors with explicit block-state validation |

**Key takeaway:** For architectural interior reconstruction (where scenes are static builds evaluated on structure, navigability, and multi-view visual fidelity rather than survival physics, mobs, or redstone ticks), **Strategy 2 provides 30–40× lower memory, 1,900–13,900× faster build/reset, and superior rendering fidelity**. A live Minecraft server remains valuable as an **optional offline validation/export target** (loading exported `.schem` files into real Minecraft for human walkthroughs, ground-truth physics parity checks, or shader screenshots in `bench/`).

---

## 5. Atomic Tool Calls vs Sandboxed Programmatic Execution (`10_atomic_vs_programmatic`)

Benchmarked three action interfaces producing **bit-identical** voxel worlds on two scenes (single 8×6×8 study room = 267 blocks; 3-room 16×6×12 suite = 718 blocks):

| Scene | Interface Mode | Tool Calls | Approx. Action Tokens | Sim / Sandbox Exec Latency | Notes |
|---|---|---:|---:|---:|---|
| **Study Room (267 blocks)** | Mode A: Atomic `place_block` | 267 | ~6,981 | 0.194 ms | Impractical for multi-turn RL (267 round-trips or massive parallel tool bursts) |
| | Mode B: Coarse `fill_region` + `place_block` | 15 | ~445 | 0.126 ms | Good for iterative edits & small fixes; ~15× fewer calls than atomic |
| | **Mode C: Sandboxed `def build(world)` (AST Python)** | **1** | **~157** | **0.153 ms** AST check + **0.177 ms** exec (**63.1 ms** isolated spawn) | **44.5× fewer tokens** than atomic, **2.8× fewer** than coarse; loops/helpers |
| **3-Room Suite (718 blocks)** | Mode A: Atomic `place_block` | 718 | ~18,865 | 0.438 ms | Context blow-up (>18k tokens just for action JSON, excluding tool replies) |
| | Mode B: Coarse `fill_region` + `place_block` | 23 | ~690 | 0.123 ms | Linear growth with room/furniture count; tedious repetitive geometry |
| | **Mode C: Sandboxed `def build(world)` (AST Python)** | **1** | **~372** | **0.510 ms** AST check + **0.124 ms** exec (**35.8 ms** isolated spawn) | **50.7× fewer tokens** than atomic; supports parametric symmetry & reusable helpers |

**Adversarial security suite (8/8 blocked = 100% verified):**
- Blocked statically at AST check (<0.5 ms, line-numbered feedback): `import os`, `().__class__.__bases__`, `"{0.__class__}".format(world)`, `open("/etc/passwd")`, `world._sim.blocks.clear()`.
- Blocked at runtime by world facade: out-of-bounds `(99, 2, 99)`, block-budget overflow (`384 > 50`).
- Blocked by isolated worker kill: `while True: pass` terminated cleanly in **252.5 ms** (250 ms timeout) without hanging the parent rollout process.

**Architectural synthesis:** Neither pure atomic tools nor pure one-shot code is strictly optimal alone—a **hybrid iterative programmatic toolset** combines the strengths of both:
- `run_builder(code)` (AST-sandboxed Python against `world.set_block`, `world.fill`, `world.hollow_box`, `world.get_block`, plus optional helper macros) for rapid bulk/procedural construction in 1–3 calls.
- `place_block` / `fill_region` for quick surgical edits after inspecting rendered previews.
- `render_views(cameras)` + `inspect_state()` so the agent can visually verify its own build in a closed loop before calling `submit_reconstruction()`.

---

## 6. Technical Limitations Identified

1. **Schematic Renderer `AGPL-3.0-only` license:** `schematic-renderer@1.6.1` (and its bundled `pack.zip`) is AGPL-3.0-only. Using it as a network-accessible rendering service or bundling it in a non-AGPL repository creates copyleft obligations.
2. **Prismarine Viewer 1.20.4 rendering bugs:** `prismarine-viewer@1.33.0` is MIT-licensed but currently mis-renders core architectural blocks (`stone_bricks`, `red_carpet`, `*_stairs`, `lantern`) on Minecraft 1.20.4 and has broken default packaging (`canvas` missing from `dependencies`, `node-canvas-webgl` requiring native builds).
3. **Browser WebGL scaling for RL rendering:** Even with a lightweight voxel simulator (~24 MB/worker), headless Chrome + SwiftShader WebGL rendering takes ~150–400 ms/view and consumes ~150–300 MB per browser instance. In parallel RL (e.g., 64–256 rollouts), rendering must be pooled/batched via a shared headless browser/GPU worker service rather than spawning Chrome inside every rollout.
4. **Voxel simulator physics/block-state gap:** Our prototype `VoxelSimulator` validates block names and stores explicit block-state strings, but does not yet enforce Minecraft's full block-state schema (valid property values per block ID from `minecraft-data`), auto-connect double blocks (`oak_door[half=lower/upper]`, `bed`), or check gravity-affected/floating attachments (e.g., floating carpets or unattached lanterns).
5. **Multimodal judge cost, variance & reward hacking:** Evaluating 4 images at 800×600 cost ~1,740 tokens and 2.4–3.8 s on `gemma-4-31b-it`. While accurate vs degraded separation was strong (+3.6 / +3.8), single-scene testing does not yet prove robustness against RL policy exploitation (e.g., high-contrast visual artifacts, camera-aligned facades, or judge drift across diverse interiors).
6. **Prime CLI / Verifiers version drift:** Legacy `prime env init` and `vf-init` commands referenced in older docs are removed in `prime 0.23–0.32` and `verifiers 0.5.0`; v1 environments require `Task[Data, State, Config]`, `@classmethod toolsets`, and `Toolset.run()`.

---

## 7. Provisional Architectural Recommendations (Pending Validation)

Based strictly on verified data above, we recommend the following **provisional architecture**—while explicitly keeping two key decisions open until the remaining unknowns in Section 8 are validated:

1. **Primary Episode Backend → Lightweight Voxel-State Simulator (Strategy 2), with Live Minecraft Parity Suite:**
   - Use an in-memory bounded `VoxelSimulator` backed by `minecraft-data` 1.20.4 block/state registries for all rollout construction, deterministic constraint checks, and BFS navigability verification.
   - Maintain a lightweight Sponge `.schem` v2 exporter and an automated **offline parity test suite** (analogous to `factory-sim`'s FactorioGym parity checks) that loads exported `.schem` builds into a live Minecraft 1.20.4 server to verify block validity, rendering fidelity, and Pathfinder vs BFS agreement.
2. **Agent Action Interface → Hybrid Programmatic + Surgical Toolset over Verifiers v1 MCP:**
   - Expose `run_builder(code)` (AST-allowlisted Python inside a persistent killable `spawn` `EvalPool`, modeled on `factory-sim`) alongside `fill_region`, `place_block`, `inspect_state`, `render_views`, and `submit_reconstruction`.
   - Enforce all XYZ bounds, block budgets, and material/block-state schemas inside the trusted `VoxelSimulator` facade (never trusting agent-side checks).
3. **Navigability Verifier → Deterministic 3D Voxel Movement Graph + BFS:**
   - Run full-volume BFS from spawn (~0.4 ms) to compute `reachable_coverage_ratio` and detect disconnected interior components, extending the passability/support table directly from `minecraft-data` collision shapes (doors, slabs, stairs, carpets, trapdoors).
4. **Rendering Pipeline → Decoupled Pooled Renderer (License Decision Required Before Commitment):**
   - Decouple rendering from simulation via `.schem` / JSON voxel payloads sent to a pooled headless rendering worker (eliminating per-rollout browser/JVM overhead).
   - **Do NOT commit to `schematic-renderer` until licensing is resolved:** evaluate (a) whether AGPL-3.0 is acceptable for the research release, (b) building a thin MIT/Apache Three.js + official vanilla resource-pack voxel mesher (or fixing `prismarine-viewer`'s 1.20.4 blockstate atlas), or (c) headless Blender/Chunky offline rendering for `bench/` vs fast WebGL for `rl/`.
5. **Multimodal Judge & Verifiers v1 Integration:**
   - Keep reward computation strictly server-side/trusted (following `runebench`'s anti-tamper separation), combining deterministic constraints + navigability coverage + multi-view multimodal judge (`verifiers.v1` native `Judges` / async scoring hook) across reference-aligned, cardinal, diagonal, random interior, and ceiling-cutaway views.

---

## 8. Remaining Unknowns to Validate Before Production Commitment

1. **Rendering license & Linux headless GPU/SwiftShader scaling:** Benchmark pooled headless rendering throughput (renders/sec and RAM/VRAM) on Linux containers (CPU SwiftShader vs GPU EGL) at 32–128 concurrent rollouts, and resolve `schematic-renderer` AGPL-3.0 vs a permissive MIT/Apache Three.js renderer.
2. **Block-state & structural validity parity:** Validate a `minecraft-data`-backed block-state validator (valid properties, multi-block doors/beds, support rules for carpets/lanterns/torches) against a live Minecraft 1.20.4 server to ensure 0% invalid `.schem` exports.
3. **Reference-aligned camera alignment for real photographs:** Our Experiment 6 used a known synthetic camera pose; real architectural photographs have unknown FOV, camera intrinsics, and room scale. Need to design and test canonical camera placement heuristics (e.g., spawn-aligned eye-level + multi-corner + cutaway sweeps) on real interior datasets (Roadmap Step 4).
4. **Multimodal judge reliability & RL reward-hacking resistance:** Test inter-run variance, cross-model agreement (e.g., `gemma-4-31b-it` vs frontier VLMs), and adversarial builds (e.g., flat painted facade facing camera #1, hollow walls, floating furniture) across ≥10 diverse reference interiors before using the judge as an RL training reward.
5. **Iterative visual self-feedback value:** Measure whether letting the agent invoke `render_views` mid-episode improves reconstruction scores enough to justify the extra rendering latency and vision-token cost during RL post-training.
