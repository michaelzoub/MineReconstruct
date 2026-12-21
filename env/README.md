# mine-reconstruct

MineReconstruct on the Prime Environments Hub (verifiers v1): 33 held-out 3D architectural interior reconstruction tasks in Minecraft from visual references. Inside each isolated episode, the agent receives a single primary photograph of an architectural interior alongside a consistent task prompt and builds inside a bounded Minecraft 1.20.4 voxel volume through a minimal MCP toolset (`mc_run_program`, `mc_set_block`, `mc_fill`, `mc_search_materials`, `mc_inspect_world`, `mc_render_checkpoint`, optional bounded `mc_render_preview`, and `mc_submit`).

- **27 architectural movement tasks** — 9 styles (Mid-century modern, Brutalism, Bauhaus, Art Deco, Traditional Japanese, Classical / Beaux-Arts, Biophilic / Tropical Modernism, Contemporary, Gothic) × 3 difficulty tiers (easy, medium, hard).
- **6 popular interiors tasks** — 2 easy, 2 medium, 2 hard iconic film, retail, museum, and academic interiors (*Dune*, Apple Cotai & Fifth Ave, The Met, NYPL Rose Main Reading Room, UC Berkeley Bakar Gateway).

Native verifiers v1 environment (`verifiers>=0.5.0`) with zero JVM dependency at rollout time. The MCP tool server (`mine_reconstruct.tools`) runs in-process/stdio against a bounded `VoxelWorld`, and submission irreversibly freezes the final state into an immutable `WorldSnapshot`.

## Agent interface and trust model

All tasks share the exact same `STANDARD_SYSTEM_PROMPT` and `STANDARD_AGENT_PROMPT` (`mine_reconstruct/dataset.py`), exposing only `primary.jpg`, spatial build bounds, and block budget. Verifier-private metadata (`additional_perspectives`, `architectural_characteristics`, and reference-specific `evaluation_criteria`) is isolated inside `verifier_private` in each `task.json` and never sent to the agent.

1. **Minimal voxel primitives + sandboxed Python**: `mc_set_block` and `mc_fill` provide atomic edits; `mc_run_program` executes AST-allowlisted Python inside an isolated worker with timeout enforcement and atomic rollback on error.
2. **Irreversible world freeze**: Calling `mc_submit` (or hitting `max_tool_calls`) freezes the world into an immutable `WorldSnapshot` with environment-owned canonical spawn and reference camera pose. Post-freeze mutation attempts are rejected and logged.
3. **Held-out split guard**: Every task sets `"split": "eval"` and `"held_out_from_training": true`. Calling `load_eval_dataset(for_training=True)` raises a `ValueError` to prevent training contamination.

## Verification and rendering

Upon freeze, the trusted environment evaluates the `WorldSnapshot` independently of agent-controlled cameras or state:

1. **Deterministic structural verification** — build bounds, block/entity budgets, allowed materials, Minecraft 1.20.4 block-state validity, and violation counters (`out_of_bounds_attempts`, `invalid_material_attempts`, `budget_exceeded_attempts`, `program_error_count`, `post_freeze_mutation_attempts`).
2. **Navigability verification** — Minecraft-accurate player movement graph (player dimensions, collision geometry, headroom, stairs, and valid movement transitions) computing `reachable_coverage_ratio`, `inaccessible_component_count`, and `spawn_valid` via BFS.
3. **Trusted multi-view rendering & holistic multimodal judging** — environment-controlled reference-aligned, coverage-driven interior, and structural cutaway renders evaluated across 5 axes: **compositional fidelity**, **spatial interpretation**, **visual and architectural similarity**, **completeness**, and **multi-view coherence**.

The fidelity pilot, diagnostic configuration, local train/eval taskset builders and standalone benchmark use the same visual fidelity reward. The raw task config keeps the legacy reward available via `fidelity_reward=false`. Benchmark reports retain the `hybrid_reward` field for compatibility and label new scores with `reward_mode=fidelity`. Use a fresh output directory for each comparison. The default held-out benchmark directory is `bench/eval_runs/fidelity_v2`.

The agent can call `mc_search_materials(query)` for up to ten permitted block IDs. Invalid edits return suggestions without substituting blocks. Both runners send checkpoint images in a user message after the tool results. The benchmark stores paths relative to each run directory.

The shared reward records each component, including for unfinished builds. Evaluation errors are recorded separately from agent outcomes. See the [pilot plan](../rl/README.md) for the training selection and diagnostic gates.

### Dual-mode rendering (`rendering/`)

Both modes render the exact same underlying voxel world without altering geometry or adding blocks unavailable to the agent:

- **Evaluation mode (`evaluation`)** — headless `schematic-renderer` (`1.6.1`, Playwright Chrome + SwiftShader), standardized vanilla textures, neutral lighting + SSAO/SMAA, fixed `800×600`, ~5.85 s for 5 views (zero JVM). Used for automated benchmarking and RL evaluation.
- **Showcase mode (`showcase`)** — live Minecraft `1.20.4` Fabric (`0.16.14`) client with `Sodium 0.5.8`, `Iris 1.7.2`, `ModernArch R304 [128x]`, and `Rethinking Voxels` (`r0.1-beta9` on GL 4.3+ Linux/Windows; `beta18d` on macOS GL 4.1), `1920×1080` default. Used for visual inspection and side-by-side comparisons.

```bash
python3 env/rendering/install_showcase.py
python3 env/rendering/render_scene.py --mode evaluation
python3 env/rendering/render_scene.py --mode showcase --width 1280 --height 720
```

## Dataset (`data/eval/`)

33 distinct interiors backed by **64 verified, non-AI photographs** (33 primary references + 31 judge-only perspectives across 15 multi-view interiors):

| Style / Collection | Easy | Medium | Hard |
|---|---|---|---|
| **Mid-century modern** (`mid_century/`) | Timber-Ceiling Living Room *(3)* | Sunken Square Conversation Pit *(4)* | Richard Neutra Open-Plan Residence *(1)* |
| **Brutalism** (`brutalism/`) | Board-Formed Concrete & Walnut Forest Living Room *(1)* | Kimbell Art Museum Vaulted Gallery *(3)* | Wallace Corporation Chamber — *Blade Runner 2049* *(2)* |
| **Bauhaus** (`bauhaus/`) | Concrete-Beam & Primary-Accent Dining Studio *(1)* | Double-Height Primary-Color Staircase Hall *(1)* | Original Bauhaus *Vorkurs machen* Exhibition Hall *(1)* |
| **Art Deco** (`art_deco/`) | Green & Gold Marble Arched Foyer *(1)* | The Chancery Rosewood Lounge Bar — Joseph Dirand *(1)* | Guardian Building Art Deco Lobby — Detroit *(3)* |
| **Traditional Japanese** (`japanese/`) | Enkō-ji Temple Tatami Guest Hall *(2)* | Marumado & Engawa Tatami Residence *(5)* | Kyoto Machiya Tsuboniwa Courtyard Interior *(1)* |
| **Classical / Beaux-Arts** (`classical/`) | Neoclassical Stucco-Arch Salon & Study *(1)* | Glyptothek Vaulted Sculpture Hall *(3)* | Musée du Louvre — Grande Galerie *(3)* |
| **Biophilic / Tropical Modernism** (`biophilic/`) | Amantaka Garden Pool Pavilion *(1)* | Skylit Timber & Concrete Courtyard Library *(1)* | Patisandhika Brutalist Tropical Residence *(1)* |
| **Contemporary** (`contemporary/`) | Woven-Rattan Ceiling Garden Study *(1)* | Vesterheim Commons Timber-Oculus Gallery *(1)* | Curved Concrete & Spiral Timber-Stair Studio *(1)* |
| **Gothic** (`gothic/`) | Sainte-Chapelle Upper Chapel *(3)* | Lincoln Cathedral Gothic Nave *(3)* | Notre-Dame Basilica of Montreal *(4)* |
| **Popular Interiors** (`popular_interiors/`) | *Dune (2021)* Arrakeen Chamber *(1)*; Apple Cotai Bamboo Grove *(1)* | Apple Fifth Avenue Flagship Hall *(2)*; The Met Roman Sculpture Court *(3)* | NYPL Rose Main Reading Room *(3)*; UC Berkeley Bakar Gateway Atrium *(1)* |

## Training split

The training manifest lists the Hyatt Regency Embarcadero atrium in place of the Wallace chamber. The nine other original training references are retained on disk and omitted from the manifest because they also appear in the held-out evaluation split. Use the manifest-driven loader rather than enumerating image directories.

Both splits use the same Verifiers task, prompts, image encoding, tool configuration, hybrid reward, and deterministic metrics. The benchmark also runs either split through the same renderer and holistic judge. Training uses a separate default benchmark output directory.

```bash
cd env
.venv/bin/vf-validate mine-reconstruct --taskset.split train --only-gold --runtime.type subprocess
.venv/bin/python ../bench/scripts/run_benchmark.py --split train --models <model-id>
```

## Run

Validate locally against all 33 held-out eval tasks:

```bash
cd env
uv sync
.venv/bin/vf-validate mine-reconstruct --only-gold --runtime.type subprocess
```

Run tests:

```bash
cd env
.venv/bin/python -c "import sys; sys.path.insert(0, 'tests'); import test_dataset_and_rendering as t; [getattr(t, k)() for k in dir(t) if k.startswith('test_')]; print('All tests passed')"
```

Evaluate via Prime CLI:

```bash
prime eval run mine-reconstruct --hosted -n 33 -r 1
```

## Attribution

Reference photographs are curated from Wikimedia Commons, Cosmos.so, Are.na, FILMGRAB, and architectural editorial sources (`dezeen.com`, `archdaily.com`, `dwell.com`, `homify.jp`, `yellowtrace.com.au`, `fosterandpartners.com`, `snohetta.com`); per-task `discovery_url`, `original_source_url`, `attribution`, and `license` metadata are preserved in each `task.json` for non-commercial research evaluation. Evaluation rendering uses `schematic-renderer` (AGPL-3.0-only); Showcase rendering uses Minecraft 1.20.4 (Mojang EULA), Fabric Loader / API (Apache-2.0), Sodium (Polyform-Shield-1.0.0), Iris Shaders (LGPL-3.0-only), Rethinking Voxels, and ModernArch 128×.
