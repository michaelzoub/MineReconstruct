# MineReconstruct Environment (`mine-reconstruct`)

## Objective

The **MineReconstruct** environment evaluates and trains multimodal agents on **spatial reconstruction**—reconstructing explorable 3D architectural interiors in Minecraft from visual references—rather than proficiency with Minecraft-specific tooling.

Inside each isolated episode, an agent receives a single primary visual reference photograph of an architectural interior alongside a **consistent task prompt** and interacts with a bounded build volume via a **minimal MCP interface** of fundamental construction primitives (`mc_run_program`, `mc_set_block`, `mc_fill`, `mc_inspect_world`, `mc_render_checkpoint`, optional bounded `mc_render_preview`, `mc_submit`). Upon submission, the trusted environment irreversibly freezes the final world state into a `WorldSnapshot` and targets a **deferred shared evaluation pipeline** (unified across `env/`, `bench/`, and `rl/` only after individual components pass Validation Gates 1–4; see [`../DESIGN.md`](../DESIGN.md#8-benchmark--rl-alignment-deferred-shared-pipeline)):

1. **Deterministic structural verification** — construction boundaries, block budget, allowed materials, Minecraft 1.20.4 block-state validity, and execution constraints.
2. **Navigability verification** — Minecraft-accurate player movement graph (player dimensions, collision geometry, headroom, stairs, and valid movement transitions) with BFS reachability coverage and inaccessible-space detection.
3. **Trusted multi-view rendering & holistic multimodal judging** — environment-controlled reference-aligned, coverage-driven interior, and structural cutaway renders evaluated holistically across **compositional fidelity**, **spatial interpretation**, **visual and architectural similarity**, **completeness**, and **multi-view coherence**.

See **[`../DESIGN.md`](../DESIGN.md)** for the full architecture specification and validation-gated roadmap. This package targets Prime Intellect's **Verifiers v1** (`verifiers>=0.5.0`) framework and is compatible with `vf-validate`, `vf-run`, and `prime env push`.

---

## Package Layout

```text
env/
├── README.md                          # Environment overview, dataset & rendering guide
├── pyproject.toml                     # Verifiers v1 package metadata & dependencies
├── data/
│   └── eval/                          # 33 curated held-out architectural evaluation tasks
│       ├── manifest.json              # Master index (held_out_from_training: true)
│       ├── mid_century/               # Living room, conversation pit, open-plan residence
│       ├── brutalism/                 # Berlin Baumschulenweg hall, Kimbell gallery, Blade Runner Wallace chamber
│       ├── bauhaus/                   # Barcelona Pavilion, studio, Villa Tugendhat living hall
│       ├── art_deco/                  # Villa Cavrois dining hall, Eltham Palace rotunda, hotel lobby
│       ├── japanese/                  # Enkō-ji tatami hall, tatami residence, courtyard interior
│       ├── classical/                 # Dulwich Picture Gallery, Glyptothek Munich, Louvre Grande Galerie
│       ├── biophilic/                 # Amantaka garden pavilion, courtyard library, Patisandhika Bali residence
│       ├── contemporary/              # Rattan garden study, Vesterheim Commons oculus, spiral concrete studio
│       ├── gothic/                    # Sainte-Chapelle Paris, Lincoln Cathedral nave, Notre-Dame Montreal
│       └── popular_interiors/         # Dune, Apple Cotai & Fifth Ave, The Met, NYPL Rose Room, UC Berkeley Gateway
├── rendering/                         # Evaluation & Showcase rendering configurations
│   ├── install_showcase.py            # Reproducible MC 1.20.4 + Fabric + Sodium + Iris + packs installer
│   ├── modes.py                       # Evaluation vs. Showcase mode specs & cinematic camera paths
│   ├── test_interior.py               # Shared 597-block architectural test interior (.schem + RCON)
│   ├── render_scene.py                # Unified CLI rendering the exact same world in either mode
│   ├── eval_renderer.mjs              # Headless Evaluation mode WebGL renderer
│   ├── eval_harness.html              # Evaluation mode HTML harness
│   ├── samples/                       # Sample comparison screenshots (evaluation/, showcase/, side-by-side)
│   └── runtime/                       # (gitignored) Downloaded Minecraft client, mods & packs
├── mine_reconstruct/                  # Prime Intellect Verifiers v1 environment package
│   ├── __init__.py                    # Exports Taskset, verifier, renderer, judge & dataset loader
│   ├── config.py                      # BuildBounds, task/toolset/taskset & render mode configs
│   ├── dataset.py                     # Held-out eval loader with agent/verifier trust separation
│   ├── world.py                       # Bounded VoxelWorld, immutable WorldSnapshot & .schem v2 export
│   ├── sandbox.py                     # AST-allowlisted isolated worker & atomic rollback
│   ├── verifier.py                    # Deterministic + MC-accurate BFS verifier & artifact generation
│   ├── camera_planner.py              # Coverage-driven anti-clipping trusted camera planner
│   ├── renderer.py                    # Decoupled Evaluation renderer & Eval-vs-Showcase sheet generator
│   ├── multimodal_judge.py            # Holistic 5-axis multi-view VLM judge
│   ├── state.py                       # Episode rollout state
│   └── taskset.py                     # Verifiers v1 Taskset, Task, Toolset
└── tests/
    ├── test_dataset_and_rendering.py  # Dataset integrity, prompt isolation & rendering tests
    └── test_principles.py             # Verification tests for all 6 core design principles
```

---

## Quick Start

```bash
cd env
uv sync
.venv/bin/vf-validate mine-reconstruct --only-gold --runtime.type subprocess
.venv/bin/python -c "import sys; sys.path.insert(0, 'tests'); import test_dataset_and_rendering as t; [getattr(t, k)() for k in dir(t) if k.startswith('test_')]; print('All tests passed')"
```

---

## 1. Curated Architectural Reference Dataset (`env/data/eval/`)

The held-out evaluation benchmark contains **33 distinct architectural interiors** (**9 architectural movements × 3 difficulty tiers + 6 Popular Interiors**) with **74 verified, non-AI photographs** (**33 primary reference images + 41 additional judge-only perspectives** across 21 multi-view interiors), curated from [Wikimedia Commons](https://commons.wikimedia.org/), [Cosmos.so](https://www.cosmos.so/), [Are.na](https://www.are.na/), [FILMGRAB](https://film-grab.com/), and architectural editorial sources (`dezeen.com`, `archdaily.com`, `dwell.com`, `homify.jp`, `yellowtrace.com.au`, `fosterandpartners.com`, `snohetta.com`).

| Style / Collection | Easy | Medium | Hard |
|---|---|---|---|
| **Mid-century modern** (`mid_century/`) | Timber-Ceiling Living Room *(3 views)* | Sunken Square Conversation Pit *(4 views)* | Richard Neutra Open-Plan Residence *(1 view)* |
| **Brutalism** (`brutalism/`) | Crematorium Baumschulenweg Hall — Schultes & Frank, Berlin *(3 views)* | Kimbell Art Museum Vaulted Gallery — Louis I. Kahn *(3 views)* | Wallace Corporation Brutalist Chamber — *Blade Runner 2049*, Dennis Gassner *(1 view)* |
| **Bauhaus** (`bauhaus/`) | Barcelona Pavilion Marble & Glass Hall — Mies van der Rohe *(3 views)* | Clerestory Artist Studio *(2 views)* | Villa Tugendhat Living Hall — Mies van der Rohe *(3 views)* |
| **Art Deco** (`art_deco/`) | Villa Cavrois Marble Dining Hall — Robert Mallet-Stevens *(2 views)* | Eltham Palace Circular Entrance Hall — Seely & Paget *(3 views)* | Monumental Marble-Column & Brass-Globe Lobby *(1 view, Are.na)* |
| **Traditional Japanese** (`japanese/`) | Enkō-ji Temple Tatami Guest Hall — Kyoto *(2 views)* | Marumado & Engawa Tatami Residence *(5 views)* | Kyoto Machiya Tsuboniwa Courtyard Interior *(1 view)* |
| **Classical / Beaux-Arts** (`classical/`) | Dulwich Picture Gallery Skylit Hall — Sir John Soane *(2 views)* | Glyptothek Vaulted Sculpture Hall — Leo von Klenze *(3 views)* | Musée du Louvre — Grande Galerie Section *(3 views)* |
| **Biophilic / Tropical Modernism** (`biophilic/`) | Amantaka Tropical Garden Pool Pavilion *(1 view)* | Skylit Timber & Concrete Courtyard Reading Library *(1 view)* | Patisandhika Brutalist Tropical Residence — Canggu, Bali *(1 view)* |
| **Contemporary Architecture** (`contemporary/`) | Woven-Rattan Ceiling Garden Study *(1 view)* | Vesterheim Commons Timber-Oculus Gallery — Snøhetta *(1 view)* | Curved Concrete & Spiral Timber-Stair Plant Studio *(1 view)* |
| **Gothic** (`gothic/`) | Sainte-Chapelle Upper Chapel — Paris *(3 views)* | Lincoln Cathedral Gothic Nave — England *(3 views)* | Notre-Dame Basilica of Montreal *(4 views)* |
| **Popular Interiors** (`popular_interiors/`) | *Dune (2021)* Arrakeen Palace Chamber *(2 views)*; Apple Cotai Central Bamboo Grove *(1 view)* | Apple Fifth Avenue Flagship Hall *(3 views)*; The Met Roman Sculpture Court *(3 views)* | NYPL Rose Main Reading Room *(3 views)*; UC Berkeley Bakar Gateway Atrium *(1 view)* |

### Trust Separation & Holdout Policy

- **Consistent Agent Prompt:** Every interior uses the exact same `STANDARD_SYSTEM_PROMPT` and `STANDARD_AGENT_PROMPT` defined in [`mine_reconstruct/dataset.py`](mine_reconstruct/dataset.py), exposing **only** `primary.jpg` plus spatial bounds and block budget.
- **Verifier-Private Metadata:** Each `task.json` isolates `additional_perspectives`, `architectural_characteristics`, and reference-specific `evaluation_criteria` inside `verifier_private`, reserved exclusively for the trusted verifier and multimodal judge.
- **Held-Out Split Guard:** Every task sets `"split": "eval"` and `"held_out_from_training": true`. Calling `load_eval_dataset(for_training=True)` raises a `ValueError` to prevent post-training contamination.
- **Attribution & Licensing:** Every `task.json` preserves `discovery_url` (Cosmos.so / Are.na), `original_source_url`, `attribution`, and `license`. Editorial architectural photographs are cached locally strictly for non-commercial held-out research evaluation; do not redistribute commercially without rights-holder permission.

---

## 2. Rendering Configuration & Dual Modes (`env/rendering/`)

### Pinned Minecraft 1.20.4 Showcase Stack

Install the reproducible Fabric 1.20.4 client, mods, shaders, and textures (all verified by SHA-1 / SHA-512 checksums into gitignored `env/rendering/runtime/`):

```bash
python3 env/rendering/install_showcase.py
```

| Component | Pinned Version (MC 1.20.4) | Role | License |
|---|---|---|---|
| **Minecraft Java Edition** | `1.20.4` (Client + Server, Java 17) | Base voxel engine matching environment | Mojang EULA |
| **Fabric Loader** | `0.16.14` | Mod loader (`KnotClient`) | Apache-2.0 |
| **Fabric API** | `0.97.3+1.20.4` | Core Fabric hooks | Apache-2.0 |
| **Sodium** | `mc1.20.4-0.5.8` | High-performance chunk rendering engine | Polyform-Shield-1.0.0 |
| **Iris Shaders** | `1.7.2+mc1.20.4` | Shader pipeline compatible with Sodium | LGPL-3.0-only |
| **Rethinking Voxels** | `r0.1-beta9` (GL 4.3+ Linux/Win) & `beta18d` (GL 4.1 macOS) | Interior illumination, shadows & atmosphere | Complementary Agreement |
| **ModernArch 128×** | `R304 [1.20.3-1.21.2] [128x]` | High-res PBR architectural materials & fixtures | All Rights Reserved |

### Evaluation Mode vs. Showcase Mode

Both modes render the **exact same underlying voxel world** (`test_interior.py`: 597 blocks covering wood, concrete, glass, stairs, slabs, lighting, and decorative blocks) without altering geometry or adding blocks unavailable to the agent:

```bash
# Render Evaluation mode (standardized vanilla, neutral lighting, 3 interior + 2 cutaway views)
python3 env/rendering/render_scene.py --mode evaluation

# Render Showcase mode (live Fabric 1.20.4 client with Sodium + Iris + Rethinking Voxels + ModernArch 128x)
python3 env/rendering/render_scene.py --mode showcase --width 1280 --height 720

# Render Showcase cinematic interpolated camera path (9 frames)
python3 env/rendering/render_scene.py --mode showcase --cinematic --width 1280 --height 720
```

| Dimension | **Evaluation Mode** (`evaluation`) | **Showcase Mode** (`showcase`) |
|---|---|---|
| **Backend** | Headless `schematic-renderer` (`1.6.1`, Playwright Chrome + SwiftShader) | Live Minecraft `1.20.4` Fabric client (`Sodium 0.5.8` + `Iris 1.7.2`) + ephemeral offline server |
| **Textures** | Standardized vanilla (`pack.zip`) | `ModernArch R304 [1.20.3-1.21.2] [128x]` |
| **Lighting / Shaders** | Neutral deterministic lighting + SSAO/SMAA | `Rethinking Voxels` (`r0.1-beta9` on GL 4.3+, `beta18d` on macOS GL 4.1) |
| **Resolution** | `800×600` (fixed) | `1920×1080` default (`2560×1440` Retina verified on macOS) |
| **Cameras** | Reproducible interior views + non-destructive ceiling cutaways | Matching comparison viewpoints + smoothstep cinematic camera paths |
| **Measured Performance** | **5.85 s** total for 5 views (**181–689 ms/view**; zero JVM) | **27.7 s** cold for 3 views (4.05 s server + 8.55 s client join + **~0.90 s/shot**); **35.3 s** for 9 cinematic frames (**1.05–2.27 s/frame**) |
| **Primary Use Case** | Automated, parallel benchmarking & RL evaluation | Architectural visualizations, side-by-side model showcases & demo videos |

### Sample Comparison (Identical 597-Block Test Interior)

![Evaluation vs Showcase Rendering Comparison](rendering/samples/comparison_eval_vs_showcase.png)

Individual full-resolution captures are stored in [`rendering/samples/evaluation/`](rendering/samples/evaluation/) (including top-down & isometric cutaways) and [`rendering/samples/showcase/`](rendering/samples/showcase/).

---

## 3. Native Renderer Investigation, Compatibility & Blockers

All findings below were empirically verified by launching both renderers on **macOS 15.6 (Apple Silicon M4, `OpenGL 4.1 Metal - 89.4`, OpenJDK 17.0.18)**:

1. **Does the automated evaluator (`schematic-renderer`) natively support ModernArch 128× and Rethinking Voxels?**
   - **No — Showcase mode requires a separate Minecraft client.** Probing `schematic-renderer@1.6.1` via `renderer.packs.loadPackFromUrl(..., { priority: 10 })` parsed `ModernArch R304` metadata (`packFormat: 22`, 2,396 textures, 39 blockstates, 277 models), but Cubane did not override the bundled vanilla `packFormat: 71` atlas cleanly and has zero support for labPBR normal/specular maps (`_n`/`_s`) or OptiFine/Iris GLSL shaderpacks (`Rethinking Voxels`).
2. **Iris 1.7.2 + Rethinking Voxels `.zip` `ClosedFileSystemException` (Resolved):**
   - Loading `rethinking-voxels_r0.1-beta9.zip` as a compressed archive in Iris `1.7.2+mc1.20.4` threw `java.nio.file.ClosedFileSystemException` at `IdMap.readProperties(IdMap.java:133)` and silently disabled shaders. Extracting shaderpacks into directories inside `shaderpacks/` resolves this cleanly and is automated by `install_showcase.py`.
3. **macOS OpenGL 4.1 Ceiling vs. Rethinking Voxels `r0.1-beta9` (Platform Limitation + Verified Workaround):**
   - `rethinking-voxels_r0.1-beta9` requires OpenGL 4.3+ SSBO / immutable buffer storage (`GL_ARB_shader_storage_buffer_object`, `GL_ARB_buffer_storage`) for its voxel lighting grid. On macOS (`OpenGL 4.1 Metal - 89.4`), Iris aborts pipeline creation with:
     `java.lang.IllegalStateException: Shader storage buffers/immutable buffer storage is not supported on this graphics card`.
   - **Workaround verified live:** `rethinking-voxels_beta18d` (pre-SSBO OpenGL 4.1-compatible Rethinking Voxels build) compiles and renders full shadows, warm interior illumination, bloom, and ModernArch 128× reflections on Apple M4 with zero crashes (only a benign `GL_ARB_shader_image_load_store` warning). `install_showcase.py` and `modes.py` install both versions and automatically select `beta18d` on macOS and `r0.1-beta9` on Linux/Windows OpenGL 4.3+ GPUs.
4. **ModernArch R304 128× minor log warnings:**
   - Loading `ModernArch R304` on 1.20.4 logs benign missing-texture warnings for waxed/oxidized `copper_door` states (added for newer pack revisions) and lowers atlas mipmap level `4 -> 1` due to a 2×2 wire texture. All core architectural blocks (wood, concrete, glass, stairs, slabs, lanterns, bookshelves, foliage, carpets) render cleanly.
5. **Remaining Blockers / Open Items:**
   - **Linux headless showcase automation:** Automated HUD toggle (`F1`) and native framebuffer capture (`F2`) currently use macOS `osascript` (with `screencapture` fallback). Running Showcase mode on headless Linux GPU nodes will require Xvfb/EGL display forwarding plus `xdotool` or a lightweight Fabric screenshot-command mod.
   - **Are.na unauthenticated API restriction:** `api.are.na/v2/search/*` returned `HTTP 403` without an auth token; curation therefore leveraged Cosmos.so's public metadata (following original editorial sources) alongside Are.na curation (`art_deco_hard_hotel_lobby`).
   - **Evaluation renderer license (`AGPL-3.0-only`):** `schematic-renderer@1.6.1` remains AGPL-3.0-only; resolving permissive rendering for production RL scaling is tracked in [`../DESIGN.md`](../DESIGN.md) (Validation Gate 2).

---

## Technical Feasibility & Roadmap

Empirical benchmarks from Experiments 01–10 and Validation Gates 1–4 are documented in [`../experiments/REPORT.md`](../experiments/REPORT.md). Full validation gates and production roadmap live in [`../DESIGN.md`](../DESIGN.md).
