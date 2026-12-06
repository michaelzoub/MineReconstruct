# MineReconstruct Architecture Specification & Implementation Plan

> **Status:** Draft v0.1 — Design specification and validation-gated implementation plan.  
> **Empirical Baseline:** Grounded in [experiments/REPORT.md](experiments/REPORT.md) (Experiments 01–10).  
> **Commitment Policy:** Production architecture and reward aggregation weights remain provisional until Validation Gates 1–4 pass.

---

## 1. Core Design Principles

MineReconstruct evaluates **spatial reconstruction capabilities** rather than proficiency with Minecraft-specific tooling. Every design choice in this specification derives from six principles:

1. **Minimal, Primitive Agent Interface** — Keep the agent's toolset and MCP surface as lightweight as possible. Favor fundamental voxel primitives and sandboxed programmatic execution over specialized tools. Allow agents to write their own procedural abstractions; **do not** provide high-level architectural tools (`hollow_box`, `build_room`, `place_furniture`, WorldEdit brushes, etc.) that partially solve the reconstruction task.
2. **Trusted Environment Control** — World freezing, evaluation camera selection, rendering, deterministic verification, and multimodal judging are controlled exclusively by the trusted environment—never the agent.
3. **Holistic Multi-View Multimodal Evaluation** — Judge reconstructions across **compositional fidelity**, **spatial interpretation**, **visual and architectural similarity**, **completeness**, and **multi-view coherence**. Evaluate *all* perspectives holistically rather than over-rewarding the reference-aligned camera; penalize missing architectural elements, unfinished interiors, and single-viewpoint facades.
4. **Minecraft-Accurate Deterministic Verification** — Extract a player movement graph from the frozen world state and run BFS to measure reachable interior coverage and inaccessible spaces, accounting for real Minecraft player dimensions, collision geometry, headroom, stairs, and valid movement transitions—alongside strict boundary, material, and block-budget checks.
5. **Benchmark & RL Alignment (Deferred Shared Pipeline)** — Keep benchmarking (`bench/`) and future RL (`env/`, `rl/`) aligned on the same underlying evaluation objectives by targeting a shared evaluation pipeline that exposes all individual metrics alongside an aggregate score. **Do not implement the shared evaluation pipeline or commit to specific reward weights or aggregation strategies** until the individual evaluation components have been experimentally validated.
6. **Simplicity, Isolation & Validation First** — Prioritize simplicity, reproducibility, rollout isolation, and execution efficiency. Use Prime Intellect's `runebench` and `factorio-play` (`factory-sim`) as architectural references without inheriting unnecessary complexity. Experimentally validate the agent interface, automated rendering, navigability verifier, and multimodal judge before committing to production architecture.

---

## 2. System Architecture & Trust Boundaries

Empirical benchmarks ([REPORT.md §4](experiments/REPORT.md)) showed that an in-memory deterministic voxel simulator outperforms a live Minecraft 1.20.4 JVM by **13,900× on reset**, **1,947× on bulk construction**, and **30–40× on RAM**, while maintaining exact parity on static architectural scenes and exporting Sponge `.schem` v2 files in `<0.1 ms`.

MineReconstruct targets a **decoupled lightweight simulation + trusted evaluation** architecture (modeled on `factorio-play` / `factory-sim` for execution efficiency and `runebench` for strict trust separation). Each evaluation subsystem is validated independently in Phase 1 before unifying them into a shared pipeline:

```mermaid
flowchart TD
    Agent["Untrusted Agent (Multimodal LLM)"]
    MCP["Minimal Verifiers v1 MCP Toolset"]
    Sandbox["Isolated AST-Allowlisted Python Worker (EvalPool)"]
    World["Trusted Bounded VoxelWorld (Per-Rollout Isolated)"]
    Preview["Bounded Preview Renderer (Agent-Requested Views)"]
    Freeze["Immutable WorldSnapshot (.schem v2 + Voxel Grid)"]

    subgraph EvalPipeline["Trusted Evaluation (Target Shared Pipeline — Deferred Until Validated)"]
        Det["Deterministic Verifier (Bounds, Budget, Materials, Block-States)"]
        Nav["Navigability Verifier (MC-Accurate Movement Graph + BFS)"]
        Cam["Trusted Camera Planner (Ref-Aligned + Coverage + Anti-Clipping)"]
        Rend["Pooled Headless Renderer"]
        Judge["Multimodal Judge (5-Axis Holistic Rubric)"]
        Report["Individual Metrics + Reproducible Aggregate (Weights Deferred)"]
    end

    Agent -->|"Primitives / Program / Preview / Submit"| MCP
    MCP --> Sandbox
    Sandbox -->|"Primitive World Facade Only"| World
    MCP -->|"Inspect / Submit"| World
    MCP -->|"Bounded Preview"| Preview
    World --> Preview
    World -->|"Freeze on Submit / Stop"| Freeze

    Freeze --> Det
    Freeze --> Nav
    Freeze --> Cam
    Nav -->|"Reachable Interior Cells"| Cam
    Cam -->|"Validated Camera Poses"| Rend
    Freeze --> Rend
    Rend -->|"All Evaluation Renders"| Judge
    Det --> Report
    Nav --> Report
    Judge --> Report
```

### Trust & Anti-Reward-Hacking Invariants

Adapted from `runebench` (strict privilege separation) and `factory-sim` (narrow facade + isolated killable execution):

- **Read/Write Isolation:** The agent has zero filesystem or memory access to reference assets, evaluation camera selection, renderer code, judge prompts, or grading logic.
- **Immutable Freeze on Submission:** Calling `submit` (or hitting step/turn limits) transitions the world state to frozen; all subsequent mutation calls are rejected.
- **Isolated Programmatic Execution:** Agent code is checked by a strict AST allowlist (no imports, no private/dunder attributes, no `eval`/`exec`/`open`/format-string escapes) and executed inside a killable `spawn` worker process with hard CPU/wall-clock and memory limits.
- **Separate Preview vs. Evaluation Cameras:** Agent preview rendering is purely a self-inspection aid (rate-limited and optional); evaluation cameras are generated strictly post-freeze by the trusted camera planner.

### Architectural Lessons Adopted vs. Rejected from References

| Reference | Adopted | Explicitly Avoided |
|---|---|---|
| **`primeintellect/runebench`** | Strict agent/verifier trust separation; single declared `vf.Task` class; server-side scoring outside agent reach. | Heavy per-rollout microVMs (8 GB RAM, ~90 s engine boot); `/sbin/init` entrypoint workarounds; live game-server save polling. |
| **`divagr/factorio-play` & `factory-sim`** | Lightweight deterministic Python/C-style simulator; single world API backing MCP tools + AST-allowlisted programmatic sandbox (`EvalPool`); explicit `train`/`val`/`holdout` splits; offline real-engine parity tests. | Custom domain-specific factory loop complexity not needed for static architectural reconstruction. |
| **`MineDojo/Voyager`** | Line-mapped execution error feedback for agent self-correction; procedural code composition concept. | Survival gameplay primitives (`craftItem`, `mineBlock`, `exploreUntil`); raw `eval()` in host process; legacy single-bot global state. |

---

## 3. Minimal Agent Interface & MCP Surface

To evaluate spatial reconstruction rather than tool mastery, the MCP surface is intentionally small. All mutations pass through the same trusted `VoxelWorld` constraint checker (bounds, block budget, allowed block/state registry).

### Exposed Tools (Candidate Minimal Surface)

| Tool | Purpose | Notes |
|---|---|---|
| `run_program(code: str)` | Execute AST-allowlisted Python `def build(world):` inside an isolated, timeout-killed worker. | Primary construction path. Agents define their own helper functions, loops, symmetry, and geometry abstractions. |
| `set_block(x, y, z, block_state)` | Place or clear (`air`) a single voxel. | Fundamental primitive for surgical edits after visual inspection. |
| `fill(x1, y1, z1, x2, y2, z2, block_state)` | Fill an axis-aligned rectangular region with a single block state. | Fundamental Minecraft primitive; avoids hundreds of single-block round-trips for small edits. |
| `inspect_world(query?)` | Return lightweight world summary (bounds, spawn, block count/budget, material counts, optional bounded voxel slice). | Enables spatial verification without dumping massive raw grids into context. |
| `render_checkpoint()` | Render the trusted canonical reference-aligned camera pose(s) during construction so the agent can verify orientation, framing, and scale against the visual reference before final submission. | Uses the **exact** environment-owned reference camera pose later used in evaluation; prevents 90°/180° orientation or framing drift without giving the agent control over evaluation cameras. |
| `render_preview(views)` | Render a bounded number of agent-requested camera poses (validated against clipping/bounds) and return images. | Optional auxiliary self-inspection aid; rate-limited and gated for ablation in Gate 1. |
| `submit(notes?)` | Freeze the final world state and end the episode for evaluation. | Irreversible; prevents post-submission tampering. |

### Fundamental `world` Facade Inside `run_program`

Inside `def build(world):`, the sandbox exposes **only** fundamental voxel primitives and read-only task metadata:

- `world.set_block(x: int, y: int, z: int, state: str) -> None`
- `world.fill(x1: int, y1: int, z1: int, x2: int, y2: int, z2: int, state: str) -> int`
- `world.get_block(x: int, y: int, z: int) -> str`
- Read-only properties: `world.bounds`, `world.spawn`, `world.max_blocks`, `world.block_count`, `world.allowed_materials`

**Explicitly Excluded (Correcting Earlier Experiment 10 Prototype):**
- **No** `world.hollow_box(...)`, `build_wall(...)`, `build_room(...)`, `place_furniture(...)`, `auto_roof(...)`, or parametric architectural macros. If an agent wants a room shell, staircase, or colonnade, it writes a Python function using `set_block`/`fill`.
- **Atomic Call Semantics:** If `run_program` fails mid-execution (out-of-bounds, invalid block/state, budget exceeded, syntax/AST violation, or timeout), the world state rolls back to its pre-call snapshot while recording the violation counter and returning a clear line-numbered error trace so the agent can self-correct cleanly.

### Verifiers v1 Packaging Requirements

Per empirical findings in [REPORT.md §2.7](experiments/REPORT.md#L122-L132) (`verifiers>=0.5.0`):
- Use a single declared `MineReconstructTask(vf.Task[MineReconstructTaskData, MineReconstructState, MineReconstructTaskConfig])` with all 3 generic type parameters.
- Declare `toolsets(cls, config)` as a `@classmethod`.
- Expose `if __name__ == "__main__": MineReconstructToolset.run()` so Verifiers can spawn the MCP HTTP subprocess cleanly.

---

## 4. End-to-End Task Lifecycle

Each episode executes a strictly ordered 7-step lifecycle:

1. **Task Initialization & Canonical Reference Anchor** — Initialize a fresh, isolated `VoxelWorld` with task-specific `BuildBounds`, `max_blocks`, `spawn` anchor, allowed block palette, and an immutable **canonical reference camera pose** `(pos, look_at, fov)` establishing the coordinate frame and orientation. Provide the agent with the visual reference image(s) and instructions to reconstruct the interior as an explorable 3D Minecraft environment.
2. **Iterative Build, Alignment Checkpoint & Refinement Loop** — The agent inspects constraints, constructs via `run_program` / `set_block` / `fill`, invokes the **reference-alignment checkpoint** (`render_checkpoint`) to compare its in-progress build from the exact canonical reference angle/direction against the reference image, optionally inspects additional preview views, and refines the 3D interior until calling `submit` or reaching the turn/tool-call limit.
3. **World Freeze** — Upon submission (or stop condition), freeze the world into an immutable `WorldSnapshot` containing the canonical voxel dictionary, explicit block states, violation counters, episode metadata, and exported Sponge `.schem` v2 bytes.
4. **Trusted Multi-View Evaluation Rendering** — The trusted camera planner computes reference-aligned, coverage-driven interior, and structural cutaway perspectives with strict visibility, clearance, and anti-clipping validation, then renders all evaluation views via the pooled headless renderer.
5. **Multimodal Evaluation** — Provide the original reference image(s) and all trusted evaluation renders to the multimodal judge, returning structured scores and defect lists across all 5 evaluation dimensions.
6. **Deterministic Verification** — Run deterministic verification of construction boundaries, block budgets, material & block-state validity, execution limits, and Minecraft-accurate BFS navigability (reachable coverage and inaccessible space detection).
7. **Metric Reporting & Reproducible Aggregation** — Record all individual deterministic, navigability, and multimodal metrics alongside a reproducible aggregate score (aggregation formula and weights deferred until validation completes).

---

## 5. Automated Rendering & Trusted Camera Selection

### 5.1 Decoupled Pooled Rendering Architecture

Rendering is decoupled from world simulation via a `SceneRenderer` interface that accepts an immutable `WorldSnapshot` (or `.schem` v2 + cutaway slice) and a list of camera specifications:
- Eliminates per-rollout browser/JVM memory overhead (simulations stay ~20–24 MB/worker).
- Supports pooled headless workers for parallel RL rollouts and high-resolution renders for offline benchmarking.

> [!WARNING]
> **Unresolved Licensing Constraint (Gate 2 Blocker):** In Experiment 04, `prismarine-viewer@1.33.0` (MIT) had severe MC 1.20.4 texture/geometry bugs, while `schematic-renderer@1.6.1` produced clean SSAO renders in 133–674 ms/view **but is licensed `AGPL-3.0-only`**. Production commitment requires resolving this in Validation Gate 2 by evaluating:
> 1. Whether `AGPL-3.0-only` is acceptable for the target release/hosting model, vs.
> 2. A thin permissive (MIT/Apache-2.0) Three.js/WebGL voxel mesher using standard Minecraft blockstate/model JSON assets (or patching `prismarine-viewer`'s 1.20.4 atlas), vs.
> 3. Headless Blender/Chunky for offline `bench/` parity paired with fast WebGL for `rl/`.

### 5.2 Trusted Camera Portfolio

All evaluation cameras are selected deterministically by the trusted environment from the frozen world and navigability graph—never by the agent:

1. **Reference-Aligned Perspective(s):** Uses the **exact same canonical reference camera pose `(pos, look_at, fov)`** anchored at task initialization and exposed via the construction-phase `render_checkpoint()` tool. Fixing this anchor upfront ensures the agent builds in the same coordinate orientation and framing that evaluation compares against—while keeping camera selection strictly controlled by the trusted environment (never chosen by the agent). Any secondary reference perspectives (when present in held-out tasks) are anchored relative to this same global frame.
2. **Coverage-Driven Interior Perspectives:** Programmatically selected from **reachable interior standing cells** (produced by the navigability BFS) at player eye height (`+1.62` blocks):
   - Generate candidate camera poses `(pos, yaw, pitch)` across spatially dispersed reachable cells (e.g., corners, opposite ends, secondary rooms, upper landings).
   - Score candidates by novel visible interior voxel/surface coverage using fast raycasting over the voxel grid, and select a fixed budget of `K` views (e.g., 3–4 interior views) via greedy maximum coverage.
   - Guarantees that secondary rooms, rear walls (behind the reference camera), and alcoves are explicitly photographed.
3. **Structural Cutaway / Overview Perspectives:** Deterministic ceiling-cutaway top-down and opposite diagonal isometric views (generated non-destructively via `max_y_clip` snapshot export) exposing full floor plan, room connectivity, wall thickness, and roof/ceiling omission checks.

### 5.3 Camera Validity, Anti-Clipping & Occlusion Guards

Every candidate interior camera pose must pass deterministic geometric checks before rendering:

- **Clearance / No Clipping:** Camera position must lie inside a passable interior voxel with a minimum clearance radius (`>= 0.35` blocks) from any solid collision AABB, preventing camera near-plane clipping into walls, beams, lanterns, or furniture.
- **Minimal Immediate Occlusion:** Cast a coarse frustum ray grid from `(pos, look_at, fov)`. Reject any pose where:
  - Too high a fraction of rays terminate within `< 1.2` blocks (camera staring into a pillar/wall), or
  - Too high a fraction of rays escape the build bounds without hitting constructed interior surfaces (looking out into void).
- **Graceful Fallback:** If an agent constructs a completely solid or non-navigable cube with no valid interior camera cells, record `valid_interior_cameras = 0` as an explicit deterministic diagnostic and fall back to exterior/cutaway renders so the pipeline never crashes and the judge cleanly penalizes the unexplorable build.

---

## 6. Deterministic Verification & Navigability

### 6.1 Structural & Constraint Verification

Executed purely in Python over the frozen `WorldSnapshot` (with `minecraft-data` 1.20.4 schemas):

- **Bounds compliance:** Zero blocks outside `BuildBounds` (enforced at build time and re-verified on snapshot).
- **Block budget compliance:** `block_count <= max_blocks`, plus violation attempt counters (`out_of_bounds_attempts`, `invalid_material_attempts`, `budget_exceeded_attempts`, `program_error_count`).
- **Material & block-state validity:** Validate every block ID against the task's allowed palette and validate every `[prop=val]` block state against Minecraft 1.20.4's schema (valid property names/values, multi-block integrity for `door[half=lower/upper]` and `bed[part=head/foot]`, and basic support/attachment checks for non-floating blocks like carpets/torches/hanging lanterns).
- **Offline Real-Minecraft Parity Suite:** Maintain an automated parity test suite (modeled on `factory-sim`'s FactorioGym parity tests) that loads exported `.schem` scenes into a live Minecraft 1.20.4 server to guarantee valid block states and matching navigability results without paying JVM overhead during rollouts.

### 6.2 Minecraft-Accurate Player Movement Graph & BFS

Upgrade the prototype BFS from Experiment 05/09 to faithfully model Minecraft player collision and traversal geometry:

- **Player Dimensions:** Axis-aligned bounding box `width = 0.6`, `height = 1.8`, `depth = 0.6` centered on standing position `(x + 0.5, y_surface, z + 0.5)` (with sub-voxel surface height `y_surface` determined by the supporting block's top collision AABB).
- **Block Collision Geometry (`minecraft-data` 1.20.4):**
  - Full solid blocks (`height = 1.0`).
  - Bottom slabs (`height = 0.5`), top slabs (`[0.5, 1.0]` ceiling obstruction).
  - Carpets (`height = 0.0625`, walkable over solid support; does not block headroom).
  - Stairs (`facing`, `half`, `shape`): stepped collision boxes (`0.5` lower half + `1.0` upper half on the facing side) enabling smooth continuous ascent/descent without jumping when approached from valid directions, while blocking traversal from blocked sides or low-headroom ceilings.
  - Doors & trapdoors: distinguish passable doorways (open or player-operable wooden doors) from locked/iron doors or closed trapdoor ceilings.
  - Non-colliding decor (torches, signs, banners) vs. small-collision fixtures (lanterns, fences with `1.5`m collision height that block jumping over).
- **Standing Node Validity:** A cell `(x, y, z)` with top support elevation `h_surf` is standable iff:
  1. A solid/support collision surface exists immediately beneath `h_surf`, and
  2. The player's `0.6 × 1.8 × 0.6` AABB placed at `h_surf` intersects **no** solid collision boxes (accurate headroom check across `y`, `y+1`, and `y+2` as needed for elevated surfaces like slabs/stairs).
- **Valid Movement Transitions (Directed Graph Edges):**
  - **Walk / Step-up (cardinal):** `Δh <= 0.6` (flat walk, carpet, bottom slab, oriented stairs) with unobstructed swept AABB.
  - **Jump step-up (cardinal):** `0.6 < Δh <= 1.25` (e.g., full 1-block climb) requiring full `1.8`m clearance at source, jump-apex clearance above source (`h_from + 1.25 + 1.8` / block headroom check), and unobstructed landing.
  - **Safe drop-down (cardinal):** `-3.0 <= Δh < 0` (no fall damage) with unobstructed clearance through the descent column above the destination.
  - **Diagonal movement:** Allowed only if **both** orthogonal intermediate columns (`(x+dx, z)` and `(x, z+dz)`) are unobstructed across the full player height (prevents diagonal clipping through wall corners).
- **BFS & Metrics Extracted:**
  - Run BFS from canonical `spawn` across all valid directed edges.
  - Classify interior standable cells (excluding exterior void/roof cells outside the enclosed/constructed interior footprint).
  - Compute connected components of unreachable standable interior cells to localize sealed rooms, blocked corridors, or overly low doorways.
  - **Exposed Metrics:** `spawn_valid`, `total_interior_cells`, `reachable_cells`, `reachable_coverage_ratio`, `inaccessible_component_count`, `largest_inaccessible_component_cells`, `inaccessible_bboxes`.

---

## 7. Holistic Multimodal Evaluation

### 7.1 Inputs & Viewpoint Presentation

The multimodal judge receives:
1. Original visual reference image(s) (clearly labeled `REFERENCE`).
2. All trusted evaluation renders, clearly labeled by perspective type (`REFERENCE-ALIGNED`, `INTERIOR COVERAGE VIEW 1..K`, `TOP-DOWN CUTAWAY`, `DIAGONAL CUTAWAY`).
3. Structured scene metadata (optional task constraints, never internal agent reasoning or code).

### 7.2 Five Evaluation Dimensions

Every evaluation outputs structured JSON validated via Pydantic, exposing all five scores individually (1.0–10.0 scale) plus per-viewpoint defect diagnostics:

| Dimension | What It Evaluates | Key Anti-Gaming Anchors |
|---|---|---|
| **`compositional_fidelity`** | Presence, relative proportion, and spatial placement of primary architectural and interior elements from the reference. | Penalizes missing focal furniture/fixtures or severely distorted proportions. |
| **`spatial_interpretation`** | Quality of 3D spatial understanding—room geometry, depth, scale, circulation, and plausible 3D inference of areas occluded in the 2D reference. | Rewards coherent explorable 3D volume; penalizes flat/crushed depth or obstructive clutter. |
| **`visual_architectural_similarity`** | Material palette, color/texture fidelity, architectural detailing, and lighting/atmosphere alignment with the reference. | Penalizes mismatched materials or crude monochromatic substitutions. |
| **`completeness`** | Thoroughness of the entire interior across all walls, floors, ceilings, corners, and inferred regions. | Directly penalizes unfinished rooms, missing back walls/ceilings, empty shells, and placeholder areas. |
| **`multi_view_coherence`** | Visual and structural consistency across *all* rendered perspectives—not just the reference-aligned camera. | Explicitly penalizes "Potemkin / billboard" facades that only look convincing from one viewpoint, as well as disconnected/broken geometry seen from alternate angles. Tied to substantive reference-aligned geometry so an empty box cannot score high. |

### 7.3 Balancing All Perspectives

- The judge prompt explicitly instructs holistic evaluation across **every** provided perspective, forbidding disproportionate credit for the reference-aligned image alone.
- Require the judge to enumerate `per_view_observations` and `defects` *before* emitting numeric scores (reduces anchoring bias toward the first candidate image).
- Run deterministic/low-temperature inference (`temperature=0.0`, JSON schema enforcement) and validate multi-sample variance and cross-VLM agreement in Gate 4.

---

## 8. Benchmark & RL Alignment (Deferred Shared Pipeline)

> [!NOTE]
> **Not Implemented Yet:** Do **not** build the unified shared evaluation pipeline, finalize its schemas/module APIs, or commit to reward weights or aggregation strategies until Validation Gates 1–4 have experimentally validated each evaluation component.

### 8.1 Target Alignment Principle

Once the agent interface, automated rendering, deterministic/navigability verification, and multimodal judge are experimentally validated:

- **Shared Evaluation Pipeline:** Benchmarking (`bench/`) and future RL training (`env/`, `rl/`) will share a single evaluation pipeline so that future RL rewards optimize the exact same underlying objectives used on benchmark tasks.
- **Individual Metrics First:** Every evaluation will expose all individual metrics (deterministic checks, navigability coverage/inaccessible regions, rendering diagnostics, and all 5 multimodal judge dimensions) alongside an aggregate score.
- **Deferred Reward Weights & Aggregation:** No reward weights, thresholds, or aggregation formulas are committed in advance. Aggregation strategies will be ablated empirically only after the evaluation pipeline has been validated on diverse architectural interiors.

---

## 9. Current Layout vs. Deferred Production Structure

The repository keeps the standalone Verifiers v1 environment package in `env/`, benchmarking harnesses and runs in `bench/`, pre-production experiments and validation gates in `experiments/`, and future RL post-training in `rl/`:

```text
MineReconstruct/
├── DESIGN.md                       # This specification & validation-gated plan
├── README.md                       # Project overview & root commands
├── Makefile                        # Convenience commands (start-mc-server, test, validate)
├── env/
│   ├── README.md                   # Environment overview, dataset & rendering guide
│   ├── pyproject.toml              # Standalone Verifiers v1 package metadata
│   ├── mine_reconstruct/           # Core Verifiers v1 environment package
│   ├── data/eval/                  # 33 curated held-out architectural evaluation tasks
│   ├── rendering/                  # Dual-mode rendering stack (Evaluation + Showcase)
│   └── tests/                      # Unit, dataset & core-principles test suites
├── bench/                          # Benchmarking scripts (`scripts/`) & recorded runs (`runs/`)
├── experiments/                    # Technical feasibility PoCs (01–10) & Validation Gates (1–4)
└── rl/                             # Placeholder for future RL post-training & reward ablations
```

---

## 10. Validation-Gated Implementation Plan

No production architecture or reward formula is finalized until **Phase 1 (Validation Gates 1–4)** succeeds empirically.

### Phase 1 — Experimental Validation Gates (Pre-Production)

Each gate runs as an isolated, reproducible experiment under `experiments/` with concrete pass/fail criteria:

| Gate | Scope | What We Validate | Exit Criteria |
|---|---|---|---|
| **Gate 1: Minimal Agent Interface** | `run_program` (primitives-only facade, no `hollow_box`/macros) + `set_block`/`fill`/`inspect_world`/`render_preview`/`submit` | Run live multi-turn `vf-run` rollouts across 2–3 models; verify agents write their own procedural Python helpers; measure atomic rollback on errors and whether `render_preview` improves reconstruction fidelity. | Models build multi-room interiors cleanly with zero high-level macros; 100% sandbox escape tests blocked; atomic rollback verified; clear latency/token profile for preview vs. non-preview loops. |
| **Gate 2: Trusted Rendering & Camera Planner** | Coverage-driven camera planner + anti-clipping/occlusion filters + renderer licensing & Linux pooled throughput | Resolve `schematic-renderer` AGPL-3.0 vs. permissive renderer; validate raycast anti-clipping/occlusion rejection on cramped interiors, pillars, and solid cubes; benchmark pooled headless rendering at 32–64 concurrent requests. | Permissive or license-approved renderer achieving clean 1.20.4 visual fidelity; 0 clipped/occluded evaluation views on test suite; sustainable pooled throughput & RAM budget documented. |
| **Gate 3: MC-Accurate Navigability & Block-State Parity** | `0.6×1.8` player AABB, stairs, slabs, doors, carpets, headroom, diagonal corner-clipping + `minecraft-data` 1.20.4 block-state validation | Construct an adversarial obstacle test suite (oriented stairs, half-slabs, 1-block crawl slits, 1.5-block low ceilings, open/closed doors, diagonal pinches, trapped alcoves, elevated landings) and compare Python BFS against live Minecraft 1.20.4 + Mineflayer Pathfinder. | 100% pass/fail reachability parity with live Minecraft 1.20.4 on the obstacle suite; 0% invalid `.schem` imports; `< 5 ms` BFS runtime on 32×16×32 interiors. |
| **Gate 4: 5-Axis Multimodal Judge & Anti-Gaming** | 5-dimension rubric (`compositional_fidelity`, `spatial_interpretation`, `visual_architectural_similarity`, `completeness`, `multi_view_coherence`) | Evaluate ≥10 diverse interior scenes + synthetic adversarial exploits (single-viewpoint 2D billboard facing reference camera, hollow back walls, missing ceiling, empty self-consistent box, blocked doorway). Measure test-retest variance and agreement across ≥2 VLM judges. | Clean monotonic separation across quality tiers; all single-viewpoint/billboard and empty-box exploits strongly penalized across `completeness` and `multi_view_coherence`; low run-to-run variance. |

### Phase 2 — Core Environment, Shared Evaluation Pipeline & Interior Dataset *(Deferred Until Gates 1–4 Pass)*

*Do not implement the shared evaluation pipeline until Gates 1–4 succeed.*

1. **Core Simulator & Sandbox:** Promote the validated voxel world, `minecraft-data` 1.20.4 schema checker, Sponge `.schem` v2 exporter, AST validator, and killable worker pool into `env/mine_reconstruct/`.
2. **Shared Evaluation Pipeline:** Design and implement the unified evaluation pipeline uniting deterministic checks, MC-accurate navigability BFS, trusted camera selection, pooled rendering, and the 5-axis multimodal judge, exposing all individual metrics without committing to final reward weights.
3. **Reference Interior Dataset:** Curate a diverse set of visually interesting architectural interiors (varied room topologies, elevations/stairs, lighting, material palettes, and multi-room sightlines) partitioned into `train`, `val`, and `holdout` splits with task metadata (`BuildBounds`, `max_blocks`, canonical spawn/reference camera specification).

### Phase 3 — Verifiers v1 Environment & Benchmark Suite (`env/` & `bench/`)

1. **Verifiers v1 Integration:** Wire `MineReconstructTaskset`, `MineReconstructTask`, and minimal `MineReconstructToolset` to the shared evaluation pipeline; verify `vf-validate` (`valid_rate = 1.0`) and isolated multi-rollout concurrency.
2. **Offline Parity & Regression Tests:** Add pytest suites covering sandbox security, atomic rollback, camera anti-clipping, navigability edge cases, and optional live-Minecraft `.schem` import parity.
3. **Initial Benchmarking (`bench/`):** Run multi-model baseline evaluations across frontier and open-weights multimodal models, logging full per-metric `EvaluationResult` records and multi-view visual galleries.

### Phase 4 — Reward Calibration & RL Post-Training (`rl/`)

1. **Offline Metric & Aggregation Analysis:** Using Phase 3 benchmark traces, inspect correlations, failure modes, and Pareto tradeoffs across deterministic, navigability, and multimodal metrics; ablate candidate aggregation strategies offline before committing to v1 weights.
2. **Short RL Pilot & Reward-Hacking Audit:** Run small-scale RL pilots on `train` splits and manually inspect top-rewarded rollouts across all rendered perspectives to catch subtle judge or navigability exploits.
3. **Production Freeze:** Lock v1 environment configuration, reward aggregator version, and benchmark baseline split.
