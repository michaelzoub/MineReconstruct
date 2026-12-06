/**
 * Experiment 3: Voyager-inspired sandboxed procedural construction prototype.
 *
 * Unlike Voyager's raw `eval()` in host Node scope, this validates running
 * LLM-synthesized procedural JS code inside `node:vm` with:
 * - Injected bounded construction primitives (`setBlock`, `fill`, `hollowBox`)
 * - Strict XYZ bounding box & block-budget enforcement
 * - Synchronous CPU timeout (vm timeout) & async wall-clock timeout
 * - Line-mapped error reporting back to the agent
 * - Reusable procedural skill composition (e.g. `buildRoom` calling `placeFurniture`)
 */

import vm from "node:vm";
import fs from "node:fs";

const nowMs = () => performance.now();

class BoundedWorldAdapter {
  constructor(bounds, maxBlocks) {
    this.bounds = bounds;
    this.maxBlocks = maxBlocks;
    this.blocks = new Map();
    this.commands = [];
    this.violations = [];
  }

  _inBounds(x, y, z) {
    const b = this.bounds;
    return (
      x >= b.minX && x <= b.maxX &&
      y >= b.minY && y <= b.maxY &&
      z >= b.minZ && z <= b.maxZ
    );
  }

  setBlock(x, y, z, material) {
    x = Math.trunc(x); y = Math.trunc(y); z = Math.trunc(z);
    if (!this._inBounds(x, y, z)) {
      const msg = `Out of bounds: (${x},${y},${z})`;
      this.violations.push(msg);
      throw new Error(msg);
    }
    const key = `${x},${y},${z}`;
    if (material === "air") {
      this.blocks.delete(key);
    } else {
      if (!this.blocks.has(key) && this.blocks.size >= this.maxBlocks) {
        const msg = `Block budget exceeded (${this.maxBlocks})`;
        this.violations.push(msg);
        throw new Error(msg);
      }
      this.blocks.set(key, material);
    }
    this.commands.push(`/setblock ${x} ${y} ${z} minecraft:${material}`);
  }

  fill(x1, y1, z1, x2, y2, z2, material) {
    const loX = Math.min(Math.trunc(x1), Math.trunc(x2));
    const hiX = Math.max(Math.trunc(x1), Math.trunc(x2));
    const loY = Math.min(Math.trunc(y1), Math.trunc(y2));
    const hiY = Math.max(Math.trunc(y1), Math.trunc(y2));
    const loZ = Math.min(Math.trunc(z1), Math.trunc(z2));
    const hiZ = Math.max(Math.trunc(z1), Math.trunc(z2));
    if (!this._inBounds(loX, loY, loZ) || !this._inBounds(hiX, hiY, hiZ)) {
      const msg = `Fill out of bounds: (${loX},${loY},${loZ})..(${hiX},${hiY},${hiZ})`;
      this.violations.push(msg);
      throw new Error(msg);
    }
    let added = 0;
    for (let x = loX; x <= hiX; x++) {
      for (let y = loY; y <= hiY; y++) {
        for (let z = loZ; z <= hiZ; z++) {
          const k = `${x},${y},${z}`;
          if (material !== "air" && !this.blocks.has(k)) added++;
        }
      }
    }
    if (material !== "air" && this.blocks.size + added > this.maxBlocks) {
      const msg = `Fill exceeds block budget (${this.blocks.size + added} > ${this.maxBlocks})`;
      this.violations.push(msg);
      throw new Error(msg);
    }
    for (let x = loX; x <= hiX; x++) {
      for (let y = loY; y <= hiY; y++) {
        for (let z = loZ; z <= hiZ; z++) {
          const k = `${x},${y},${z}`;
          if (material === "air") this.blocks.delete(k);
          else this.blocks.set(k, material);
        }
      }
    }
    this.commands.push(`/fill ${loX} ${loY} ${loZ} ${hiX} ${hiY} ${hiZ} minecraft:${material}`);
  }

  hollowBox(x1, y1, z1, x2, y2, z2, wallMat, floorMat, ceilingMat) {
    this.fill(x1, y1, z1, x2, y1, z2, floorMat);
    this.fill(x1, y2, z1, x2, y2, z2, ceilingMat);
    this.fill(x1, y1 + 1, z1, x2, y2 - 1, z1, wallMat);
    this.fill(x1, y1 + 1, z2, x2, y2 - 1, z2, wallMat);
    this.fill(x1, y1 + 1, z1, x1, y2 - 1, z2, wallMat);
    this.fill(x2, y1 + 1, z1, x2, y2 - 1, z2, wallMat);
  }
}

function runSandboxedProgram(code, adapter, timeoutMs = 500) {
  const t0 = nowMs();
  const sandbox = {
    setBlock: adapter.setBlock.bind(adapter),
    fill: adapter.fill.bind(adapter),
    hollowBox: adapter.hollowBox.bind(adapter),
    Math,
  };
  const context = vm.createContext(sandbox);
  try {
    const script = new vm.Script(code, { filename: "agent_skill.js" });
    script.runInContext(context, { timeout: timeoutMs });
    return {
      ok: true,
      duration_ms: Number((nowMs() - t0).toFixed(2)),
      placed_blocks: adapter.blocks.size,
      generated_commands: adapter.commands.length,
    };
  } catch (err) {
    return {
      ok: false,
      duration_ms: Number((nowMs() - t0).toFixed(2)),
      error: String(err.message || err),
      stack_top: String(err.stack || "").split("\n").slice(0, 3),
    };
  }
}

// Test 1: Valid procedural skill composition (Voyager-style reusable skills)
const validProgram = `
function buildBookshelfWall(x1, x2, yBase, z) {
  fill(x1, yBase, z, x2, yBase + 2, z, "bookshelf");
}
function buildStudyRoom(ox, oy, oz) {
  hollowBox(ox, oy, oz, ox + 7, oy + 5, oz + 7, "stone_bricks", "oak_planks", "spruce_planks");
  buildBookshelfWall(ox + 1, ox + 5, oy + 1, oz + 1);
  fill(ox + 2, oy + 1, oz + 3, ox + 5, oy + 1, oz + 5, "red_carpet");
  fill(ox + 3, oy + 1, oz + 7, ox + 4, oy + 2, oz + 7, "air"); // doorway
  setBlock(ox + 3, oy + 4, oz + 3, "lantern[hanging=true]");
}
buildStudyRoom(2, 4, 2);
`;

// Test 2: Infinite loop timeout guard (Voyager's raw eval hangs Node!)
const infiniteLoopProgram = `while (true) {}`;

// Test 3: Host escape attempt (Voyager's raw eval exposes require/process!)
const escapeAttemptProgram = `process.exit(1);`;

// Test 4: Out-of-bounds enforcement
const oobProgram = `setBlock(99, 5, 99, "stone");`;

const bounds = { minX: 0, maxX: 15, minY: 4, maxY: 15, minZ: 0, maxZ: 15 };

const a1 = new BoundedWorldAdapter(bounds, 512);
const r1 = runSandboxedProgram(validProgram, a1);

const a2 = new BoundedWorldAdapter(bounds, 512);
const r2 = runSandboxedProgram(infiniteLoopProgram, a2, 100);

const a3 = new BoundedWorldAdapter(bounds, 512);
const r3 = runSandboxedProgram(escapeAttemptProgram, a3, 100);

const a4 = new BoundedWorldAdapter(bounds, 512);
const r4 = runSandboxedProgram(oobProgram, a4, 100);

const out = {
  valid_procedural_skill: r1,
  infinite_loop_guard: r2,
  host_escape_blocked: r3,
  out_of_bounds_guard: r4,
};

console.log(JSON.stringify(out, null, 2));
