/**
 * Experiment 5: Navigability verification — Mineflayer Pathfinder + Voxel Movement Graph BFS.
 *
 * Scene layout (X: 0..14, Y: 4..9, Z: 0..8):
 * - Room A (Entry Hall, floor y=4, interior y=5..8): x=1..5, z=1..7, spawn=(3,5,4)
 * - Open doorway A->B at x=6, z=4 (y=5..6) leading onto a 1-block step-up into Room B
 * - Room B (Raised Study, floor y=5, interior y=6..8): x=7..10, z=1..7 (with desk/bookshelf obstacles)
 * - Separating wall at x=11 with a 1-block-high crawl slit (y=5 air, y=6..8 solid) -> player (1.8m) CANNOT pass!
 * - Room C (Inaccessible Sealed Vault, floor y=4, interior y=5..8): x=12..14, z=1..7
 */

import mineflayer from "mineflayer";
import pathfinderPkg from "mineflayer-pathfinder";
import { Vec3 } from "vec3";
import fs from "node:fs";
import net from "node:net";

const { pathfinder, Movements, goals } = pathfinderPkg;

const MC_PORT = Number(process.env.MC_PORT || 25580);
const RCON_PORT = Number(process.env.RCON_PORT || 25590);
const OUT_FILE = process.env.OUT_FILE || "results.json";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nowMs = () => performance.now();

function runRconBatch(commands, host = "127.0.0.1", port = RCON_PORT, password = "minereconstruct") {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ host, port });
    let buf = Buffer.alloc(0);
    let reqId = 1;
    let stage = "auth";
    let idx = 0;
    const responses = [];
    const sendPkt = (id, type, body) => {
      const b = Buffer.from(body, "utf8");
      const pkt = Buffer.alloc(14 + b.length);
      pkt.writeInt32LE(10 + b.length, 0);
      pkt.writeInt32LE(id, 4);
      pkt.writeInt32LE(type, 8);
      b.copy(pkt, 12);
      pkt.writeInt16LE(0, 12 + b.length);
      sock.write(pkt);
    };
    sock.on("connect", () => sendPkt(reqId++, 3, password));
    sock.on("error", reject);
    sock.on("data", (chunk) => {
      buf = Buffer.concat([buf, chunk]);
      while (buf.length >= 4) {
        const len = buf.readInt32LE(0);
        if (buf.length < 4 + len) break;
        const id = buf.readInt32LE(4);
        const body = buf.subarray(12, 4 + len - 2).toString("utf8");
        buf = buf.subarray(4 + len);
        if (stage === "auth") {
          if (id === -1) { sock.destroy(); return reject(new Error("RCON auth failed")); }
          stage = "cmd";
          sendPkt(reqId++, 2, commands[idx++]);
        } else {
          responses.push(body);
          if (idx < commands.length) sendPkt(reqId++, 2, commands[idx++]);
          else { sock.end(); resolve(responses); }
        }
      }
    });
  });
}

const PASSABLE_NON_AIR = new Set([
  "air",
  "cave_air",
  "void_air",
  "red_carpet",
  "blue_carpet",
  "white_carpet",
  "torch",
  "wall_torch",
  "lantern",
]);

function isPassable(block) {
  if (!block) return false;
  if (PASSABLE_NON_AIR.has(block.name)) return true;
  if (block.boundingBox === "empty") return true;
  return false;
}

function isSolidSupport(block) {
  if (!block) return false;
  if (isPassable(block)) return false;
  return block.boundingBox === "block" || block.name.endsWith("_stairs") || block.name.endsWith("_slab");
}

function buildMovementGraphAndBFS(bot, bounds, spawn) {
  const t0 = nowMs();
  const { minX, maxX, minY, maxY, minZ, maxZ } = bounds;

  // 1. Extract voxel snapshot from Mineflayer synced chunks
  const grid = new Map();
  const key = (x, y, z) => `${x},${y},${z}`;
  for (let x = minX; x <= maxX; x++) {
    for (let y = minY; y <= maxY; y++) {
      for (let z = minZ; z <= maxZ; z++) {
        grid.set(key(x, y, z), bot.blockAt(new Vec3(x, y, z)));
      }
    }
  }
  const getB = (x, y, z) => grid.get(key(x, y, z));

  // 2. Identify all valid standing cells inside the interior (strictly inside outer perimeter walls)
  const standable = new Set();
  const interiorBounds = {
    minX: minX + 1,
    maxX: maxX - 1,
    minY: minY + 1,
    maxY: maxY - 2,
    minZ: minZ + 1,
    maxZ: maxZ - 1,
  };

  for (let x = interiorBounds.minX; x <= interiorBounds.maxX; x++) {
    for (let y = interiorBounds.minY; y <= interiorBounds.maxY; y++) {
      for (let z = interiorBounds.minZ; z <= interiorBounds.maxZ; z++) {
        const below = getB(x, y - 1, z);
        const feet = getB(x, y, z);
        const head = getB(x, y + 1, z);
        if (isSolidSupport(below) && isPassable(feet) && isPassable(head)) {
          standable.add(key(x, y, z));
        }
      }
    }
  }

  // 3. Movement edge generator (cardinal + step-up +1 + safe drop -1/-2 + corner-safe diagonal)
  const CARDINALS = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
  ];
  const DIAGONALS = [
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1],
  ];

  function neighbors(x, y, z) {
    const out = [];
    for (const [dx, dz] of CARDINALS) {
      const nx = x + dx;
      const nz = z + dz;
      // Same level
      if (standable.has(key(nx, y, nz))) {
        out.push([nx, y, nz]);
      }
      // Step-up (+1): needs headroom above current cell (y+2) AND destination (y+1, y+2)
      if (standable.has(key(nx, y + 1, nz)) && isPassable(getB(x, y + 2, z))) {
        out.push([nx, y + 1, nz]);
      }
      // Step-down (-1 or -2): needs passable air at (nx, y, nz) and (nx, y+1, nz)
      for (const dy of [-1, -2]) {
        if (
          standable.has(key(nx, y + dy, nz)) &&
          isPassable(getB(nx, y, nz)) &&
          isPassable(getB(nx, y + 1, nz))
        ) {
          out.push([nx, y + dy, nz]);
        }
      }
    }
    // Corner-safe horizontal diagonals (both flanking cardinal cells must have feet+head clearance)
    for (const [dx, dz] of DIAGONALS) {
      const nx = x + dx;
      const nz = z + dz;
      if (
        standable.has(key(nx, y, nz)) &&
        isPassable(getB(x + dx, y, z)) &&
        isPassable(getB(x + dx, y + 1, z)) &&
        isPassable(getB(x, y, z + dz)) &&
        isPassable(getB(x, y + 1, z + dz))
      ) {
        out.push([nx, y, nz]);
      }
    }
    return out;
  }

  // 4. BFS from spawn
  const spawnKey = key(spawn.x, spawn.y, spawn.z);
  const reachable = new Set();
  const dist = new Map();
  if (standable.has(spawnKey)) {
    const q = [[spawn.x, spawn.y, spawn.z]];
    reachable.add(spawnKey);
    dist.set(spawnKey, 0);
    while (q.length > 0) {
      const [cx, cy, cz] = q.shift();
      const d = dist.get(key(cx, cy, cz));
      for (const [nx, ny, nz] of neighbors(cx, cy, cz)) {
        const nk = key(nx, ny, nz);
        if (!reachable.has(nk)) {
          reachable.add(nk);
          dist.set(nk, d + 1);
          q.push([nx, ny, nz]);
        }
      }
    }
  }

  // 5. Find disconnected / inaccessible interior components
  const visitedUnreachable = new Set();
  const inaccessibleComponents = [];
  for (const cellKey of standable) {
    if (reachable.has(cellKey) || visitedUnreachable.has(cellKey)) continue;
    const [sx, sy, sz] = cellKey.split(",").map(Number);
    const comp = [];
    const q = [[sx, sy, sz]];
    visitedUnreachable.add(cellKey);
    while (q.length > 0) {
      const [cx, cy, cz] = q.shift();
      comp.push([cx, cy, cz]);
      for (const [nx, ny, nz] of neighbors(cx, cy, cz)) {
        const nk = key(nx, ny, nz);
        if (!reachable.has(nk) && !visitedUnreachable.has(nk)) {
          visitedUnreachable.add(nk);
          q.push([nx, ny, nz]);
        }
      }
    }
    const xs = comp.map((c) => c[0]);
    const ys = comp.map((c) => c[1]);
    const zs = comp.map((c) => c[2]);
    inaccessibleComponents.push({
      cell_count: comp.length,
      bbox: {
        min: [Math.min(...xs), Math.min(...ys), Math.min(...zs)],
        max: [Math.max(...xs), Math.max(...ys), Math.max(...zs)],
      },
    });
  }

  const elapsedMs = Number((nowMs() - t0).toFixed(2));

  // Build 2D top-down ASCII map collapsing Y
  const asciiRows = [];
  for (let z = minZ; z <= maxZ; z++) {
    let row = "";
    for (let x = minX; x <= maxX; x++) {
      let ch = "#";
      for (let y = minY; y <= maxY; y++) {
        const k = key(x, y, z);
        if (k === spawnKey) { ch = "S"; break; }
        if (reachable.has(k)) { ch = y === 6 ? "+" : "."; break; }
        if (standable.has(k)) { ch = "X"; break; }
      }
      row += ch;
    }
    asciiRows.push(row);
  }

  return {
    compute_ms: elapsedMs,
    spawn_standable: standable.has(spawnKey),
    total_standable_interior_cells: standable.size,
    reachable_cells: reachable.size,
    unreachable_cells: standable.size - reachable.size,
    reachable_coverage_ratio: Number((reachable.size / Math.max(1, standable.size)).toFixed(4)),
    inaccessible_components: inaccessibleComponents,
    max_bfs_distance_steps: dist.size ? Math.max(...dist.values()) : 0,
    ascii_map_legend: "S=spawn, .=reachable(y=5), +=reachable_raised(y=6), X=unreachable_interior, #=wall/obstacle",
    ascii_map: asciiRows,
  };
}

async function main() {
  // Build 3-room test interior (X:0..15, Y:4..9, Z:0..8)
  const buildCommands = [
    "fill 0 4 0 16 12 10 minecraft:air",
    "fill 0 3 0 16 3 10 minecraft:stone",
    // Outer shell (X:0..15, Z:0..8, floor y=4, walls y=5..8, ceiling y=9)
    "fill 0 4 0 15 4 8 minecraft:oak_planks",
    "fill 0 5 0 15 8 0 minecraft:stone_bricks",
    "fill 0 5 8 15 8 8 minecraft:stone_bricks",
    "fill 0 5 0 0 8 8 minecraft:stone_bricks",
    "fill 15 5 0 15 8 8 minecraft:stone_bricks",
    "fill 0 9 0 15 9 8 minecraft:spruce_planks",
    // Dividing wall between Room A (x=1..5) and Room B (x=7..10) at x=6
    "fill 6 5 1 6 8 7 minecraft:stone_bricks",
    // Open doorway A -> B at x=6, z=4, y=5..7 (tall enough to jump onto y=5 floor of Room B!)
    "fill 6 5 4 6 7 4 minecraft:air",
    // Room B raised floor at y=5 (1-block step-up from Room A's y=4 floor!)
    "fill 7 5 1 10 5 7 minecraft:oak_planks",
    // Furniture obstacles inside Room A (carpet is passable!) and Room B (bookshelves solid!)
    "fill 2 5 2 4 5 3 minecraft:red_carpet",
    "fill 9 6 1 10 7 2 minecraft:bookshelf",
    // Dividing wall between Room B (x=7..10) and Room C (x=12..14) at x=11
    "fill 11 5 1 11 8 7 minecraft:stone_bricks",
    // 1-block-tall crawl slit at x=11, y=6, z=4 (player height = 1.8 blocks -> MUST NOT pass!)
    "setblock 11 6 4 minecraft:air",
  ];
  await runRconBatch(buildCommands);

  const bot = mineflayer.createBot({
    host: "127.0.0.1",
    port: MC_PORT,
    username: "NavBot",
    version: "1.20.4",
  });
  bot.loadPlugin(pathfinder);

  await new Promise((resolve, reject) => {
    bot.once("spawn", resolve);
    bot.once("error", reject);
  });
  await bot.waitForChunksToLoad();
  await runRconBatch(["gamemode survival NavBot", "tp NavBot 3.5 5 4.5"]);
  await sleep(400);

  const mcData = (await import("minecraft-data")).default(bot.version);
  const movements = new Movements(bot, mcData);
  movements.canDig = false;
  movements.allow1by1towers = false;
  movements.scafoldingBlocks = [];
  movements.allowParkour = false;
  bot.pathfinder.setMovements(movements);

  // Test 1: Pathfinder Room A -> Room B (accessible across doorway + 1-block step-up)
  const targetB = new goals.GoalBlock(8, 6, 4);
  const tPlanB0 = nowMs();
  const planB = bot.pathfinder.getPathTo(movements, targetB, 2000);
  const planBMs = Number((nowMs() - tPlanB0).toFixed(2));

  const tWalkB0 = nowMs();
  let walkBOk = false;
  let walkBErr = null;
  try {
    await bot.pathfinder.goto(targetB);
    walkBOk = true;
  } catch (e) {
    walkBErr = String(e.message || e);
  }
  const walkBMs = Number((nowMs() - tWalkB0).toFixed(2));
  const posAfterB = bot.entity.position.clone();

  // Reset bot to spawn before Room C test
  await runRconBatch(["tp NavBot 3.5 5 4.5"]);
  await sleep(250);

  // Test 2: Pathfinder Room A -> Room C (inaccessible sealed room behind 1-block crawl slit)
  const targetC = new goals.GoalBlock(13, 5, 4);
  const tPlanC0 = nowMs();
  const planC = bot.pathfinder.getPathTo(movements, targetC, 2000);
  const planCMs = Number((nowMs() - tPlanC0).toFixed(2));

  // Test 3: Deterministic Voxel Movement Graph + BFS Reachability
  const bfsResult = buildMovementGraphAndBFS(
    bot,
    { minX: 0, maxX: 15, minY: 4, maxY: 9, minZ: 0, maxZ: 8 },
    { x: 3, y: 5, z: 4 }
  );

  const results = {
    scene_description: "3-room interior: Room A (entry, y=5), Room B (raised +1 step via doorway, y=6), Room C (inaccessible vault behind 1-block-tall slit, y=5)",
    mineflayer_pathfinder: {
      room_a_to_b_accessible: {
        plan_status: planB.status,
        plan_path_nodes: planB.path.length,
        plan_ms: planBMs,
        physical_walk_ok: walkBOk,
        physical_walk_error: walkBErr,
        physical_walk_ms: walkBMs,
        final_pos: {
          x: Number(posAfterB.x.toFixed(2)),
          y: Number(posAfterB.y.toFixed(2)),
          z: Number(posAfterB.z.toFixed(2)),
        },
      },
      room_a_to_c_inaccessible: {
        plan_status: planC.status,
        plan_path_nodes: planC.path.length,
        plan_ms: planCMs,
        correctly_detected_unreachable: planC.status === "noPath",
      },
    },
    voxel_graph_bfs: bfsResult,
  };

  fs.writeFileSync(OUT_FILE, JSON.stringify(results, null, 2) + "\n");
  console.log(JSON.stringify(results, null, 2));
  bot.quit();
  setTimeout(() => process.exit(0), 200);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
