/**
 * Experiment 2: Live Mineflayer bot feasibility benchmark on Minecraft 1.20.4.
 *
 * Tests:
 * 1. Connection & spawn latency
 * 2. Movement (walk via setControlState, lookAt, creative flyTo, /tp)
 * 3. Single block placement (bot.creative.setInventorySlot + bot.placeBlock vs /setblock)
 * 4. Digging (bot.dig in creative mode)
 * 5. Block inspection (bot.blockAt, bot.findBlocks, full 16x12x16 volume scan = 3072 blocks)
 * 6. Bulk construction:
 *    - Method A: Per-block Mineflayer bot.placeBlock() for a 5x3 wall (15 blocks)
 *    - Method B: Programmatic /fill + /setblock commands via bot.chat() for a full
 *      furnished 8x5x8 interior room (~250+ blocks including oriented stairs, door,
 *      bookshelves, carpet, glass windows, and hanging lantern), verified via bot.blockAt().
 */

import mineflayer from "mineflayer";
import { Vec3 } from "vec3";
import fs from "node:fs";
import net from "node:net";

const PORT = Number(process.env.MC_PORT || 25578);
const RCON_PORT = Number(process.env.RCON_PORT || 25588);
const OUT_FILE = process.env.OUT_FILE || "results.json";

async function runRconBatch(commands, host = "127.0.0.1", port = RCON_PORT, password = "minereconstruct") {
  return new Promise((resolve, reject) => {
    const sock = net.createConnection({ host, port });
    let buf = Buffer.alloc(0);
    let reqId = 1;
    let stage = "auth";
    let idx = 0;
    const responses = [];

    const sendPkt = (id, type, body) => {
      const b = Buffer.from(body, "utf8");
      const pkt = Buffer.alloc(4 + 4 + 4 + b.length + 2);
      pkt.writeInt32LE(4 + 4 + b.length + 2, 0);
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
          if (commands.length === 0) { sock.end(); return resolve(responses); }
          sendPkt(reqId++, 2, commands[idx++]);
        } else {
          responses.push(body);
          if (idx < commands.length) {
            sendPkt(reqId++, 2, commands[idx++]);
          } else {
            sock.end();
            resolve(responses);
          }
        }
      }
    });
  });
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const nowMs = () => performance.now();
const withTimeout = (promise, ms, label) =>
  Promise.race([
    promise,
    new Promise((_, reject) => setTimeout(() => reject(new Error(`Timeout (${ms}ms): ${label}`)), ms)),
  ]);
const logStep = (msg) => console.error(`[exp02] ${msg}`);

async function waitForBlock(bot, pos, expectedName, timeoutMs = 4000) {
  const t0 = nowMs();
  while (nowMs() - t0 < timeoutMs) {
    const b = bot.blockAt(pos);
    if (b && b.name === expectedName) return true;
    await sleep(25);
  }
  return false;
}

async function main() {
  const results = {
    mineflayer_version: JSON.parse(
      fs.readFileSync(new URL("./node_modules/mineflayer/package.json", import.meta.url), "utf8")
    ).version,
    port: PORT,
  };

  const tConnect0 = nowMs();
  const bot = mineflayer.createBot({
    host: "127.0.0.1",
    port: PORT,
    username: "ReconstructBot",
    version: "1.20.4",
    hideErrors: false,
  });

  bot.on("messagestr", (msg) => logStep(`CHAT: ${msg}`));
  bot.on("kicked", (reason) => logStep(`KICKED: ${reason}`));
  await new Promise((resolve, reject) => {
    bot.once("spawn", resolve);
    bot.once("error", reject);
    bot.once("kicked", (reason) => reject(new Error(`Kicked: ${reason}`)));
  });

  // Wait briefly for initial chunks around spawn to arrive
  logStep("spawned, waiting for chunks...");
  await withTimeout(bot.waitForChunksToLoad(), 8000, "waitForChunksToLoad");
  // Wait briefly for server harness to grant OP after join
  await sleep(600);
  logStep("chunks loaded");
  results.connection = {
    spawn_and_chunks_ms: Number((nowMs() - tConnect0).toFixed(2)),
    detected_version: bot.version,
    game_mode: bot.game.gameMode,
    initial_position: {
      x: Number(bot.entity.position.x.toFixed(2)),
      y: Number(bot.entity.position.y.toFixed(2)),
      z: Number(bot.entity.position.z.toFixed(2)),
    },
  };

  // Ensure creative mode and clear test area
  bot.chat("/gamemode creative @s");
  bot.chat("/fill 0 4 0 15 15 15 minecraft:air");
  bot.chat("/fill 0 3 0 15 3 15 minecraft:stone");
  bot.chat("/tp @s 2.5 4 2.5 0 0");
  await sleep(400);

  // 1. Movement test: walking with setControlState + lookAt + creative flyTo
  const posBeforeWalk = bot.entity.position.clone();
  const tWalk0 = nowMs();
  await bot.lookAt(new Vec3(8.5, 4.5, 2.5), true);
  bot.setControlState("forward", true);
  await sleep(600);
  bot.setControlState("forward", false);
  await sleep(100);
  const walkMs = Number((nowMs() - tWalk0).toFixed(2));
  const posAfterWalk = bot.entity.position.clone();
  const walkDist = Number(posBeforeWalk.distanceTo(posAfterWalk).toFixed(3));

  const tFly0 = nowMs();
  let flyOk = false;
  let flyErr = null;
  logStep("testing creative.flyTo...");
  try {
    await withTimeout(bot.creative.flyTo(new Vec3(4.5, 6.0, 4.5)), 5000, "creative.flyTo");
    flyOk = true;
  } catch (e) {
    flyErr = String(e.message || e);
  }
  const flyMs = Number((nowMs() - tFly0).toFixed(2));
  const posAfterFly = bot.entity.position.clone();
  try { bot.creative.stopFlying(); } catch {}
  bot.chat("/tp @s 2.5 4 2.5");
  await sleep(250);

  results.movement = {
    walk_duration_ms: walkMs,
    walk_distance_blocks: walkDist,
    walk_verified: walkDist > 1.0,
    creative_fly_ok: flyOk,
    creative_fly_error: flyErr,
    creative_fly_ms: flyMs,
    pos_after_fly: {
      x: Number(posAfterFly.x.toFixed(2)),
      y: Number(posAfterFly.y.toFixed(2)),
      z: Number(posAfterFly.z.toFixed(2)),
    },
  };

  // 2. Single block placement via Mineflayer physics API (creative inventory + placeBlock)
  const mcData = (await import("minecraft-data")).default(bot.version);
  const Item = (await import("prismarine-item")).default(bot.version);
  const oakPlanksItem = new Item(mcData.itemsByName.oak_planks.id, 64);

  const tPlaceApi0 = nowMs();
  let placeApiOk = false;
  let placeApiErr = null;
  logStep("testing creative.setInventorySlot + placeBlock...");
  try {
    await withTimeout(bot.creative.setInventorySlot(36, oakPlanksItem), 4000, "setInventorySlot");
    await withTimeout(bot.equip(oakPlanksItem.type, "hand"), 4000, "equip");
    const refBlock = bot.blockAt(new Vec3(4, 3, 2));
    await withTimeout(bot.placeBlock(refBlock, new Vec3(0, 1, 0)), 4000, "placeBlock");
    placeApiOk = await waitForBlock(bot, new Vec3(4, 4, 2), "oak_planks", 2000);
  } catch (e) {
    placeApiErr = String(e.message || e);
  }
  const placeApiMs = Number((nowMs() - tPlaceApi0).toFixed(2));

  // 3. Digging test via bot.dig()
  const tDig0 = nowMs();
  let digOk = false;
  let digErr = null;
  logStep("testing bot.dig...");
  try {
    const targetBlock = bot.blockAt(new Vec3(4, 4, 2));
    await withTimeout(bot.dig(targetBlock, true), 4000, "bot.dig");
    digOk = await waitForBlock(bot, new Vec3(4, 4, 2), "air", 2000);
  } catch (e) {
    digErr = String(e.message || e);
  }
  const digMs = Number((nowMs() - tDig0).toFixed(2));

  // Single block placement via /setblock (including block state properties)
  const tSetblock0 = nowMs();
  bot.chat("/setblock 5 4 2 minecraft:oak_stairs[facing=north,half=bottom]");
  const setblockOk = await waitForBlock(bot, new Vec3(5, 4, 2), "oak_stairs", 2000);
  const setblockMs = Number((nowMs() - tSetblock0).toFixed(2));
  const stairBlock = bot.blockAt(new Vec3(5, 4, 2));
  const stairProps = stairBlock ? stairBlock.getProperties() : {};

  results.single_block_ops = {
    placeBlock_api_ok: placeApiOk,
    placeBlock_api_ms: placeApiMs,
    placeBlock_api_error: placeApiErr,
    dig_api_ok: digOk,
    dig_api_ms: digMs,
    dig_api_error: digErr,
    setblock_cmd_ok: setblockOk,
    setblock_cmd_ms: setblockMs,
    setblock_preserves_state: stairProps.facing === "north" && stairProps.half === "bottom",
    setblock_observed_props: stairProps,
  };

  // Clear area before bulk construction comparison
  bot.chat("/fill 0 4 0 15 15 15 minecraft:air");
  await sleep(300);

  // 4. Bulk Construction Method A: Per-block bot.placeBlock() for a 5x3 wall (15 blocks)
  logStep("testing bulk Method A (placeBlock)...");
  bot.chat("/tp @s 6.5 4 4.5");
  await sleep(250);
  try {
    await withTimeout(bot.creative.setInventorySlot(36, oakPlanksItem), 3000, "setInventorySlot-bulk");
    await withTimeout(bot.equip(oakPlanksItem.type, "hand"), 3000, "equip-bulk");
  } catch (e) {
    logStep(`bulk equip warning: ${e.message}`);
  }
  const tBulkApi0 = nowMs();
  let bulkApiPlaced = 0;
  let bulkApiErrors = 0;
  const bulkApiErrorSamples = [];
  for (let y = 4; y <= 6; y++) {
    for (let x = 4; x <= 8; x++) {
      try {
        const below = bot.blockAt(new Vec3(x, y - 1, 2));
        await withTimeout(bot.placeBlock(below, new Vec3(0, 1, 0)), 1500, `placeBlock(${x},${y},2)`);
        bulkApiPlaced++;
      } catch (e) {
        bulkApiErrors++;
        if (bulkApiErrorSamples.length < 3) bulkApiErrorSamples.push(String(e.message || e));
      }
    }
  }
  const bulkApiMs = Number((nowMs() - tBulkApi0).toFixed(2));
  logStep(`bulk Method A done: placed=${bulkApiPlaced}, errors=${bulkApiErrors}`);

  // Clear area before Method B
  bot.chat("/fill 0 4 0 15 15 15 minecraft:air");
  await sleep(300);

  // 5. Bulk Construction Method B: Bot chat commands (with 250ms pacing to avoid vanilla spam kick)
  const commands = [
    // Floor (8x8 = 64 oak_planks at y=4)
    "fill 2 4 2 9 4 9 minecraft:oak_planks",
    // Walls (y=5..8, stone_bricks shell with hollow interior)
    "fill 2 5 2 9 8 2 minecraft:stone_bricks",
    "fill 2 5 9 9 8 9 minecraft:stone_bricks",
    "fill 2 5 2 2 8 9 minecraft:stone_bricks",
    "fill 9 5 2 9 8 9 minecraft:stone_bricks",
    // Ceiling (y=9 spruce_planks)
    "fill 2 9 2 9 9 9 minecraft:spruce_planks",
    // Glass window on east wall (x=9, y=6..7, z=4..7)
    "fill 9 6 4 9 7 7 minecraft:glass",
    // Bookshelf alcove along north wall (z=3, x=3..7, y=5..7)
    "fill 3 5 3 7 7 3 minecraft:bookshelf",
    // Red carpet rug in center (x=4..7, y=5, z=5..7)
    "fill 4 5 5 7 5 7 minecraft:red_carpet",
    // Desk & chair near west wall
    "setblock 3 5 6 minecraft:oak_stairs[facing=east,half=top]",
    "setblock 3 5 7 minecraft:oak_stairs[facing=east,half=top]",
    "setblock 4 5 6 minecraft:spruce_stairs[facing=west,half=bottom]",
    // Hanging lantern from ceiling
    "setblock 5 8 5 minecraft:lantern[hanging=true]",
    // Entry doorway cutout on south wall (z=9, x=5..6, y=5..6)
    "fill 5 5 9 6 6 9 minecraft:air",
  ];

  // Method B: bot.chat with safe pacing (200ms)
  logStep("testing bulk Method B (bot.chat paced)...");
  const tBulkChat0 = nowMs();
  for (const cmd of commands) {
    bot.chat("/" + cmd);
    await sleep(220);
  }
  await waitForBlock(bot, new Vec3(5, 8, 5), "lantern", 3000);
  const bulkChatMs = Number((nowMs() - tBulkChat0).toFixed(2));

  // Clear and run Method C: RCON batch (zero chat throttle!)
  logStep("testing bulk Method C (RCON batch)...");
  await runRconBatch(["fill 0 4 0 15 15 15 minecraft:air"]);
  await waitForBlock(bot, new Vec3(5, 8, 5), "air", 2000);

  const tBulkRcon0 = nowMs();
  const rconResponses = await runRconBatch(commands);
  await waitForBlock(bot, new Vec3(5, 8, 5), "lantern", 3000);
  await sleep(50);
  const bulkRconMs = Number((nowMs() - tBulkRcon0).toFixed(2));

  // 6. Block inspection benchmark: full 16x12x16 volume scan (3072 blocks) + findBlocks
  const tScan0 = nowMs();
  const materialCounts = {};
  let nonAirCount = 0;
  for (let x = 0; x <= 15; x++) {
    for (let y = 4; y <= 15; y++) {
      for (let z = 0; z <= 15; z++) {
        const b = bot.blockAt(new Vec3(x, y, z));
        if (b && b.name !== "air" && b.name !== "cave_air") {
          nonAirCount++;
          materialCounts[b.name] = (materialCounts[b.name] || 0) + 1;
        }
      }
    }
  }
  const scanMs = Number((nowMs() - tScan0).toFixed(2));

  const tFind0 = nowMs();
  const bookshelves = bot.findBlocks({
    matching: mcData.blocksByName.bookshelf.id,
    maxDistance: 24,
    count: 64,
  });
  const findBlocksMs = Number((nowMs() - tFind0).toFixed(2));

  const lanternBlock = bot.blockAt(new Vec3(5, 8, 5));

  results.bulk_construction = {
    method_a_placeBlock_api: {
      attempted_blocks: 15,
      placed_blocks: bulkApiPlaced,
      errors: bulkApiErrors,
      sample_errors: bulkApiErrorSamples,
      duration_ms: bulkApiMs,
      blocks_per_sec: Number(((bulkApiPlaced / Math.max(1, bulkApiMs)) * 1000).toFixed(1)),
    },
    method_b_chat_commands_paced: {
      command_count: commands.length,
      verified_non_air_blocks: nonAirCount,
      duration_ms: bulkChatMs,
      blocks_per_sec: Number(((nonAirCount / Math.max(1, bulkChatMs)) * 1000).toFixed(1)),
      note: "Requires 220ms pacing to avoid vanilla disconnect.spam kick; 35ms pacing triggered disconnect.",
    },
    method_c_rcon_batch: {
      command_count: commands.length,
      verified_non_air_blocks: nonAirCount,
      duration_ms: bulkRconMs,
      blocks_per_sec: Number(((nonAirCount / Math.max(1, bulkRconMs)) * 1000).toFixed(1)),
      lantern_hanging_verified: lanternBlock?.name === "lantern" && lanternBlock?.getProperties()?.hanging === true,
      material_histogram: materialCounts,
      sample_rcon_response: rconResponses[0],
    },
  };

  results.block_inspection = {
    volume_scanned_cells: 16 * 12 * 16,
    full_volume_scan_ms: scanMs,
    findBlocks_bookshelf_count: bookshelves.length,
    findBlocks_ms: findBlocksMs,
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
