/**
 * Experiment 4B: Automated headless multi-view rendering with Prismarine Viewer.
 *
 * 1. Verifies whether native `prismarine-viewer/lib/headless` is available without
 *    native C++ `node-canvas-webgl` compilation.
 * 2. Launches `mineflayerViewer(bot, { port, firstPerson: true })` against the live
 *    Minecraft 1.20.4 server containing the exact same 8x6x8 study room at (2,4,2)..(9,9,9),
 *    then captures 5 perspectives via Playwright headless Chrome.
 */

import mineflayer from "mineflayer";
import { createRequire } from "node:module";
import { Vec3 } from "vec3";
import fs from "node:fs";
import path from "node:path";
import net from "node:net";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const require = createRequire(import.meta.url);
const { mineflayer: mineflayerViewer } = require("prismarine-viewer");

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const MC_PORT = Number(process.env.MC_PORT || 25579);
const RCON_PORT = Number(process.env.RCON_PORT || 25589);
const VIEWER_PORT = Number(process.env.VIEWER_PORT || 3009);
const OUT_DIR = path.join(__dirname, "renders", "prismarine");
fs.mkdirSync(OUT_DIR, { recursive: true });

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

function checkNativeHeadlessAvailability() {
  try {
    require.resolve("node-canvas-webgl/lib");
    return { available: true, note: "node-canvas-webgl installed" };
  } catch (e) {
    return {
      available: false,
      error: "node-canvas-webgl (native headless-gl + node-canvas) is not installed by default with prismarine-viewer; requires native C++/OpenGL/Cairo toolchain compilation.",
    };
  }
}

async function main() {
  const nativeHeadless = checkNativeHeadlessAvailability();

  // Build exact same 8x6x8 study room at world origin (2, 4, 2) -> (9, 9, 9)
  const buildCommands = [
    "fill 0 4 0 15 15 15 minecraft:air",
    "fill 0 3 0 15 3 15 minecraft:stone",
    "fill 2 4 2 9 4 9 minecraft:oak_planks",
    "fill 2 5 2 9 8 2 minecraft:stone_bricks",
    "fill 2 5 9 9 8 9 minecraft:stone_bricks",
    "fill 2 5 2 2 8 9 minecraft:stone_bricks",
    "fill 9 5 2 9 8 9 minecraft:stone_bricks",
    "fill 2 9 2 9 9 9 minecraft:spruce_planks",
    "fill 9 6 4 9 7 7 minecraft:glass",
    "fill 3 5 3 7 7 3 minecraft:bookshelf",
    "fill 4 5 5 7 5 7 minecraft:red_carpet",
    "setblock 3 5 6 minecraft:oak_stairs[facing=east,half=top]",
    "setblock 3 5 7 minecraft:oak_stairs[facing=east,half=top]",
    "setblock 4 5 6 minecraft:spruce_stairs[facing=west,half=bottom]",
    "setblock 8 5 3 minecraft:crafting_table",
    "setblock 5 8 5 minecraft:lantern[hanging=true]",
    "fill 5 5 9 6 6 9 minecraft:air",
  ];
  await runRconBatch(buildCommands);

  const bot = mineflayer.createBot({
    host: "127.0.0.1",
    port: MC_PORT,
    username: "ViewerBot",
    version: "1.20.4",
  });

  await new Promise((resolve, reject) => {
    bot.once("spawn", resolve);
    bot.once("error", reject);
  });
  await bot.waitForChunksToLoad();
  await runRconBatch(["gamemode spectator ViewerBot", "tp ViewerBot 6.0 5.5 8.2"]);
  await sleep(300);

  const tViewer0 = nowMs();
  mineflayerViewer(bot, { port: VIEWER_PORT, firstPerson: true, viewDistance: 4 });
  const viewerStartMs = Number((nowMs() - tViewer0).toFixed(2));

  const tBrowser0 = nowMs();
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
  });
  const browserLaunchMs = Number((nowMs() - tBrowser0).toFixed(2));
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const pageErrors = [];
  page.on("pageerror", (e) => pageErrors.push(String(e)));

  const tPage0 = nowMs();
  await page.goto(`http://127.0.0.1:${VIEWER_PORT}`, { waitUntil: "networkidle" });
  // Wait for Prismarine Viewer WebGL canvas & chunk meshes to arrive over socket.io
  await page.waitForSelector("canvas", { timeout: 10000 });
  await page.waitForTimeout(2000);
  const firstFrameReadyMs = Number((nowMs() - tPage0).toFixed(2));

  // World origin offset is (+2, +4, +2); spectator eye height is +1.62 above feet
  // Note: Minecraft /tp yaw: 0=South(+Z), 180=North(-Z), -90=East(+X), 90=West(-X); pitch: +down, -up
  const views = [
    {
      name: "01_reference_interior",
      tp: "tp ViewerBot 6.0 5.0 8.2 175 10",
    },
    {
      name: "02_cardinal_east",
      tp: "tp ViewerBot 3.6 5.0 6.0 -90 5",
    },
    {
      name: "03_diagonal_interior",
      tp: "tp ViewerBot 3.5 5.6 8.2 -135 20",
    },
    {
      name: "04_top_down_cutaway",
      preRcon: ["fill 2 9 2 9 9 9 minecraft:air"],
      tp: "tp ViewerBot 6.0 15.0 6.2 180 88",
      postRcon: ["fill 2 9 2 9 9 9 minecraft:spruce_planks", "setblock 5 8 5 minecraft:lantern[hanging=true]"],
    },
    {
      name: "05_random_ne_corner",
      tp: "tp ViewerBot 8.2 5.2 3.8 48 18",
    },
  ];

  const captures = [];
  for (const v of views) {
    const tCap0 = nowMs();
    if (v.preRcon) {
      await runRconBatch(v.preRcon);
      await sleep(300);
    }
    await runRconBatch([v.tp]);
    // Give server -> Mineflayer -> socket.io -> Three.js time to sync camera pose
    await sleep(450);
    const fileName = `prismarine_${v.name}.png`;
    const filePath = path.join(OUT_DIR, fileName);
    await page.screenshot({ path: filePath, type: "png" });
    const capMs = Number((nowMs() - tCap0).toFixed(2));
    if (v.postRcon) {
      await runRconBatch(v.postRcon);
      await sleep(200);
    }
    captures.push({
      view: v.name,
      file: path.relative(__dirname, filePath),
      bytes: fs.statSync(filePath).size,
      capture_ms: capMs,
    });
  }

  const out = {
    renderer: "prismarine-viewer",
    version: JSON.parse(
      fs.readFileSync(path.join(__dirname, "node_modules/prismarine-viewer/package.json"), "utf8")
    ).version,
    license: "MIT",
    native_headless_check: nativeHeadless,
    viewer_start_ms: viewerStartMs,
    browser_launch_ms: browserLaunchMs,
    first_frame_ready_ms: firstFrameReadyMs,
    captures,
    errors: pageErrors,
  };

  fs.writeFileSync(path.join(__dirname, "prismarine_results.json"), JSON.stringify(out, null, 2) + "\n");
  console.log(JSON.stringify(out, null, 2));

  await browser.close();
  try { bot.viewer.close(); } catch {}
  bot.quit();
  setTimeout(() => process.exit(0), 250);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
