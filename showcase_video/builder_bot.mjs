#!/usr/bin/env node
import { createRequire } from "module";
import readline from "readline";
import path from "path";
import { fileURLToPath } from "url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const reqPath = path.resolve(__dirname, "../experiments/02_mineflayer/package.json");
const require = createRequire(reqPath);
const mineflayer = require("mineflayer");
const { Vec3 } = require("vec3");
const { Physics, PlayerState } = require("prismarine-physics");

const port = parseInt(process.argv[2] || "25565", 10);
const username = process.argv[3] || "Builder";

const bot = mineflayer.createBot({
  host: "127.0.0.1",
  port,
  username,
  version: "1.20.4",
  auth: "offline",
});

bot.once("spawn", () => {
  if (process.argv.includes("--pose-only")) bot.physicsEnabled = false;
  console.log("READY");
});

bot.on("error", (err) => {
  console.error("BOT_ERROR:", err.message);
});

bot.on("kicked", (reason) => {
  console.error("BOT_KICKED:", reason);
});

const rl = readline.createInterface({ input: process.stdin, terminal: false });
rl.on("line", async (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  try {
    const msg = JSON.parse(trimmed);
    if (msg.cmd === "look_and_swing") {
      await bot.lookAt(new Vec3(msg.x, msg.y, msg.z), true);
      bot.swingArm("right");
    } else if (msg.cmd === "look") {
      await bot.lookAt(new Vec3(msg.x, msg.y, msg.z), true);
    } else if (msg.cmd === "swing") {
      bot.swingArm("right");
    } else if (msg.cmd === "walk_frame") {
      const world = { getBlock: pos => bot.blockAt(pos, false) };
      if (msg.advance) {
        const forward = bot.entity.position.z > msg.stopZ;
        const physics = Physics(bot.registry, world);
        const controls = { forward, back: false, left: false, right: false };
        const state = physics.simulatePlayer(new PlayerState(bot, controls), world);
        state.apply(bot);
      }
      console.log(JSON.stringify(bot.entity.position));
    } else if (msg.cmd === "quit") {
      bot.quit();
      process.exit(0);
    }
  } catch (e) {
    // ignore malformed lines
  }
});
