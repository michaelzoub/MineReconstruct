/**
 * Automated Evaluation Mode headless renderer (and ModernArch native-support probe).
 *
 * Usage:
 *   node eval_renderer.mjs --config <json_path>
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXP04_DIR = [
  path.resolve(__dirname, "..", "..", "experiments", "04_rendering"),
  path.resolve(__dirname, "..", "experiments", "04_rendering"),
].find((p) => fs.existsSync(path.join(p, "package.json"))) ||
  path.resolve(__dirname, "..", "..", "experiments", "04_rendering");
const require = createRequire(path.join(EXP04_DIR, "package.json"));
const { chromium } = require("playwright-core");

const CHROME_CANDIDATES = [
  process.env.CHROME_PATH,
  "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].filter(Boolean);

const CHROME_PATH = CHROME_CANDIDATES.find((p) => fs.existsSync(p));
if (!CHROME_PATH) {
  throw new Error("Could not find Chrome/Chromium binary. Set CHROME_PATH.");
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".hdr": "application/octet-stream",
  ".schem": "application/octet-stream",
  ".json": "application/json",
  ".png": "image/png",
};

function startServer(mounts) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      let filePath = null;
      for (const [prefix, dir] of mounts) {
        if (urlPath === prefix || urlPath.startsWith(prefix + "/")) {
          const rel = urlPath.slice(prefix.length).replace(/^\/+/, "");
          const safe = path.normalize(rel).replace(/^(\.\.(\/|\\|$))+/, "");
          filePath = path.join(dir, safe);
          break;
        }
      }
      if (!filePath && urlPath === "/") {
        filePath = path.join(__dirname, "eval_harness.html");
      }
      if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath);
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
      });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port }));
  });
}

async function renderBatch(browser, port, { schemUrl, schemId, overlayPackUrl, width, height, enableSSAO, shots, outDir }) {
  const page = await browser.newPage({ viewport: { width, height } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });

  page.on("requestfailed", (req) => errors.push(`Request failed: ${req.url()} (${req.failure()?.errorText})`));
  page.on("response", (res) => {
    if (res.status() >= 400) errors.push(`HTTP ${res.status()}: ${res.url()}`);
  });
  try {
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: "load" });
    await page.waitForFunction(() => typeof window.initEvalRenderer === "function", undefined, { timeout: 15000 });
  } catch (error) {
    throw new Error(`Renderer page did not initialize: ${error.message}\n${errors.slice(0, 12).join("\n")}`);
  }

  const t0 = performance.now();
  const initInfo = await page.evaluate(
    (opts) => window.initEvalRenderer(opts),
    { schemUrl, schemId, overlayPackUrl, width, height, enableSSAO }
  );
  const initMs = Number((performance.now() - t0).toFixed(2));
  await page.waitForTimeout(500);

  const captures = [];
  for (const shot of shots) {
    const tCap = performance.now();
    const b64 = await page.evaluate(
      (opts) => window.captureShot(opts),
      { ...shot, width, height }
    );
    const capMs = Number((performance.now() - tCap).toFixed(2));
    const filePath = path.join(outDir, `${shot.name}.png`);
    const buf = Buffer.from(b64, "base64");
    fs.writeFileSync(filePath, buf);
    captures.push({ name: shot.name, file: filePath, bytes: buf.length, capture_ms: capMs });
  }
  const pageErrors = await page.evaluate(() => window.__errors || []);
  await page.close();
  return { init_ms: initMs, init_info: initInfo, captures, errors: [...errors, ...pageErrors] };
}

async function main() {
  const cfgIdx = process.argv.indexOf("--config");
  if (cfgIdx === -1 || !process.argv[cfgIdx + 1]) {
    throw new Error("Usage: node eval_renderer.mjs --config <config.json>");
  }
  const cfg = JSON.parse(fs.readFileSync(process.argv[cfgIdx + 1], "utf8"));
  fs.mkdirSync(cfg.out_dir, { recursive: true });

  const mounts = [
    ["/exp04", EXP04_DIR],
    ["/schem", path.dirname(cfg.schem_path)],
  ];
  let overlayPackUrl = null;
  if (cfg.overlay_pack_path) {
    mounts.push(["/pack", path.dirname(cfg.overlay_pack_path)]);
    overlayPackUrl = `/pack/${encodeURIComponent(path.basename(cfg.overlay_pack_path))}`;
  }

  const { server, port } = await startServer(mounts);
  const tLaunch = performance.now();
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: [
      "--no-proxy-server", "--use-gl=angle", "--use-angle=swiftshader-webgl",
      "--enable-unsafe-swiftshader", "--enable-webgl", "--ignore-gpu-blocklist",
    ],
  });
  const browserLaunchMs = Number((performance.now() - tLaunch).toFixed(2));

  try {
    const fullShots = cfg.shots.filter((s) => !s.cutaway);
    const cutawayShots = cfg.shots.filter((s) => s.cutaway);
    const results = { browser_launch_ms: browserLaunchMs, full: null, cutaway: null };

    if (fullShots.length > 0) {
      results.full = await renderBatch(browser, port, {
        schemUrl: `/schem/${encodeURIComponent(path.basename(cfg.schem_path))}`,
        schemId: "scene_full",
        overlayPackUrl,
        width: cfg.width || 800,
        height: cfg.height || 600,
        enableSSAO: cfg.enable_ssao !== false,
        shots: fullShots,
        outDir: cfg.out_dir,
      });
    }
    if (cutawayShots.length > 0 && cfg.cutaway_schem_path) {
      results.cutaway = await renderBatch(browser, port, {
        schemUrl: `/schem/${encodeURIComponent(path.basename(cfg.cutaway_schem_path))}`,
        schemId: "scene_cutaway",
        overlayPackUrl,
        width: cfg.width || 800,
        height: cfg.height || 600,
        enableSSAO: cfg.enable_ssao !== false,
        shots: cutawayShots,
        outDir: cfg.out_dir,
      });
    }
    console.log(JSON.stringify(results, null, 2));
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
