/**
 * Generic multi-view schematic renderer CLI reusing env/experiments/04_rendering's
 * Schematic Renderer harness (Playwright headless Chrome + WebGL).
 *
 * Usage: node render_views.mjs <config.json>
 * Config JSON:
 * {
 *   "full_schem": "/abs/path/to/scene.schem",
 *   "cutaway_schem": "/abs/path/to/scene_cutaway.schem", // optional
 *   "out_dir": "/abs/path/to/renders",
 *   "min_occupied": [0, 0, 0], // optional offset of min occupied voxel in schem
 *   "views": [
 *     {
 *       "name": "01_reference_interior",
 *       "use_cutaway": false,
 *       "preset": "perspective", // or "isometric"
 *       "localPos": [12, 3.2, 18],
 *       "localTarget": [10, 2.5, 4],
 *       "fov": 72,
 *       "isoPitch": 38,
 *       "isoYaw": 45,
 *       "width": 800,
 *       "height": 600
 *     }
 *   ]
 * }
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../../experiments/04_rendering/node_modules/playwright-core/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXP04_DIR = path.resolve(__dirname, "../../experiments/04_rendering");
const CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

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

function startServer(fileMap) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      let filePath = fileMap[urlPath];
      if (!filePath) {
        const safePath = path.normalize(urlPath).replace(/^(\.\.(\/|\\|$))+/, "");
        filePath = path.join(EXP04_DIR, safePath === "/" ? "schematic_harness.html" : safePath);
      }
      if (!filePath || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      res.writeHead(200, {
        "Content-Type": MIME[path.extname(filePath)] || "application/octet-stream",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
      });
      fs.createReadStream(filePath).pipe(res);
    });
    server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port }));
  });
}

async function renderBatch(browser, port, schemUrl, schemId, views, outDir, minOcc) {
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const errors = [];
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });

  await page.goto(`http://127.0.0.1:${port}/schematic_harness.html`, { waitUntil: "load" });
  await page.waitForFunction(() => typeof window.initRenderer === "function", { timeout: 20000 });

  const t0 = performance.now();
  await page.evaluate(
    async ({ url, id }) => window.initRenderer(url, id),
    { url: schemUrl, id: schemId }
  );
  const initMs = Number((performance.now() - t0).toFixed(2));
  await page.waitForTimeout(500);

  const captures = [];
  for (const v of views) {
    const adjusted = { ...v };
    if (v.localPos && minOcc) {
      adjusted.localPos = [
        v.localPos[0] - minOcc[0],
        v.localPos[1] - minOcc[1],
        v.localPos[2] - minOcc[2],
      ];
    }
    if (v.localTarget && minOcc) {
      adjusted.localTarget = [
        v.localTarget[0] - minOcc[0],
        v.localTarget[1] - minOcc[1],
        v.localTarget[2] - minOcc[2],
      ];
    }
    // Never pass maxY to schematic_harness (batched mode doesn't clip); we use cutaway_schem instead.
    delete adjusted.maxY;
    delete adjusted.use_cutaway;

    const tc = performance.now();
    const b64 = await page.evaluate(async (opts) => window.setCameraAndCapture(opts), adjusted);
    const capMs = Number((performance.now() - tc).toFixed(2));
    const outPath = path.join(outDir, `${v.name}.png`);
    const buf = Buffer.from(b64, "base64");
    fs.writeFileSync(outPath, buf);
    captures.push({
      view: v.name,
      path: outPath,
      bytes: buf.length,
      capture_ms: capMs,
    });
  }

  const pageErrors = await page.evaluate(() => window.__errors || []);
  await page.close();
  return { init_ms: initMs, captures, errors: [...errors, ...pageErrors] };
}

async function main() {
  const cfgPath = process.argv[2];
  if (!cfgPath) {
    console.error("Usage: node render_views.mjs <config.json>");
    process.exit(1);
  }
  const cfg = JSON.parse(fs.readFileSync(cfgPath, "utf8"));
  fs.mkdirSync(cfg.out_dir, { recursive: true });

  const fileMap = {
    "/__full.schem": path.resolve(cfg.full_schem),
  };
  if (cfg.cutaway_schem) {
    fileMap["/__cutaway.schem"] = path.resolve(cfg.cutaway_schem);
  }

  const { server, port } = await startServer(fileMap);
  const tLaunch = performance.now();
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
  });
  const browserLaunchMs = Number((performance.now() - tLaunch).toFixed(2));

  try {
    const fullViews = cfg.views.filter((v) => !v.use_cutaway);
    const cutViews = cfg.views.filter((v) => v.use_cutaway);
    const allCaptures = [];
    const allErrors = [];
    let fullInitMs = 0;
    let cutInitMs = 0;

    if (fullViews.length > 0) {
      const r = await renderBatch(
        browser,
        port,
        "/__full.schem",
        "full_scene",
        fullViews,
        cfg.out_dir,
        cfg.min_occupied || [0, 0, 0]
      );
      fullInitMs = r.init_ms;
      allCaptures.push(...r.captures);
      allErrors.push(...r.errors);
    }

    if (cutViews.length > 0 && cfg.cutaway_schem) {
      const r = await renderBatch(
        browser,
        port,
        "/__cutaway.schem",
        "cutaway_scene",
        cutViews,
        cfg.out_dir,
        cfg.cutaway_min_occupied || cfg.min_occupied || [0, 0, 0]
      );
      cutInitMs = r.init_ms;
      allCaptures.push(...r.captures);
      allErrors.push(...r.errors);
    }

    console.log(
      JSON.stringify(
        {
          ok: true,
          browser_launch_ms: browserLaunchMs,
          full_init_ms: fullInitMs,
          cutaway_init_ms: cutInitMs,
          captures: allCaptures,
          errors: allErrors,
        },
        null,
        2
      )
    );
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
