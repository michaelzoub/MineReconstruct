/**
 * Verifies that pure-Python VoxelSimulator Sponge .schem v2 exports (including
 * ceiling-clipped cutaway .schem) load and render cleanly in schematic-renderer.
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../04_rendering/node_modules/playwright-core/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const EXP04_DIR = path.resolve(__dirname, "../04_rendering");
const CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".hdr": "application/octet-stream",
  ".schem": "application/octet-stream",
};

function startServer() {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      let filePath;
      if (urlPath.startsWith("/sim/")) {
        filePath = path.join(__dirname, urlPath.slice("/sim/".length));
      } else {
        filePath = path.join(EXP04_DIR, urlPath === "/" ? "schematic_harness.html" : urlPath);
      }
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404); res.end("Not found"); return;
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

async function main() {
  const { server, port } = await startServer();
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
    await page.goto(`http://127.0.0.1:${port}/schematic_harness.html`, { waitUntil: "load" });
    await page.waitForFunction(() => typeof window.initRenderer === "function", { timeout: 15000 });
    const t0 = performance.now();
    await page.evaluate(() => window.initRenderer("/sim/voxel_sim_study_room_cutaway.schem", "py_cutaway"));
    const initMs = Number((performance.now() - t0).toFixed(2));
    await page.waitForTimeout(500);

    const t1 = performance.now();
    const b64Top = await page.evaluate(() =>
      window.setCameraAndCapture({
        preset: "perspective",
        localPos: [4.0, 12.5, 4.3],
        localTarget: [4.0, 1.0, 4.0],
        fov: 52,
      })
    );
    const topMs = Number((performance.now() - t1).toFixed(2));
    const topPath = path.join(__dirname, "py_cutaway_top_down.png");
    fs.writeFileSync(topPath, Buffer.from(b64Top, "base64"));

    const t2 = performance.now();
    const b64Iso = await page.evaluate(() =>
      window.setCameraAndCapture({
        preset: "isometric",
        isoPitch: 38,
        isoYaw: 45,
      })
    );
    const isoMs = Number((performance.now() - t2).toFixed(2));
    const isoPath = path.join(__dirname, "py_cutaway_isometric.png");
    fs.writeFileSync(isoPath, Buffer.from(b64Iso, "base64"));

    console.log(JSON.stringify({
      ok: true,
      init_ms: initMs,
      top_down_ms: topMs,
      top_down_bytes: fs.statSync(topPath).size,
      isometric_ms: isoMs,
      isometric_bytes: fs.statSync(isoPath).size,
    }, null, 2));
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
