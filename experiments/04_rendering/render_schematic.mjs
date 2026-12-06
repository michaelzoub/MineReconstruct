/**
 * Experiment 4A: Automated headless multi-view rendering with Schem-at/schematic-renderer.
 *
 * Renders:
 * - study_room_accurate.schem from 6 perspectives (reference interior, cardinal east,
 *   diagonal interior, top-down ceiling-cutaway, isometric ceiling-cutaway, NE corner).
 * - study_room_degraded_minor.schem & study_room_degraded_severe.schem from 3 perspectives
 *   for downstream Experiment 6 (Multimodal Judge).
 */

import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const OUT_DIR = path.join(__dirname, "renders", "schematic");
fs.mkdirSync(OUT_DIR, { recursive: true });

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
  ".svg": "image/svg+xml",
  ".png": "image/png",
};

function startStaticServer(rootDir) {
  return new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const urlPath = decodeURIComponent((req.url || "/").split("?")[0]);
      const safePath = path.normalize(urlPath).replace(/^(\.\.(\/|\\|$))+/, "");
      const filePath = path.join(rootDir, safePath === "/" ? "schematic_harness.html" : safePath);
      if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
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
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

const nowMs = () => performance.now();

const ACCURATE_VIEWS = [
  {
    name: "01_reference_interior",
    preset: "perspective",
    localPos: [4.2, 2.8, 6.4],
    localTarget: [3.6, 2.1, 1.2],
    fov: 80,
  },
  {
    name: "02_cardinal_east",
    preset: "perspective",
    localPos: [1.6, 2.6, 4.0],
    localTarget: [7.0, 2.4, 4.0],
    fov: 78,
  },
  {
    name: "03_diagonal_interior",
    preset: "perspective",
    localPos: [1.6, 3.3, 6.4],
    localTarget: [5.8, 1.8, 1.5],
    fov: 82,
  },
  {
    name: "04_top_down_cutaway",
    preset: "perspective",
    localPos: [4.0, 12.5, 4.3],
    localTarget: [4.0, 1.0, 4.0],
    fov: 55,
    maxY: 4,
  },
  {
    name: "05_isometric_cutaway",
    preset: "isometric",
    isoPitch: 35.264,
    isoYaw: 45,
    maxY: 4,
  },
  {
    name: "06_random_ne_corner",
    preset: "perspective",
    localPos: [6.4, 3.0, 1.8],
    localTarget: [2.0, 1.5, 5.5],
    fov: 82,
  },
];

const DEGRADED_VIEWS = [
  ACCURATE_VIEWS[0],
  ACCURATE_VIEWS[2],
  ACCURATE_VIEWS[3],
  ACCURATE_VIEWS[4],
];

async function renderVariant(browser, port, variant, views) {
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  const consoleErrors = [];
  page.on("pageerror", (e) => { consoleErrors.push(String(e)); console.error("[pageerror]", e); });
  page.on("console", (msg) => {
    if (msg.type() === "error") {
      consoleErrors.push(msg.text());
      console.error("[console.error]", msg.text());
    }
  });

  await page.goto(`http://127.0.0.1:${port}/schematic_harness.html`, { waitUntil: "load" });
  await page.waitForFunction(() => typeof window.initRenderer === "function", { timeout: 15000 });

  const tInit0 = nowMs();
  await page.evaluate(
    async ({ schemUrl, schemId }) => window.initRenderer(schemUrl, schemId),
    { schemUrl: `/study_room_${variant}.schem`, schemId: `study_${variant}` }
  );
  const initMs = Number((nowMs() - tInit0).toFixed(2));

  // Wait briefly for resource pack textures to settle
  await page.waitForTimeout(600);

  const captures = [];
  for (const v of views) {
    const tCap0 = nowMs();
    const b64 = await page.evaluate(async (opts) => window.setCameraAndCapture(opts), v);
    const capMs = Number((nowMs() - tCap0).toFixed(2));
    const fileName = `schem_${variant}_${v.name}.png`;
    const filePath = path.join(OUT_DIR, fileName);
    const buf = Buffer.from(b64, "base64");
    fs.writeFileSync(filePath, buf);
    captures.push({
      view: v.name,
      file: path.relative(__dirname, filePath),
      bytes: buf.length,
      capture_ms: capMs,
    });
  }

  const pageErrors = await page.evaluate(() => window.__errors || []);
  await page.close();
  return { variant, init_and_mesh_ms: initMs, captures, errors: [...consoleErrors, ...pageErrors] };
}

async function main() {
  const { server, port } = await startStaticServer(__dirname);
  const tLaunch0 = nowMs();
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ["--use-gl=angle", "--use-angle=swiftshader-webgl", "--enable-webgl", "--ignore-gpu-blocklist"],
  });
  const browserLaunchMs = Number((nowMs() - tLaunch0).toFixed(2));

  try {
    const accurate = await renderVariant(browser, port, "accurate", ACCURATE_VIEWS);
    const degradedMinor = await renderVariant(browser, port, "degraded_minor", DEGRADED_VIEWS);
    const degradedSevere = await renderVariant(browser, port, "degraded_severe", DEGRADED_VIEWS);

    const out = {
      renderer: "schematic-renderer",
      version: JSON.parse(
        fs.readFileSync(path.join(__dirname, "node_modules/schematic-renderer/package.json"), "utf8")
      ).version,
      license: "AGPL-3.0-only",
      browser_launch_ms: browserLaunchMs,
      variants: { accurate, degraded_minor: degradedMinor, degraded_severe: degradedSevere },
    };
    fs.writeFileSync(path.join(__dirname, "schematic_results.json"), JSON.stringify(out, null, 2) + "\n");
    console.log(JSON.stringify(out, null, 2));
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
