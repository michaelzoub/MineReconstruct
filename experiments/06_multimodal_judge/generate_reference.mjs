/**
 * Generates a deterministic non-Minecraft architectural interior perspective illustration
 * (800x600 PNG) of the target study room to serve as a cross-domain visual reference
 * for Experiment 6 (Multimodal Judge).
 */

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "../04_rendering/node_modules/playwright-core/index.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CHROME_PATH = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";

const HTML = `<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 800px; height: 600px; overflow: hidden; background: #222; }
  svg { display: block; width: 800px; height: 600px; }
</style>
</head>
<body>
<svg viewBox="0 0 800 600" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Stone brick wall pattern -->
    <pattern id="stone" width="44" height="22" patternUnits="userSpaceOnUse">
      <rect width="44" height="22" fill="#8b9096" />
      <rect x="1" y="1" width="42" height="9" fill="#9ea3a8" stroke="#6d7278" stroke-width="1"/>
      <rect x="-10" y="12" width="32" height="9" fill="#959aa0" stroke="#6d7278" stroke-width="1"/>
      <rect x="23" y="12" width="32" height="9" fill="#a2a7ac" stroke="#6d7278" stroke-width="1"/>
    </pattern>
    <!-- Spruce timber ceiling -->
    <pattern id="spruce" width="60" height="18" patternUnits="userSpaceOnUse">
      <rect width="60" height="18" fill="#6b4b2f" />
      <line x1="0" y1="9" x2="60" y2="9" stroke="#4f3520" stroke-width="1.5"/>
      <line x1="0" y1="18" x2="60" y2="18" stroke="#4f3520" stroke-width="1.5"/>
    </pattern>
    <!-- Warm oak floor -->
    <pattern id="oak" width="70" height="20" patternUnits="userSpaceOnUse">
      <rect width="70" height="20" fill="#c49a64" />
      <line x1="0" y1="10" x2="70" y2="10" stroke="#9e7745" stroke-width="1.2"/>
      <line x1="0" y1="20" x2="70" y2="20" stroke="#9e7745" stroke-width="1.2"/>
    </pattern>
    <!-- Warm lantern glow -->
    <radialGradient id="lanternGlow" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#fff3b0" stop-opacity="0.95"/>
      <stop offset="40%" stop-color="#f5a623" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#f5a623" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#68b5e8"/>
      <stop offset="100%" stop-color="#cbe8fa"/>
    </linearGradient>
    <linearGradient id="rugGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#b92929"/>
      <stop offset="100%" stop-color="#8f1c1c"/>
    </linearGradient>
  </defs>

  <!-- Ceiling -->
  <polygon points="0,0 800,0 640,120 160,120" fill="url(#spruce)" stroke="#3e2816" stroke-width="2"/>
  <!-- Floor -->
  <polygon points="0,600 800,600 640,420 160,420" fill="url(#oak)" stroke="#7c5b31" stroke-width="2"/>
  <!-- Left stone wall -->
  <polygon points="0,0 160,120 160,420 0,600" fill="url(#stone)" stroke="#555a60" stroke-width="2"/>
  <polygon points="0,0 160,120 160,420 0,600" fill="#000" fill-opacity="0.14"/>
  <!-- Right stone wall -->
  <polygon points="800,0 640,120 640,420 800,600" fill="url(#stone)" stroke="#555a60" stroke-width="2"/>
  <polygon points="800,0 640,120 640,420 800,600" fill="#000" fill-opacity="0.08"/>
  <!-- Back stone wall -->
  <rect x="160" y="120" width="480" height="300" fill="url(#stone)" stroke="#555a60" stroke-width="2"/>

  <!-- Multi-pane glass window on right wall -->
  <polygon points="675,180 775,145 775,355 675,345" fill="url(#sky)" stroke="#d9e4ec" stroke-width="5"/>
  <line x1="725" y1="162" x2="725" y2="350" stroke="#c8d6e0" stroke-width="4"/>
  <line x1="675" y1="262" x2="775" y2="250" stroke="#c8d6e0" stroke-width="4"/>

  <!-- Large floor-to-ceiling wooden bookshelf on back wall -->
  <rect x="195" y="155" width="335" height="265" fill="#7a5330" stroke="#4d321b" stroke-width="4"/>
  <!-- Shelves & colorful books -->
  <g id="books">
    <rect x="205" y="165" width="315" height="52" fill="#4f351e"/>
    <rect x="205" y="227" width="315" height="52" fill="#4f351e"/>
    <rect x="205" y="289" width="315" height="52" fill="#4f351e"/>
    <rect x="205" y="351" width="315" height="55" fill="#4f351e"/>
    <!-- Vertical dividers -->
    <rect x="268" y="160" width="6" height="255" fill="#7a5330"/>
    <rect x="332" y="160" width="6" height="255" fill="#7a5330"/>
    <rect x="396" y="160" width="6" height="255" fill="#7a5330"/>
    <rect x="460" y="160" width="6" height="255" fill="#7a5330"/>
  </g>

  <!-- Small wooden work/side table on back-right -->
  <rect x="542" y="335" width="84" height="85" fill="#b0814c" stroke="#5b3d1e" stroke-width="3"/>
  <rect x="542" y="335" width="84" height="14" fill="#8b5d33" stroke="#5b3d1e" stroke-width="2"/>
  <line x1="564" y1="349" x2="564" y2="420" stroke="#6c4928" stroke-width="2"/>
  <line x1="604" y1="349" x2="604" y2="420" stroke="#6c4928" stroke-width="2"/>

  <!-- Red area rug centered on floor -->
  <polygon points="245,455 565,455 645,565 185,565" fill="url(#rugGrad)" stroke="#681212" stroke-width="4"/>
  <polygon points="262,467 548,467 615,552 212,552" fill="none" stroke="#d9534f" stroke-width="2" stroke-dasharray="6,4"/>

  <!-- Wooden desk & chair on left side -->
  <polygon points="35,440 165,405 225,425 95,475" fill="#b98b52" stroke="#5e401e" stroke-width="3"/>
  <polygon points="35,440 95,475 95,555 35,520" fill="#8c6233" stroke="#5e401e" stroke-width="3"/>
  <polygon points="95,475 225,425 225,495 95,555" fill="#9f723f" stroke="#5e401e" stroke-width="3"/>
  <!-- Chair in front of desk -->
  <polygon points="150,485 215,465 245,480 180,505" fill="#6d4827" stroke="#3f2814" stroke-width="2.5"/>
  <polygon points="180,505 245,480 245,545 180,575" fill="#593a1e" stroke="#3f2814" stroke-width="2.5"/>
  <polygon points="150,485 180,505 180,575 150,550" fill="#4b3018" stroke="#3f2814" stroke-width="2.5"/>

  <!-- Hanging iron lantern from ceiling center -->
  <circle cx="400" cy="112" r="95" fill="url(#lanternGlow)"/>
  <line x1="400" y1="30" x2="400" y2="75" stroke="#2f3640" stroke-width="5"/>
  <rect x="380" y="75" width="40" height="10" rx="2" fill="#3b434f" stroke="#1f242c" stroke-width="2"/>
  <rect x="374" y="85" width="52" height="50" rx="3" fill="#ffcf56" stroke="#2f3640" stroke-width="4"/>
  <rect x="388" y="96" width="24" height="28" rx="4" fill="#fff9d6"/>
  <rect x="372" y="135" width="56" height="10" rx="2" fill="#3b434f" stroke="#1f242c" stroke-width="2"/>
</svg>
<script>
  // Populate colorful vertical book spines across all 4 shelves
  const svgNS = "http://www.w3.org/2000/svg";
  const g = document.getElementById("books");
  const colors = ["#c0392b", "#2980b9", "#27ae60", "#d4ac0d", "#8e44ad", "#d35400", "#16a085", "#e74c3c", "#34495e"];
  const shelfYs = [168, 230, 292, 354];
  let seed = 42;
  const rand = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  for (const sy of shelfYs) {
    for (let bx = 209; bx < 514; ) {
      const w = 7 + Math.floor(rand() * 7);
      const h = 38 + Math.floor(rand() * 10);
      if (bx + w > 518) break;
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", bx);
      rect.setAttribute("y", sy + (48 - h));
      rect.setAttribute("width", w - 1);
      rect.setAttribute("height", h);
      rect.setAttribute("fill", colors[Math.floor(rand() * colors.length)]);
      rect.setAttribute("stroke", "#2c1d10");
      rect.setAttribute("stroke-width", "0.7");
      g.appendChild(rect);
      bx += w;
    }
  }
</script>
</body>
</html>`;

async function main() {
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
  });
  const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
  await page.setContent(HTML, { waitUntil: "load" });
  const outPath = path.join(__dirname, "reference_study_interior.png");
  await page.screenshot({ path: outPath, type: "png" });
  await browser.close();
  console.log(JSON.stringify({ generated: outPath, bytes: fs.statSync(outPath).size }));
}

main().catch((e) => { console.error(e); process.exit(1); });
