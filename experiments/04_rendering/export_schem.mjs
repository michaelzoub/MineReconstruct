/**
 * Minimal Sponge Schematic v2 (.schem) exporter using prismarine-nbt + gzip.
 * Supports exporting any bounded block map (including block states like
 * `minecraft:oak_stairs[facing=east,half=top]` and `minecraft:lantern[hanging=true]`).
 */

import nbt from "prismarine-nbt";
import zlib from "node:zlib";
import fs from "node:fs";

function encodeVarInt(value) {
  const bytes = [];
  let v = value >>> 0;
  while (true) {
    if ((v & ~0x7f) === 0) {
      bytes.push(v);
      return bytes;
    }
    bytes.push((v & 0x7f) | 0x80);
    v >>>= 7;
  }
}

/**
 * Build a deterministic dictionary of blocks for our benchmark study room
 * (or degraded variants for multimodal judge testing).
 * Coordinates are local to [0..width-1, 0..height-1, 0..length-1].
 */
export function buildStudyRoomBlocks(variant = "accurate") {
  const width = 8;  // X: 0..7
  const height = 6; // Y: 0..5 (y=0 floor, y=1..4 interior, y=5 ceiling)
  const length = 8; // Z: 0..7
  const blocks = new Map();
  const set = (x, y, z, state) => blocks.set(`${x},${y},${z}`, state);
  const fill = (x1, y1, z1, x2, y2, z2, state) => {
    for (let x = x1; x <= x2; x++)
      for (let y = y1; y <= y2; y++)
        for (let z = z1; z <= z2; z++) set(x, y, z, state);
  };

  if (variant === "accurate") {
    // Oak plank floor
    fill(0, 0, 0, 7, 0, 7, "minecraft:oak_planks");
    // Stone brick walls
    fill(0, 1, 0, 7, 4, 0, "minecraft:stone_bricks");
    fill(0, 1, 7, 7, 4, 7, "minecraft:stone_bricks");
    fill(0, 1, 0, 0, 4, 7, "minecraft:stone_bricks");
    fill(7, 1, 0, 7, 4, 7, "minecraft:stone_bricks");
    // Spruce plank ceiling
    fill(0, 5, 0, 7, 5, 7, "minecraft:spruce_planks");
    // East glass window
    fill(7, 2, 2, 7, 3, 5, "minecraft:glass");
    // North bookshelf alcove
    fill(1, 1, 1, 5, 3, 1, "minecraft:bookshelf");
    // Red carpet rug in center
    fill(2, 1, 3, 5, 1, 5, "minecraft:red_carpet");
    // West desk & chair
    set(1, 1, 4, "minecraft:oak_stairs[facing=east,half=top]");
    set(1, 1, 5, "minecraft:oak_stairs[facing=east,half=top]");
    set(2, 1, 4, "minecraft:spruce_stairs[facing=west,half=bottom]");
    // Potted plant / accent crafting table in NE corner
    set(6, 1, 1, "minecraft:crafting_table");
    // Hanging lantern from ceiling
    set(3, 4, 3, "minecraft:lantern[hanging=true]");
    // South entry doorway
    fill(3, 1, 7, 4, 2, 7, "minecraft:air");
  } else if (variant === "degraded_minor") {
    // Same room shell & floor, but missing bookshelves, wrong rug color (blue), no desk/lantern
    fill(0, 0, 0, 7, 0, 7, "minecraft:oak_planks");
    fill(0, 1, 0, 7, 4, 0, "minecraft:stone_bricks");
    fill(0, 1, 7, 7, 4, 7, "minecraft:stone_bricks");
    fill(0, 1, 0, 0, 4, 7, "minecraft:stone_bricks");
    fill(7, 1, 0, 7, 4, 7, "minecraft:stone_bricks");
    fill(0, 5, 0, 7, 5, 7, "minecraft:spruce_planks");
    fill(7, 2, 2, 7, 3, 5, "minecraft:glass");
    // Wrong carpet color & smaller
    fill(3, 1, 3, 4, 1, 4, "minecraft:blue_carpet");
    // Only 2 bookshelves instead of full wall
    set(1, 1, 1, "minecraft:bookshelf");
    set(2, 1, 1, "minecraft:bookshelf");
    fill(3, 1, 7, 4, 2, 7, "minecraft:air");
  } else if (variant === "degraded_severe") {
    // Completely wrong materials (cobblestone/dirt), broken missing walls, cluttered random pillars, no furniture
    fill(0, 0, 0, 7, 0, 7, "minecraft:dirt");
    fill(0, 1, 0, 7, 2, 0, "minecraft:cobblestone");
    fill(0, 1, 0, 0, 2, 7, "minecraft:cobblestone");
    // Random messy pillars blocking interior
    fill(3, 1, 3, 3, 4, 3, "minecraft:cobblestone");
    fill(5, 1, 5, 5, 3, 5, "minecraft:sand");
  } else {
    throw new Error(`Unknown variant: ${variant}`);
  }

  return { width, height, length, blocks };
}

export function writeSpongeSchemV2(outPath, { width, height, length, blocks }) {
  const palette = { "minecraft:air": 0 };
  let nextId = 1;

  // Sponge v2 BlockData order: (y * length + z) * width + x
  const blockDataBytes = [];
  for (let y = 0; y < height; y++) {
    for (let z = 0; z < length; z++) {
      for (let x = 0; x < width; x++) {
        const state = blocks.get(`${x},${y},${z}`) || "minecraft:air";
        if (!(state in palette)) {
          palette[state] = nextId++;
        }
        blockDataBytes.push(...encodeVarInt(palette[state]));
      }
    }
  }

  const paletteNbt = {};
  for (const [k, v] of Object.entries(palette)) {
    paletteNbt[k] = { type: "int", value: v };
  }

  // Convert unsigned bytes to signed int8 array for prismarine-nbt byteArray
  const signedBytes = blockDataBytes.map((b) => (b > 127 ? b - 256 : b));

  const tag = {
    type: "compound",
    name: "Schematic",
    value: {
      Version: { type: "int", value: 2 },
      DataVersion: { type: "int", value: 3700 }, // Minecraft 1.20.4
      Width: { type: "short", value: width },
      Height: { type: "short", value: height },
      Length: { type: "short", value: length },
      Offset: { type: "intArray", value: [0, 0, 0] },
      PaletteMax: { type: "int", value: nextId },
      Palette: { type: "compound", value: paletteNbt },
      BlockData: { type: "byteArray", value: signedBytes },
      BlockEntities: { type: "list", value: { type: "compound", value: [] } },
      Entities: { type: "list", value: { type: "compound", value: [] } },
      Metadata: {
        type: "compound",
        value: {
          WEOffsetX: { type: "int", value: 0 },
          WEOffsetY: { type: "int", value: 0 },
          WEOffsetZ: { type: "int", value: 0 },
        },
      },
    },
  };

  const rawBuf = nbt.writeUncompressed(tag, "big");
  const gzBuf = zlib.gzipSync(rawBuf);
  fs.writeFileSync(outPath, gzBuf);
  return {
    path: outPath,
    bytes: gzBuf.length,
    palette_size: nextId,
    non_air_blocks: [...blocks.values()].filter((v) => v !== "minecraft:air").length,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  for (const v of ["accurate", "degraded_minor", "degraded_severe"]) {
    const data = buildStudyRoomBlocks(v);
    const info = writeSpongeSchemV2(new URL(`./study_room_${v}.schem`, import.meta.url).pathname, data);
    console.log(v, info);
  }
}
