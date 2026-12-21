"""Build local training assets only. Uses the preview geometry and local renderer."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from synthetic_preview import build as rooms
from mine_reconstruct.config import BuildBounds
from mine_reconstruct.world import VoxelWorld
from mine_reconstruct.renderer import EvaluationSceneRenderer, RenderShotSpec
from mine_reconstruct.verifier import verify_deterministic

DEST = ROOT / "env/data/synthetic"
# Width adjustment on each side, furniture depth offset and accent color.
VARIANTS = [(0, 0, None), (-1, -1, "blue"), (1, 1, "red"), (0, 1, "purple"),
            (1, -1, "green"), (-1, 0, "light_blue"), (2, 0, "brown")]


def variant(scene, pad, shift, color):
    height, eye, focus, *_ = scene()
    bounds = BuildBounds(max_x=18 + 2 * pad, max_y=height, max_z=16)
    world = VoxelWorld(bounds, max_blocks=max(4096, int(bounds.volume * 0.8)))
    blocks = rooms.w.freeze().blocks
    for x in range(bounds.width):
        # Stretch the center bay. Keep the arch, lights and tables supported.
        u = x - pad
        if x <= 1:
            u = x
        elif x >= bounds.max_x - 1:
            u = 18 - (bounds.max_x - x)
        else:
            u = max(2, min(16, u))
        for z in range(bounds.length):
            for y in range(bounds.height):
                v = z
                if 4 <= u <= 14 and 1 <= y <= 3 and 3 <= z <= 13 and not (
                    scene is rooms.library and u in (4, 14) and z == 13
                ):
                    v = z - shift
                    if not 4 <= v <= 12:
                        continue
                state = blocks.get((u, y, v))
                if not state:
                    continue
                if color:
                    for old in ("green_carpet", "orange_wool", "cyan_wool", "cyan_stained_glass",
                                "red_terracotta", "yellow_terracotta"):
                        state = state.replace("minecraft:" + old, "minecraft:" + color + "_" + old.split("_", 1)[1])
                world.set_block(x, y, z, state)
    return world, (eye[0]+pad, *eye[1:]), (focus[0]+pad, *focus[1:])


def generate():
    rows = []
    renderer = EvaluationSceneRenderer()
    for i, args in enumerate(VARIANTS):
        for scene in (rooms.tea, rooms.lounge, rooms.library):
            key = f"synthetic_{scene.__name__}_{i:02d}"
            folder = DEST / key
            folder.mkdir(parents=True, exist_ok=True)
            world, eye, focus = variant(scene, *args)
            snapshot = world.freeze()
            check = verify_deterministic(snapshot)
            if not (check.support_integrity_ok and check.multiblock_integrity_ok and check.navigability.spawn_valid):
                raise ValueError((key, check.support_issues, check.navigability.spawn_valid))
            print(key, snapshot.block_count, flush=True)
            with TemporaryDirectory() as tmp:
                renderer.render_shots(snapshot, [RenderShotSpec('reference', eye, focus, 74)], Path(tmp))
                with Image.open(Path(tmp) / "reference.png") as image:
                    image.convert("RGB").save(folder / "reference.jpg", quality=95)
            (folder / "target.json").write_text(json.dumps(world.to_state_blocks(), sort_keys=True))
            rows.append(dict(id=key, bounds=snapshot.bounds.model_dump(),
                             camera=dict(pos=eye, look_at=focus, fov=74)))
    (DEST / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    generate()
