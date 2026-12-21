"""Training-only mixed tasks. Target blocks stay on the scoring worker."""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path

from .config import BuildBounds, CameraPose
from .dataset import load_train_dataset, VerifierPrivateContext
from .world import VoxelWorld

_PACKAGE = Path(__file__).resolve().parent
SYNTHETIC = _PACKAGE / "_data/synthetic"
if not SYNTHETIC.exists():
    SYNTHETIC = _PACKAGE.parent / "data/synthetic"


@dataclass(frozen=True)
class Reference:
    key: str
    image: Path
    bounds: BuildBounds
    camera: CameraPose
    private: VerifierPrivateContext | None

    @property
    def synthetic(self):
        return self.private is None

    @property
    def budget(self):
        return max(4096, int(self.bounds.volume * 0.8))


@lru_cache(maxsize=1)
def references() -> dict[str, Reference]:
    photos, generated = [], []
    for item in load_train_dataset():
        size = item.recommended_bounds
        bounds = BuildBounds(max_x=size["width"]-1, max_y=size["height"]-1, max_z=size["length"]-1)
        photos.append(Reference(item.task_id, item.primary_image_path, bounds,
                                bounds.default_reference_camera(), item.verifier_private))
    for row in json.loads((SYNTHETIC / "manifest.json").read_text()):
        key = row["id"]
        if not key.startswith("synthetic_") or not key.replace("_", "").isalnum():
            raise ValueError(f"Invalid synthetic ID: {key}")
        generated.append(Reference(key, SYNTHETIC / key / "reference.jpg",
                                   BuildBounds.model_validate(row["bounds"]),
                                   CameraPose.model_validate(row["camera"]), None))
    if not photos or not generated:
        raise ValueError("Mixed curriculum requires both reference sources")
    rows = photos + generated
    result = {r.key: r for r in rows}
    if len(rows) != len(result):
        raise ValueError("Duplicate training task ID")
    return result


@lru_cache(maxsize=32)
def target(key):
    ref = references()[key]
    if not ref.synthetic:
        raise ValueError("Photographs have no voxel target")
    data = json.loads((ref.image.parent / "target.json").read_text())
    world = VoxelWorld.from_state_blocks(data, bounds=ref.bounds, max_blocks=ref.budget)
    if not world.block_count or world.block_count > ref.budget:
        raise ValueError(f"Invalid target size: {key}")
    return world.snapshot().blocks


def synthetic_reward(key, snapshot, verification):
    """Spatial overlap and material agreement. No renderer or judge request."""
    gold = target(key)
    built = snapshot.blocks
    bounds = snapshot.bounds

    def interior(coords):
        return {(x, y, z) for x, y, z in coords
                if 0 < x < bounds.max_x and 0 < y < bounds.max_y and 0 < z < bounds.max_z}

    common = gold.keys() & built.keys()
    union = gold.keys() | built.keys()
    detail = interior(union)
    geometry = len(common) / len(union)
    furniture = len(common & detail) / max(1, len(detail))
    material = sum(gold[p].split("[")[0] == built[p].split("[")[0] for p in common) / len(union)
    defects = (len(verification.invalid_block_states) + len(verification.multiblock_issues)
               + len(verification.support_issues))
    structure = math.exp(-5 * defects / max(1, len(built)))
    nav = verification.navigability
    navigation = 0.6 * nav.reachable_coverage_ratio + 0.4 * float(nav.spawn_valid)
    # No quality bonus for unrelated or tiny builds. Interior IoU counters shell-only solutions.
    match = (0.35 * geometry + 0.25 * furniture + 0.20 * material) / 0.80
    total = match * (0.8 + 0.1 * structure + 0.1 * navigation)
    if not 0 < len(built) <= snapshot.max_blocks:
        total = 0.0
    return dict(geometry=geometry, interior_iou=furniture, material=material,
                structure=structure, navigation=navigation, total=total)
