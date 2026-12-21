"""Stage the active training split for the private Prime environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tomllib

ROOT = Path(__file__).resolve().parents[1]
ENV = ROOT / "env"
PACKAGE = "mine_reconstruct_training_pilot"


def stage(destination: Path) -> None:
    # Both profiles consume one immutable environment version. Always stage its full assets.
    profile = "prime-curriculum.toml"
    source = tomllib.loads((ROOT / "rl" / profile).read_text())
    taskset = source["orchestrator"]["train"]["source"][0]["env"]["taskset"]
    version = taskset["id"].split("@")[1]
    train = ENV / "data/train"
    manifest = json.loads((train / "manifest.json").read_text())
    tasks = [entry["task_id"] for entry in manifest["tasks"]]
    qualification = tomllib.loads((ROOT / "rl/prime-fidelity.toml").read_text())
    brief = qualification["orchestrator"]["train"]["source"][0]["env"]["taskset"]
    if brief["id"] != taskset["id"] or brief["num_samples"] != len(tasks):
        raise ValueError("Qualification and curriculum profiles must share the training package")
    synthetic = ENV / "data/synthetic"
    rows = json.loads((synthetic / "manifest.json").read_text())
    if not rows or not taskset["task"].get("mixed_curriculum"):
        raise ValueError("Expected mixed curriculum and synthetic rows")
    for row in rows:
        key = row["id"]
        if not key.startswith("synthetic_") or not key.replace("_", "").isalnum():
            raise ValueError("Invalid synthetic task id")
        tasks.append(key)
    held_out = json.loads((ENV / "data/eval/manifest.json").read_text())
    held_out_ids = {entry["task_id"] for entry in held_out["tasks"]}
    if manifest["split"] != "train" or manifest["held_out_from_training"] or taskset["split"] != "train":
        raise ValueError("Only the training split can be packaged")
    if len(tasks) != taskset["num_samples"] or len(set(tasks)) != len(tasks) or held_out_ids.intersection(tasks):
        raise ValueError("Expected distinct training-only tasks matching the hosted sample count")

    destination.mkdir(parents=True, exist_ok=True)
    package = destination / PACKAGE
    shutil.copytree(ENV / "mine_reconstruct", package, ignore=shutil.ignore_patterns("__pycache__"))
    data = package / "_data/train"
    for entry in manifest["tasks"]:
        directory = Path(entry["path"]).parent
        shutil.copytree(train / directory, data / directory)
    (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    assets = package / "_data/synthetic"
    assets.mkdir()
    shutil.copy2(synthetic / "manifest.json", assets)
    for row in rows:
        (assets / row["id"]).mkdir()
        for name in ("target.json", "reference.jpg"):
            shutil.copy2(synthetic / row["id"] / name, assets / row["id"])

    renderer = package / "rendering"
    renderer.mkdir()
    for name in ("eval_renderer.mjs", "eval_harness.html"):
        shutil.copy2(ENV / "rendering" / name, renderer)
    dependencies = ROOT / "experiments/04_rendering"
    renderer_assets = package / "experiments/04_rendering"
    renderer_assets.mkdir(parents=True)
    shutil.copy2(dependencies / "package.json", renderer_assets)
    # The Hub filters nested node_modules and dist from source archives. Store
    # browser-facing files under ordinary package paths and retain their licenses.
    vendor = renderer_assets / "vendor"
    npm = dependencies / "node_modules"
    for name in ("playwright-core", "nucleation"):
        shutil.copytree(npm / name, vendor / name)
    schematic = npm / "schematic-renderer"
    shutil.copytree(schematic / "dist", vendor / "schematic-renderer")
    shutil.copy2(schematic / "LICENSE", vendor / "schematic-renderer")
    three = schematic / "node_modules/three"
    shutil.copytree(three / "build", vendor / "three")
    shutil.copy2(three / "LICENSE", vendor / "three")
    js = renderer / "eval_renderer.mjs"
    js.write_text(js.read_text().replace('require("playwright-core")', 'require(path.join(EXP04_DIR, "vendor/playwright-core"))'))
    html = renderer / "eval_harness.html"
    html.write_text(html.read_text()
        .replace("/exp04/node_modules/schematic-renderer/node_modules/three/build/", "/exp04/vendor/three/")
        .replace("/exp04/node_modules/schematic-renderer/dist/", "/exp04/vendor/schematic-renderer/")
        .replace("/exp04/node_modules/nucleation/", "/exp04/vendor/nucleation/"))

    shutil.copy2(ROOT / "rl/prime_renderer_runtime.py", package / "prime_renderer_runtime.py")
    renderer_module = package / "renderer.py"
    source_text = renderer_module.read_text()
    renderer_module.write_text(source_text.replace(
        "from .world import WorldSnapshot",
        "from .world import WorldSnapshot\nfrom .prime_renderer_runtime import renderer_runtime",
    ).replace(
        "            proc = subprocess.run(\n                [\"node\", str(self.renderer_script)",
        "            node, environment = renderer_runtime()\n            proc = subprocess.run(\n"
        "                [node, str(self.renderer_script)",
    ).replace(
        "                capture_output=True,\n                text=True,",
        "                env=environment,\n                capture_output=True,\n                text=True,", 1,
    ).replace(
        "_ENV_DIR = Path(__file__).resolve().parent.parent",
        "_ENV_DIR = Path(__file__).resolve().parent",
    ))
    for name in ("prime-curriculum.toml", "prime-fidelity.toml"):
        shutil.copy2(ROOT / "rl" / name, package / name)
    (destination / "README.md").write_text(
        "# MineReconstruct training pilot\n\n"
        "The package includes 21 training photographs and 21 synthetic rooms. "
        "The 33 held-out evaluation tasks are excluded.\n\n"
        "Use prime-curriculum.toml for the 20-update adaptive GRPO profile or "
        "prime-fidelity.toml for the two-update photographic qualification. "
        "Both configs are inside mine_reconstruct_training_pilot/. "
        "Publishing this package does not start a run.\n"
    )
    (destination / "pyproject.toml").write_text(f'''[project]
name = "mine-reconstruct-training-pilot"
version = "{version}"
description = "MineReconstruct training tasks and their hybrid reward."
readme = "README.md"
requires-python = ">=3.11"
dependencies = ["verifiers>=0.5.0", "playwright==1.65.2"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["{PACKAGE}"]

artifacts = ["**/vendor/**"]
''')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--curriculum", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    stage(args.destination)
