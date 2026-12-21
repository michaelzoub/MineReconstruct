"""Verification tests for the 33-task architectural dataset and dual rendering modes."""

from __future__ import annotations

import hashlib
import json
import sys
import unittest
from pathlib import Path

from PIL import Image

from mine_reconstruct import (
    MineReconstructTaskset,
    MineReconstructTasksetConfig,
    load_eval_dataset,
    load_train_dataset,
)

ENV_DIR = Path(__file__).resolve().parent.parent
RENDERING_DIR = ENV_DIR / "rendering"
sys.path.insert(0, str(RENDERING_DIR))

from modes import EVALUATION_MODE, RENDERING_MODES, SHOWCASE_MODE, TEST_INTERIOR_COMPARISON_SHOTS, interpolate_cinematic_path
from test_interior import build_test_interior, export_sponge_schem_v2, to_rcon_commands

EXPECTED_STYLES = {
    "mid_century",
    "brutalism",
    "bauhaus",
    "art_deco",
    "japanese",
    "classical",
    "biophilic",
    "contemporary",
    "gothic",
    "popular_interiors",
}
EXPECTED_DIFFICULTIES = {"easy", "medium", "hard"}


def test_eval_dataset_completeness_and_uniqueness() -> None:
    tasks = load_eval_dataset()
    assert len(tasks) == 33

    style_diff_pairs = {(t.verifier_private.style, t.verifier_private.difficulty) for t in tasks}
    assert style_diff_pairs == {(s, d) for s in EXPECTED_STYLES for d in EXPECTED_DIFFICULTIES}

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    multi_view_tasks = 0

    for t in tasks:
        assert t.split == "eval"
        assert t.held_out_from_training is True
        assert "multilevel" not in t.task_id
        assert t.task_id not in seen_ids
        seen_ids.add(t.task_id)

        disc_url = t.provenance.get("discovery_url")
        assert disc_url and disc_url not in seen_urls
        seen_urls.add(disc_url)
        assert t.provenance.get("attribution")
        assert t.provenance.get("license")

        # Verify primary image exists and is a distinct, valid high-res image
        assert t.primary_image_path.exists()
        img_hash = hashlib.sha256(t.primary_image_path.read_bytes()).hexdigest()
        assert img_hash not in seen_hashes
        seen_hashes.add(img_hash)
        with Image.open(t.primary_image_path) as im:
            assert max(im.size) >= 600

        # Verify private metadata & additional perspectives
        vp = t.verifier_private
        assert len(vp.architectural_characteristics) >= 3
        assert len(vp.evaluation_criteria) >= 3
        if vp.additional_perspective_paths:
            multi_view_tasks += 1
            assert len(vp.additional_perspective_paths) == len(vp.additional_perspective_descriptions)
            for ep in vp.additional_perspective_paths:
                assert ep.exists()
                with Image.open(ep) as eim:
                    assert max(eim.size) >= 600

    assert multi_view_tasks >= 5


def test_eval_dataset_held_out_training_guard() -> None:
    try:
        load_eval_dataset(for_training=True)
    except ValueError as exc:
        assert "held-out evaluation split" in str(exc)
    else:
        raise AssertionError("Expected ValueError when loading eval dataset for training")


def test_agent_prompt_consistency_and_private_criteria_isolation() -> None:
    taskset = MineReconstructTaskset(MineReconstructTasksetConfig(split="eval", num_samples=33))
    vf_tasks = list(taskset.load())
    assert len(vf_tasks) == 33

    prompts = {t.data.prompt_text for t in vf_tasks}
    sys_prompts = {t.data.system_prompt for t in vf_tasks}
    # Prompt wording MUST be 100% consistent across all 33 interiors
    assert len(prompts) == 1
    assert len(sys_prompts) == 1

    # Ensure zero verifier-private leakage into agent prompts
    prompt_text = next(iter(prompts))
    eval_items = load_eval_dataset()
    for item in eval_items:
        for criterion in item.verifier_private.evaluation_criteria:
            assert criterion not in prompt_text
        for char in item.verifier_private.architectural_characteristics:
            assert char not in prompt_text
        for extra_p in item.verifier_private.additional_perspective_paths:
            assert extra_p.name not in prompt_text


def test_train_manifest_and_taskset_exclude_held_out_references() -> None:
    train_dir = ENV_DIR / "data" / "train"
    manifest = json.loads((train_dir / "manifest.json").read_text())
    eval_items = load_eval_dataset()
    eval_ids = {item.task_id for item in eval_items}
    eval_hashes = {
        hashlib.sha256(path.read_bytes()).digest()
        for item in eval_items
        for path in (item.primary_image_path, *item.verifier_private.additional_perspective_paths)
    }
    train_items = load_train_dataset()
    train_taskset = MineReconstructTaskset(MineReconstructTasksetConfig(split="train"))
    train_tasks = list(train_taskset.load())
    eval_task = next(MineReconstructTaskset(MineReconstructTasksetConfig()).load())
    assert len(train_tasks) == len(train_items) == manifest["total_tasks"] > 0
    assert manifest["total_images"] == sum(
        1 + len(item.verifier_private.additional_perspective_paths) for item in train_items
    )

    for entry, item, task in zip(manifest["tasks"], train_items, train_tasks, strict=True):
        assert item.split == "train" and not item.held_out_from_training
        assert item.task_id == entry["task_id"] == task.data.id
        assert item.task_id not in eval_ids
        for path in (item.primary_image_path, *item.verifier_private.additional_perspective_paths):
            assert hashlib.sha256(path.read_bytes()).digest() not in eval_hashes
            with Image.open(path) as image:
                assert (image.format, image.mode) == ("JPEG", "RGB")
                assert max(image.size) >= 600
                image.load()
        assert task.config == eval_task.config
        assert task.data.system_prompt == eval_task.data.system_prompt
        assert task.data.prompt_text == eval_task.data.prompt_text
        content = task.data.prompt[0].content
        assert [part.type for part in content] == ["text", "image_url"]
        assert content[1].image_url.url.startswith("data:image/jpeg;base64,")


def test_rendering_modes_and_sample_artifacts() -> None:
    assert set(RENDERING_MODES.keys()) == {"evaluation", "showcase"}
    assert EVALUATION_MODE.resource_pack == "vanilla"
    assert EVALUATION_MODE.shader_pack is None
    assert EVALUATION_MODE.neutral_lighting is True

    assert "ModernArch" in SHOWCASE_MODE.resource_pack
    assert SHOWCASE_MODE.shader_pack and "rethinking-voxels" in SHOWCASE_MODE.shader_pack
    assert SHOWCASE_MODE.supports_cinematic_path is True

    # Verify identical underlying world exports cleanly to both .schem and RCON
    blocks, bounds = build_test_interior()
    assert len(blocks) > 400
    schem_bytes = export_sponge_schem_v2(blocks, bounds)
    assert len(schem_bytes) > 100
    rcon_cmds = to_rcon_commands(blocks, bounds)
    assert 1 < len(rcon_cmds) <= len(blocks) + 1

    # Verify cinematic camera path interpolation
    cine = interpolate_cinematic_path(TEST_INTERIOR_COMPARISON_SHOTS, steps_per_segment=4)
    assert len(cine) == 9

    # Verify sample comparison PNGs exist and are valid
    samples = RENDERING_DIR / "samples"
    for view in ("01_main_interior", "02_lounge_and_bookshelves", "03_mezzanine_and_window"):
        for mode in ("evaluation", "showcase"):
            p = samples / mode / f"{view}.png"
            assert p.exists(), f"Missing sample screenshot: {p}"
            with Image.open(p) as im:
                assert im.size[0] >= 800 and im.size[1] >= 600
    assert (samples / "comparison_eval_vs_showcase.png").exists()
