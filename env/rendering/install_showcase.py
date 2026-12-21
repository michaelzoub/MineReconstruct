#!/usr/bin/env python3
"""Reproducible installer for the MineReconstruct Minecraft 1.20.4 showcase client.

Installs into env/rendering/runtime/ (gitignored):
  - Official Mojang Minecraft 1.20.4 client + libraries + assets (+ server.jar)
  - Fabric Loader 0.16.14 for 1.20.4
  - Fabric API 0.97.3+1.20.4
  - Sodium 0.5.8 (mc1.20.4)
  - Iris Shaders 1.7.2 (mc1.20.4)
  - Rethinking Voxels r0.1-beta9 (shaderpack)
  - ModernArch R304 128x [1.20.3-1.21.2] (resourcepack)

Configures options.txt and config/iris.properties so ModernArch 128x and
Rethinking Voxels are active by default on client launch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

MC_VERSION = "1.20.4"
FABRIC_LOADER_VERSION = "0.16.14"
USER_AGENT = "MineReconstruct/0.1 (https://github.com/minereconstruct)"

RENDERING_DIR = Path(__file__).resolve().parent
DEFAULT_RUNTIME_DIR = RENDERING_DIR / "runtime"

# Pinned Modrinth artifacts verified compatible with Minecraft 1.20.4
MODRINTH_ARTIFACTS: dict[str, dict[str, str]] = {
    "fabric-api": {
        "subdir": "game/mods",
        "filename": "fabric-api-0.97.3+1.20.4.jar",
        "url": "https://cdn.modrinth.com/data/P7dR8mSH/versions/BPX6fK06/fabric-api-0.97.3%2B1.20.4.jar",
        "sha512": "ea1e47672a1e0fef7fa3fd7f7b396b5a8fb2c46e6ce33dbc4cc2b8d320bc7b775a0de42a478302419c8063c47fbc18bb2ad7551772f54af8059132ac2cb4f108",
        "version": "0.97.3+1.20.4",
        "license": "Apache-2.0",
    },
    "sodium": {
        "subdir": "game/mods",
        "filename": "sodium-fabric-0.5.8+mc1.20.4.jar",
        "url": "https://cdn.modrinth.com/data/AANobbMI/versions/4GyXKCLd/sodium-fabric-0.5.8%2Bmc1.20.4.jar",
        "sha512": "bd00b956bde1205171e744a6a3780e835fb6928eb667fb2b56467818c979fb1e8c82561380a71a7dbfa1516cd4b6cf9087ca99f1ae066da6d65af2c828b8d554",
        "version": "mc1.20.4-0.5.8",
        "license": "Polyform-Shield-1.0.0",
    },
    "iris": {
        "subdir": "game/mods",
        "filename": "iris-1.7.2+mc1.20.4.jar",
        "url": "https://cdn.modrinth.com/data/YL57xq9U/versions/hq98tuSS/iris-1.7.2%2Bmc1.20.4.jar",
        "sha512": "3c2f88abfa60c7e46c720663511a4f2ac7c4b3f59ce9af8d0d5d2d48b109310aade0128c8e24313ee8ec46094659eac525eed7cecd6d4eb85c0822942b30cc0c",
        "version": "1.7.2+1.20.4",
        "license": "LGPL-3.0-only",
    },
    "rethinking-voxels": {
        "subdir": "game/shaderpacks",
        "filename": "rethinking-voxels_r0.1-beta9.zip",
        "extract_dir": "rethinking-voxels_r0.1-beta9",
        "url": "https://cdn.modrinth.com/data/kmwfVOoi/versions/cpD4esk9/rethinking-voxels_r0.1-beta9.zip",
        "sha512": "1e32f41e67e527c3c60149677a05b61c6d305e440812e29abba745b8ed304954780ca48d58b834c49835790bc3c4d38f37c893c5cbdfea9edc07b72e1dabd296",
        "version": "r0.1-beta9 (OpenGL 4.3+ / Linux & Windows)",
        "license": "Complementary-Agreement",
    },
    "rethinking-voxels-gl41": {
        "subdir": "game/shaderpacks",
        "filename": "rethinking-voxels_beta18d.zip",
        "extract_dir": "rethinking-voxels_beta18d",
        "url": "https://cdn.modrinth.com/data/kmwfVOoi/versions/KgJHr8Dp/rethinking-voxels_beta18d.zip",
        "sha512": "d3f9307233abe5eceb2586eaa8a0cb9676928fd7ca8fec29c41f71cc1d7244e6d7c9f8e0a65abf2e33dbaa6013671bef761a3f7050c0a8d94b2227210bb4b185",
        "version": "beta18d (OpenGL 4.1 / macOS Apple Silicon compatible)",
        "license": "Complementary-Agreement",
    },
    "modernarch": {
        "subdir": "game/resourcepacks",
        "filename": "ModernArch R304 [1.20.3-1.21.2] [128x].zip",
        "url": "https://cdn.modrinth.com/data/J4cajZTT/versions/35IyPTHL/ModernArch%20R304%20%5B1.20.3-1.21.2%5D%20%5B128x%5D.zip",
        "sha512": "9f8ef38943113a84c5d940d5f65e737d795decd6b0b65b96a4176be853bd3bbe942128fe741fc488975e7cb727dcf34d63f18d7024e7a8c02dc4435a9234f290",
        "version": "R304 (128x)",
        "license": "All-Rights-Reserved",
    },
}


def detect_platform() -> tuple[str, str]:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        mc_os = "osx"
    elif sys_name == "windows":
        mc_os = "windows"
    else:
        mc_os = "linux"

    machine = platform.machine().lower()
    if machine in ("arm64", "aarch64"):
        arch = "arm64"
    elif machine in ("x86_64", "amd64"):
        arch = "x86_64"
    else:
        arch = machine
    return mc_os, arch


def find_java17() -> str:
    env_java = os.environ.get("MINECRAFT_JAVA_BIN")
    if env_java and Path(env_java).exists():
        return env_java
    candidates = [
        "/opt/homebrew/opt/openjdk@17/bin/java",
        "/usr/local/opt/openjdk@17/bin/java",
        "/usr/lib/jvm/java-17-openjdk-amd64/bin/java",
        "/usr/lib/jvm/java-17-openjdk-arm64/bin/java",
        shutil.which("java") or "",
    ]
    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    raise RuntimeError(
        "Java 17 runtime not found. Install OpenJDK 17 or set MINECRAFT_JAVA_BIN."
    )


def fetch_json(url: str) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def verify_hash(path: Path, expected: str, algo: str) -> bool:
    if not path.exists():
        return False
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected.lower()


def download_file(
    url: str,
    dest: Path,
    expected_hash: str | None = None,
    hash_algo: str = "sha1",
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if expected_hash and verify_hash(dest, expected_hash, hash_algo):
        return dest
    if not expected_hash and dest.exists() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 256)

    if expected_hash and not verify_hash(tmp, expected_hash, hash_algo):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Checksum mismatch ({hash_algo}) for {dest.name} from {url}")
    tmp.replace(dest)
    return dest


def rules_allow(rules: list[dict[str, Any]] | None, mc_os: str, arch: str) -> bool:
    if not rules:
        return True
    allowed = False
    for rule in rules:
        action = rule.get("action") == "allow"
        os_cond = rule.get("os")
        if os_cond is None:
            allowed = action
            continue
        match = True
        if "name" in os_cond and os_cond["name"] != mc_os:
            match = False
        if "arch" in os_cond:
            r_arch = os_cond["arch"]
            if r_arch == "x86" and arch != "x86":
                match = False
            elif r_arch in ("arm64", "aarch64") and arch != "arm64":
                match = False
            elif r_arch in ("x86_64", "amd64") and arch != "x86_64":
                match = False
        if match:
            allowed = action
    return allowed


def maven_coord_to_relpath(coord: str) -> str:
    parts = coord.split(":")
    group, artifact, version = parts[0], parts[1], parts[2]
    classifier = parts[3] if len(parts) > 3 else None
    jar_name = f"{artifact}-{version}-{classifier}.jar" if classifier else f"{artifact}-{version}.jar"
    return f"{group.replace('.', '/')}/{artifact}/{version}/{jar_name}"


def write_client_configs(
    game_dir: Path,
    shader_pack: str,
    resource_pack: str,
    enable_shaders: bool = True,
    width: int = 1920,
    height: int = 1080,
    overlay_resource_pack: str | None = None,
) -> None:
    game_dir.mkdir(parents=True, exist_ok=True)
    config_dir = game_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    # Vanilla Minecraft options.txt — activates ModernArch 128x, disables focus pause & onboarding
    packs = ["vanilla", "fabric", f"file/{resource_pack}"]
    if overlay_resource_pack:
        packs.append(f"file/{overlay_resource_pack}")
    rp_list = json.dumps(packs)
    options_lines = [
        "version:3700",
        "autoJump:false",
        "ao:true",
        "graphicsMode:1",
        "renderDistance:12",
        "simulationDistance:8",
        "entityDistanceScaling:1.0",
        "maxFps:120",
        "enableVsync:false",
        "fov:0.0",
        "gamma:0.5",
        "guiScale:2",
        "particles:0",
        "renderClouds:true",
        "fullscreen:false",
        "pauseOnLostFocus:false",
        f"overrideWidth:{width}",
        f"overrideHeight:{height}",
        "tutorialStep:none",
        "onboardAccessibility:false",
        "joinedFirstServer:true",
        "skipMultiplayerWarning:true",
        "narrator:0",
        "soundCategory_master:0.0",
        f"resourcePacks:{rp_list}",
        "incompatibleResourcePacks:[]",
    ]
    (game_dir / "options.txt").write_text("\n".join(options_lines) + "\n", encoding="utf-8")

    # Iris Shaders config — activates Rethinking Voxels
    iris_props = [
        "# MineReconstruct Showcase Mode Iris Configuration",
        f"shaderPack={shader_pack}",
        f"enableShaders={'true' if enable_shaders else 'false'}",
        "enableDebugOptions=false",
        "allowUnknownShaders=true",
        "disableUpdateMessage=true",
        "maxShadowRenderDistance=16",
    ]
    (config_dir / "iris.properties").write_text("\n".join(iris_props) + "\n", encoding="utf-8")

    # Sodium options — crisp rendering, no donation prompt
    sodium_opts = {
        "quality": {
            "weather_quality": "FANCY",
            "leaves_quality": "FANCY",
            "enable_vignette": True,
        },
        "advanced": {
            "enable_memory_tracing": False,
            "use_advanced_staging_buffers": True,
            "cpu_render_ahead_limit": 3,
        },
        "performance": {
            "chunk_builder_threads": 0,
            "always_defer_chunk_updates_v2": True,
            "animate_only_visible_textures": True,
            "use_entity_culling": True,
            "use_fog_occlusion": True,
            "use_block_face_culling": True,
            "use_no_error_gles_context": False,
        },
        "notifications": {
            "has_cleared_donation_button": True,
            "has_seen_donation_prompt": True,
        },
    }
    (config_dir / "sodium-options.json").write_text(
        json.dumps(sodium_opts, indent=2) + "\n", encoding="utf-8"
    )


def install(runtime_dir: Path, skip_assets: bool = False) -> dict[str, Any]:
    mc_os, arch = detect_platform()
    java_bin = find_java17()
    print(f"[install] Host: {mc_os}/{arch} | Java: {java_bin}")
    print(f"[install] Target runtime directory: {runtime_dir}")

    versions_dir = runtime_dir / "versions" / MC_VERSION
    libs_dir = runtime_dir / "libraries"
    assets_dir = runtime_dir / "assets"
    game_dir = runtime_dir / "game"
    for d in (
        versions_dir,
        libs_dir,
        assets_dir / "indexes",
        assets_dir / "objects",
        game_dir / "mods",
        game_dir / "shaderpacks",
        game_dir / "resourcepacks",
        game_dir / "screenshots",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Fetch Mojang 1.20.4 version metadata
    print(f"[install] Fetching Mojang version manifest for {MC_VERSION}...")
    manifest = fetch_json("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json")
    v_entry = next((v for v in manifest["versions"] if v["id"] == MC_VERSION), None)
    if not v_entry:
        raise RuntimeError(f"Minecraft {MC_VERSION} not found in Mojang manifest")
    mc_meta = fetch_json(v_entry["url"])
    (versions_dir / f"{MC_VERSION}.json").write_text(json.dumps(mc_meta, indent=2))

    # Download client.jar & server.jar
    client_info = mc_meta["downloads"]["client"]
    client_jar = versions_dir / f"{MC_VERSION}.jar"
    print(f"[install] Downloading Minecraft {MC_VERSION} client.jar...")
    download_file(client_info["url"], client_jar, client_info["sha1"], "sha1")

    server_info = mc_meta["downloads"]["server"]
    server_jar = runtime_dir / "server" / "server.jar"
    exp01_server = RENDERING_DIR.parents[1] / "experiments" / "01_minecraft" / "server" / "server.jar"
    if not server_jar.exists() and exp01_server.exists() and verify_hash(exp01_server, server_info["sha1"], "sha1"):
        server_jar.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exp01_server, server_jar)
        print(f"[install] Reused cached Minecraft {MC_VERSION} server.jar from experiments/01_minecraft")
    else:
        print(f"[install] Downloading Minecraft {MC_VERSION} server.jar...")
        download_file(server_info["url"], server_jar, server_info["sha1"], "sha1")

    # 2. Fetch Fabric Loader profile metadata
    print(f"[install] Fetching Fabric Loader {FABRIC_LOADER_VERSION} profile for {MC_VERSION}...")
    fabric_meta = fetch_json(
        f"https://meta.fabricmc.net/v2/versions/loader/{MC_VERSION}/{FABRIC_LOADER_VERSION}/profile/json"
    )
    (versions_dir / f"fabric-{FABRIC_LOADER_VERSION}.json").write_text(
        json.dumps(fabric_meta, indent=2)
    )

    # 3. Collect & download libraries (Fabric takes precedence over duplicate artifact versions)
    lib_tasks: list[tuple[str, Path, str | None, str]] = []
    seen_coords: dict[str, Path] = {}

    def group_artifact_key(coord: str) -> str:
        parts = coord.split(":")
        classifier = parts[3] if len(parts) > 3 else ""
        return f"{parts[0]}:{parts[1]}:{classifier}"

    # First Fabric libraries
    for lib in fabric_meta["libraries"]:
        coord = lib["name"]
        rel = maven_coord_to_relpath(coord)
        base_url = lib.get("url", "https://maven.fabricmc.net/").rstrip("/")
        url = f"{base_url}/{rel}"
        dest = libs_dir / rel
        key = group_artifact_key(coord)
        seen_coords[key] = dest
        lib_tasks.append((url, dest, lib.get("sha1"), "sha1"))

    # Then Mojang libraries filtered by OS/arch rules
    for lib in mc_meta["libraries"]:
        if not rules_allow(lib.get("rules"), mc_os, arch):
            continue
        artifact = lib.get("downloads", {}).get("artifact")
        if not artifact:
            continue
        coord = lib["name"]
        # Filter macOS/Linux LWJGL native classifier jars to match current arch
        if "natives-" in coord:
            if mc_os == "osx":
                if arch == "arm64" and "natives-macos-arm64" not in coord:
                    continue
                if arch == "x86_64" and "natives-macos-arm64" in coord:
                    continue
            elif mc_os == "linux":
                if arch == "arm64" and "natives-linux-arm64" not in coord:
                    continue
                if arch == "x86_64" and ("arm64" in coord or "arm32" in coord):
                    continue
        key = group_artifact_key(coord)
        if key in seen_coords:
            continue
        dest = libs_dir / artifact["path"]
        seen_coords[key] = dest
        lib_tasks.append((artifact["url"], dest, artifact.get("sha1"), "sha1"))

    print(f"[install] Downloading {len(lib_tasks)} Java & LWJGL libraries...")
    with ThreadPoolExecutor(max_workers=12) as pool:
        futs = [pool.submit(download_file, u, d, h, a) for u, d, h, a in lib_tasks]
        for fut in as_completed(futs):
            fut.result()

    # 4. Download Mojang asset index and objects
    asset_index_info = mc_meta["assetIndex"]
    asset_index_id = asset_index_info["id"]
    asset_index_path = assets_dir / "indexes" / f"{asset_index_id}.json"
    download_file(asset_index_info["url"], asset_index_path, asset_index_info["sha1"], "sha1")
    if not skip_assets:
        asset_index = json.loads(asset_index_path.read_text(encoding="utf-8"))
        objects = asset_index["objects"]
        to_fetch = []
        for obj in objects.values():
            h = obj["hash"]
            dest = assets_dir / "objects" / h[:2] / h
            if not dest.exists() or dest.stat().st_size != obj["size"]:
                to_fetch.append((f"https://resources.download.minecraft.net/{h[:2]}/{h}", dest, h))
        print(f"[install] Syncing Minecraft assets ({len(to_fetch)} missing / {len(objects)} total)...")
        if to_fetch:
            with ThreadPoolExecutor(max_workers=24) as pool:
                futs = [pool.submit(download_file, u, d, h, "sha1") for u, d, h in to_fetch]
                done = 0
                for fut in as_completed(futs):
                    fut.result()
                    done += 1
                    if done % 500 == 0 or done == len(to_fetch):
                        print(f"  assets: {done}/{len(to_fetch)}")

    # 5. Download pinned Modrinth mods, shaderpacks, and resourcepack
    installed_packs: dict[str, dict[str, Any]] = {}
    for slug, info in MODRINTH_ARTIFACTS.items():
        dest = runtime_dir / info["subdir"] / info["filename"]
        print(f"[install] Downloading & verifying {slug} ({info['version']})...")
        download_file(info["url"], dest, info["sha512"], "sha512")
        extract_dir = info.get("extract_dir")
        if extract_dir:
            # Extract shaderpacks to directories to avoid Iris 1.7.2 ZipFileSystem ClosedFileSystemException
            target_dir = dest.parent / extract_dir
            if not (target_dir / "shaders").exists():
                target_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest) as zf:
                    zf.extractall(target_dir)
        installed_packs[slug] = {
            "version": info["version"],
            "filename": info["filename"],
            "extract_dir": extract_dir,
            "path": str(dest.relative_to(runtime_dir)),
            "bytes": dest.stat().st_size,
            "sha512": info["sha512"],
            "license": info["license"],
        }

    # 6. Write client configuration files
    # macOS caps OpenGL at 4.1 (no SSBO/compute shaders), so default to Rethinking Voxels beta18d on osx
    default_shader = (
        MODRINTH_ARTIFACTS["rethinking-voxels-gl41"]["extract_dir"]
        if mc_os == "osx"
        else MODRINTH_ARTIFACTS["rethinking-voxels"]["extract_dir"]
    )
    write_client_configs(
        game_dir=game_dir,
        shader_pack=default_shader,
        resource_pack=MODRINTH_ARTIFACTS["modernarch"]["filename"],
        enable_shaders=True,
    )

    # 7. Save install manifest for launcher
    classpath_entries = [str(p.relative_to(runtime_dir)) for p in seen_coords.values()]
    classpath_entries.append(str(client_jar.relative_to(runtime_dir)))

    install_manifest = {
        "minecraft_version": MC_VERSION,
        "fabric_loader_version": FABRIC_LOADER_VERSION,
        "main_class": fabric_meta["mainClass"],
        "asset_index": asset_index_id,
        "platform": {"os": mc_os, "arch": arch},
        "java_bin": java_bin,
        "game_dir": str(game_dir.relative_to(runtime_dir)),
        "assets_dir": str(assets_dir.relative_to(runtime_dir)),
        "server_jar": str(server_jar.relative_to(runtime_dir)),
        "default_shader_pack": default_shader,
        "classpath": classpath_entries,
        "artifacts": installed_packs,
    }
    manifest_path = runtime_dir / "install_manifest.json"
    manifest_path.write_text(json.dumps(install_manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[install] Complete! Manifest written to {manifest_path}")
    return install_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Install MineReconstruct Showcase Minecraft 1.20.4 client")
    parser.add_argument("--runtime-dir", type=Path, default=DEFAULT_RUNTIME_DIR)
    parser.add_argument("--skip-assets", action="store_true", help="Skip downloading Mojang sound/lang assets")
    args = parser.parse_args()
    install(args.runtime_dir, skip_assets=args.skip_assets)


if __name__ == "__main__":
    main()
