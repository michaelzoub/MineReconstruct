"""Configure local Minecraft 26.3 client with Fabric 0.20.1, Sodium, Iris,
Rethinking Voxels shaderpack, and ModernArch architectural resource pack.
"""

from __future__ import annotations

import json
import pathlib
import urllib.parse
import urllib.request

MC_DIR = pathlib.Path.home() / "Library" / "Application Support" / "minecraft"
MC_VERSION = "26.3"
FABRIC_LOADER = "0.20.1"
UA = {"User-Agent": "MineReconstruct/0.1"}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def download(url: str, dest: pathlib.Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size} bytes)")
        return
    print(f"  [downloading] {dest.name} <- {url}")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    dest.write_bytes(data)
    print(f"  [saved] {dest.name} ({len(data)} bytes)")


def maven_rel_path(coord: str) -> str:
    group, artifact, version = coord.split(":")[:3]
    return f"{group.replace('.', '/')}/{artifact}/{version}/{artifact}-{version}.jar"


def main() -> None:
    if not (MC_DIR / "versions" / MC_VERSION / f"{MC_VERSION}.jar").exists():
        raise FileNotFoundError(f"Expected vanilla Minecraft {MC_VERSION} in {MC_DIR}")

    # 1. Install Fabric Loader profile JSON + Maven libraries
    profile_id = f"fabric-loader-{FABRIC_LOADER}-{MC_VERSION}"
    profile_url = f"https://meta.fabricmc.net/v2/versions/loader/{MC_VERSION}/{FABRIC_LOADER}/profile/json"
    print(f"[setup] Fetching Fabric profile {profile_id}...")
    profile_json = get_json(profile_url)

    ver_dir = MC_DIR / "versions" / profile_id
    ver_dir.mkdir(parents=True, exist_ok=True)
    (ver_dir / f"{profile_id}.json").write_text(json.dumps(profile_json, indent=2) + "\n")

    print(f"[setup] Downloading {len(profile_json['libraries'])} Fabric libraries...")
    for lib in profile_json["libraries"]:
        rel = maven_rel_path(lib["name"])
        base = lib.get("url", "https://maven.fabricmc.net/").rstrip("/")
        download(f"{base}/{rel}", MC_DIR / "libraries" / rel)

    # 2. Download Iris + exact required Sodium version + Fabric API
    mods_dir = MC_DIR / "mods"
    mods_dir.mkdir(parents=True, exist_ok=True)

    iris_ver = get_json(
        f"https://api.modrinth.com/v2/project/iris/version?loaders=%5B%22fabric%22%5D&game_versions=%5B%22{MC_VERSION}%22%5D"
    )[0]
    sodium_ver_id = None
    for dep in iris_ver.get("dependencies", []):
        if dep.get("project_id") == "AANobbMI" and dep.get("version_id"):
            sodium_ver_id = dep["version_id"]
    if sodium_ver_id:
        sodium_ver = get_json(f"https://api.modrinth.com/v2/version/{sodium_ver_id}")
    else:
        sodium_ver = get_json(
            f"https://api.modrinth.com/v2/project/sodium/version?loaders=%5B%22fabric%22%5D&game_versions=%5B%22{MC_VERSION}%22%5D"
        )[0]
    fapi_ver = get_json(
        f"https://api.modrinth.com/v2/project/fabric-api/version?loaders=%5B%22fabric%22%5D&game_versions=%5B%22{MC_VERSION}%22%5D"
    )[0]

    print("[setup] Downloading Fabric mods (Sodium, Iris, Fabric API)...")
    for ver in (sodium_ver, iris_ver, fapi_ver):
        f = ver["files"][0]
        download(f["url"], mods_dir / f["filename"])

    # 3. Download Rethinking Voxels shaderpack
    rv_ver = get_json("https://api.modrinth.com/v2/project/rethinking-voxels/version")[0]
    rv_file = rv_ver["files"][0]
    shader_dir = MC_DIR / "shaderpacks"
    shader_dir.mkdir(parents=True, exist_ok=True)
    print("[setup] Downloading Rethinking Voxels shaderpack...")
    download(rv_file["url"], shader_dir / rv_file["filename"])

    # Configure Iris to enable Rethinking Voxels
    cfg_dir = MC_DIR / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    iris_props = cfg_dir / "iris.properties"
    iris_props.write_text(
        "#MineReconstruct Iris Configuration\n"
        f"shaderPack={rv_file['filename']}\n"
        "enableShaders=true\n"
        "allowUnknownShaders=false\n"
        "enableDebugOptions=false\n"
        "maxShadowRenderDistance=16\n"
    )
    print(f"[setup] Configured {iris_props} -> shaderPack={rv_file['filename']}")

    # 4. Download ModernArch architectural resource pack
    ma_ver = get_json(
        f"https://api.modrinth.com/v2/project/modernarch/version?game_versions=%5B%22{MC_VERSION}%22%5D"
    )[0]
    ma_file = ma_ver["files"][0]
    rp_dir = MC_DIR / "resourcepacks"
    rp_dir.mkdir(parents=True, exist_ok=True)
    print("[setup] Downloading ModernArch architectural resource pack...")
    download(ma_file["url"], rp_dir / ma_file["filename"])

    # Enable ModernArch in options.txt
    opts_path = MC_DIR / "options.txt"
    rp_entry = f'resourcePacks:["vanilla","file/{ma_file["filename"]}"]'
    if opts_path.exists():
        lines = opts_path.read_text().splitlines()
        new_lines = []
        found_rp = False
        found_incompat = False
        for ln in lines:
            if ln.startswith("resourcePacks:"):
                new_lines.append(rp_entry)
                found_rp = True
            elif ln.startswith("incompatibleResourcePacks:"):
                new_lines.append("incompatibleResourcePacks:[]")
                found_incompat = True
            else:
                new_lines.append(ln)
        if not found_rp:
            new_lines.append(rp_entry)
        if not found_incompat:
            new_lines.append("incompatibleResourcePacks:[]")
        opts_path.write_text("\n".join(new_lines) + "\n")
    else:
        opts_path.write_text(f"{rp_entry}\nincompatibleResourcePacks:[]\n")
    print(f"[setup] Enabled ModernArch in {opts_path}")

    # 5. Register Fabric profile in launcher_profiles.json
    lp_path = MC_DIR / "launcher_profiles.json"
    if lp_path.exists():
        lp = json.loads(lp_path.read_text())
        lp.setdefault("profiles", {})["minereconstruct-fabric-26-3"] = {
            "created": "2026-12-06T12:00:00.000Z",
            "icon": "Bookshelf",
            "lastUsed": "2026-12-06T12:00:00.000Z",
            "lastVersionId": profile_id,
            "name": "MineReconstruct (Fabric 26.3 + Iris)",
            "type": "custom",
        }
        lp_path.write_text(json.dumps(lp, indent=2) + "\n")
        print(f"[setup] Registered profile '{profile_id}' in {lp_path}")

    summary = {
        "mc_version": MC_VERSION,
        "fabric_profile": profile_id,
        "sodium": sodium_ver["files"][0]["filename"],
        "iris": iris_ver["files"][0]["filename"],
        "fabric_api": fapi_ver["files"][0]["filename"],
        "shaderpack": rv_file["filename"],
        "resourcepack": ma_file["filename"],
    }
    print("[setup] COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
