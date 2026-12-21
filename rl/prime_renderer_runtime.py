"""Resolve the browser runtime for the hosted evaluation renderer."""

from __future__ import annotations

import fcntl
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile



def _missing_libraries(chrome: str, env: dict[str, str]) -> list[str]:
    result = subprocess.run(["ldd", chrome], env=env, capture_output=True, text=True, check=True)
    return re.findall(r"^\s*(\S+)\s*=>\s*not found", result.stdout, re.MULTILINE)


def _linux_browser_environment(chrome: str, env: dict[str, str], cache: Path) -> dict[str, str]:
    root = cache / "libraries"
    paths = [str(path) for path in sorted(root.glob("usr/lib/*-linux-gnu")) if path.is_dir()]
    paths.extend(str(path) for path in sorted(root.glob("lib/*-linux-gnu")) if path.is_dir())
    if paths:
        env = {**env, "LD_LIBRARY_PATH": os.pathsep.join([
            *paths, *filter(None, [env.get("LD_LIBRARY_PATH", "")]),
        ])}
    missing = _missing_libraries(chrome, env)
    if not missing:
        return env

    # Ask the same Playwright release which apt packages it would install, then
    # download and unpack that dependency closure into our own cache instead.
    apt_dir = cache / "apt"
    for name in ("lists/partial", "archives/partial"):
        (apt_dir / name).mkdir(parents=True, exist_ok=True)
    apt_config = apt_dir / "apt.conf"
    apt_config.write_text(
        f'Dir::State::lists "{apt_dir / "lists"}";\n'
        f'Dir::Cache::archives "{apt_dir / "archives"}";\n'
        'Dir::Cache::pkgcache "";\n'
        'Dir::Cache::srcpkgcache "";\n'
        'Dir::Etc::parts "/dev/null";\n'
    )
    apt_env = {**os.environ, "APT_CONFIG": str(apt_config), "LC_ALL": "C"}
    subprocess.run(["apt-get", "update"], env=apt_env, check=True, timeout=90)
    chromium_deps = subprocess.run(
        [sys.executable, "-m", "playwright", "install-deps", "--dry-run", "chromium"],
        env=apt_env, capture_output=True, text=True, timeout=45,
    )
    report = re.search(r"^Missing system dependencies \(\d+\):\s*\n((?:  [^\n]+\n?)+)",
                       chromium_deps.stdout, re.MULTILINE)
    packages = report.group(1).split() if report else []
    if not packages or not all(re.fullmatch(r"[a-z0-9][a-z0-9+.:~-]*", name) for name in packages):
        raise RuntimeError(
            f"Could not resolve Chromium packages for {', '.join(missing)}: "
            f"{chromium_deps.stderr[-500:]}"
        )
    with tempfile.TemporaryDirectory(dir=cache, prefix="deb-") as directory:
        for offset in range(0, len(packages), 25):
            subprocess.run(
                ["apt-get", "download", *packages[offset:offset + 25]],
                cwd=directory, env=apt_env, check=True, timeout=120,
            )
        root.mkdir(exist_ok=True)
        for package in sorted(Path(directory).glob("*.deb")):
            subprocess.run(["dpkg-deb", "-x", str(package), str(root)], check=True, timeout=30)

    paths = [str(path) for pattern in ("usr/lib/*-linux-gnu", "lib/*-linux-gnu")
             for path in sorted(root.glob(pattern)) if path.is_dir()]
    env = {**env, "LD_LIBRARY_PATH": os.pathsep.join(dict.fromkeys([
        *paths, *filter(None, env.get("LD_LIBRARY_PATH", "").split(os.pathsep)),
    ]))}
    missing = _missing_libraries(chrome, env)
    if missing:
        raise RuntimeError(f"Chromium still lacks shared libraries: {', '.join(missing)}")
    return env

def renderer_runtime() -> tuple[str, dict[str, str]]:
    """Use local Chrome when installed, otherwise install the pinned Playwright browser."""
    env = os.environ.copy()
    paths = (
        env.get("CHROME_PATH"),
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/usr/bin/google-chrome",
        "/usr/bin/chromium",
    )
    chrome = next((path for path in paths if path and Path(path).is_file()), None)
    node = shutil.which("node")
    if chrome and node:
        env["CHROME_PATH"] = chrome
        return node, env

    import playwright
    from playwright.sync_api import sync_playwright

    node = node or str(Path(playwright.__file__).parent / "driver" / "node")
    if not chrome:
        cache = Path(tempfile.gettempdir()) / f"mine-reconstruct-chromium-{os.getuid()}"
        cache.mkdir(mode=0o700, exist_ok=True)
        with (cache / "install.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with sync_playwright() as client:
                chrome = client.chromium.executable_path
            if not Path(chrome).is_file():
                subprocess.run(
                    [sys.executable, "-m", "playwright", "install", "chromium", "--no-shell"],
                    check=True, timeout=180,
                )
            if sys.platform == "linux" and shutil.which("ldd"):
                env = _linux_browser_environment(chrome, env, cache)
    env["CHROME_PATH"] = chrome
    return node, env
