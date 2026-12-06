"""Experiment 3: Voyager architecture audit & sandboxed procedural construction benchmark."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
VOYAGER_DIR = EXP_DIR / "voyager_src"


def audit_voyager_repo() -> dict:
    if not VOYAGER_DIR.exists():
        return {"present": False, "note": "Clone MineDojo/Voyager into voyager_src to re-run audit."}

    pkg_json = json.loads(
        (VOYAGER_DIR / "voyager" / "env" / "mineflayer" / "package.json").read_text()
    )
    setup_py = (VOYAGER_DIR / "setup.py").read_text() if (VOYAGER_DIR / "setup.py").exists() else ""
    primitives_dir = VOYAGER_DIR / "voyager" / "control_primitives"
    primitives = sorted(p.name for p in primitives_dir.glob("*.js"))

    index_js = (VOYAGER_DIR / "voyager" / "env" / "mineflayer" / "index.js").read_text()
    bridge_py = (VOYAGER_DIR / "voyager" / "env" / "bridge.py").read_text()
    skill_py = (VOYAGER_DIR / "voyager" / "agents" / "skill.py").read_text()

    return {
        "present": True,
        "node_dependencies_snapshot": {
            k: pkg_json["dependencies"].get(k)
            for k in (
                "mineflayer",
                "mineflayer-pathfinder",
                "minecraft-data",
                "prismarine-block",
                "prismarine-viewer",
                "express",
            )
        },
        "control_primitives_files": primitives,
        "uses_raw_eval_in_host_node": 'eval("(async () => {"' in index_js,
        "single_global_bot_per_node_process": "let bot = null;" in index_js,
        "hardcoded_survival_return_items": "function returnItems()" in index_js,
        "has_line_mapped_error_formatter": "function handleError(err)" in index_js,
        "bridge_uses_http_express": 'requests.post(' in bridge_py and '/step' in bridge_py,
        "skill_library_uses_legacy_langchain_chroma": "from langchain.vectorstores import Chroma" in skill_py,
        "requires_fabric_client_or_lan_port": "azure_login" in bridge_py,
        "python_setup_preview_lines": [line.strip() for line in setup_py.splitlines() if "install_requires" in line or "langchain" in line or "chromadb" in line][:10],
    }


def main() -> None:
    audit = audit_voyager_repo()
    sandbox_out = subprocess.check_output(
        ["node", str(EXP_DIR / "procedural_sandbox.mjs")],
        cwd=EXP_DIR,
        text=True,
    )
    sandbox_results = json.loads(sandbox_out)

    results = {
        "voyager_source_audit": audit,
        "sandboxed_procedural_prototype": sandbox_results,
        "reuse_assessment": {
            "reuse_directly": [],
            "adapt_pattern": [
                "Python <-> Node.js localhost HTTP JSON bridge (Express / Fastify) with per-episode port isolation",
                "Line-mapped stack trace formatting for LLM code execution feedback",
                "Code-as-action procedural macros (replace raw eval() with node:vm or Python AST-checked DSL + strict bounds/budget wrapper)",
                "Modular observation collector registry (swap survival obs for bounded voxel summaries + camera renders)",
            ],
            "reject_for_minereconstruct": [
                "Voyager control_primitives (survival-only: mineBlock, craftItem, killMob, smeltItem, useChest, survival placeItem)",
                "Unbounded host eval() and single-global-bot index.js",
                "Fabric client + LAN launcher (replace with headless dedicated server)",
                "Cross-episode ChromaDB SkillManager during RL training (violates rollout independence; optional only for inference-time baselines)",
                "Pinned 2023 npm/LangChain v0 dependencies",
            ],
        },
    }
    (EXP_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
