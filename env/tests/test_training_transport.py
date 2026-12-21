"""Offline MCP regressions. No sockets, model calls, hosted jobs or evaluation data."""
import asyncio
import json
from pathlib import Path
import tomllib

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp.shared.exceptions import MCPError
from verifiers.v1.configs.agent import AgentConfig
from verifiers.v1.interception import requires_tunnel
from verifiers.v1.runtimes import runtime_is_local

from mine_reconstruct.config import MineReconstructTaskConfig
from mine_reconstruct.taskset import MineReconstructTask


def training_tools():
    path = Path(__file__).resolve().parents[2] / "rl/prime-fidelity.toml"
    env = tomllib.loads(path.read_text())["orchestrator"]["train"]["source"][0]["env"]
    agent = AgentConfig.model_validate(env["agent"])
    config = MineReconstructTaskConfig.model_validate(env["taskset"]["task"])
    tools = MineReconstructTask.toolsets(config)
    assert requires_tunnel(False, [t.config for t in tools])  # prior remote harness
    assert not requires_tunnel(runtime_is_local(agent.runtime), [t.config for t in tools])
    assert len(tools) == 1 and not tools[0].config.url
    return tools[0]


async def exercise():
    tools = training_tools()
    # In-memory equivalent of Verifiers' rollout-scoped state channel.
    state = tools.state.model_dump_json()

    async def pull():
        return tools._state_cls.model_validate_json(state)

    async def push(before):
        nonlocal state
        state = tools.state.model_dump_json()

    tools._pull_state, tools._push_state = pull, push
    server = MCPServer("mc")
    tools.register(server)
    app = server.streamable_http_app(json_response=True, stateless_http=True)
    drop = False

    async def transport(scope, receive, send):
        if drop and scope["method"] == "POST":
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b"Tunnel Not Found"})
            return
        await app(scope, receive, send)

    async with app.router.lifespan_context(app):
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=transport)) as http:
            url = "http://127.0.0.1:8888/mcp"
            async with Client(streamable_http_client(url, http_client=http)) as client:
                names = {t.name for t in (await client.list_tools()).tools}
                assert {"set_block", "inspect_world", "submit", "search_materials"} <= names
                assert not {"bash", "edit"} & names
                args = dict(x=1, y=1, z=1, block_state="stone")
                drop = True
                try:
                    await client.call_tool("set_block", args)
                except MCPError as error:
                    assert "Not Found" in str(error)
                else:
                    raise AssertionError("Expected the SDK to surface the tunnel 404")
                assert not (await pull()).blocks
                drop = False
                lookup = await client.call_tool("search_materials", {"query": "concrete"})
                assert json.loads(lookup.content[0].text)["matches"][0] == "white_concrete"
                for name, params in [("set_block", args), ("inspect_world", {}), ("submit", {})]:
                    reply = await client.call_tool(name, params)
                    assert not reply.is_error
                    assert json.loads(reply.content[0].text)["block_count"] == 1
                final = await pull()
                assert final.submitted and final.frozen and final.tool_calls == 4


def test_training_transport():
    asyncio.run(asyncio.wait_for(exercise(), 10))
