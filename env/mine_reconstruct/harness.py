"""Run the MineReconstruct chat loop with only the task's MCP tools."""

import inspect

from verifiers.v1 import Harness, HarnessConfig
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE, launch_chat_program


def move_checkpoint_images(messages):
    """Keep tool results textual and send the render in the following user turn."""
    start = len(messages)
    while start and messages[start - 1]["role"] == "tool":
        start -= 1

    images = []
    for index in range(start, len(messages)):
        message = messages[index]
        content = message.get("content")
        if not isinstance(content, list):
            continue
        image_parts = [part for part in content if part.get("type") == "image_url"]
        if not image_parts:
            continue
        images.extend(image_parts)
        text = "\n".join(part["text"] for part in content if part.get("type") == "text")
        messages[index] = {**message, "content": text or "See the environment render below."}

    if images:
        messages.append({"role": "user", "content": [
            {"type": "text", "text": "Checkpoint render from the environment. Review it against "
                                     "the reference, refine the build if needed, and submit when ready."},
            *images,
        ]})


def _program_source():
    # Verifiers' bundled chat loop has no tool-result formatting hook. Normalize
    # before the request is recorded so sampling and training see the same images.
    completion = "            completion, messages = await compactor.complete(messages)"
    if CHAT_PROGRAM_SOURCE.count(completion) != 1:
        raise RuntimeError("MineReconstruct requires a compatible Verifiers chat loop")
    loop = CHAT_PROGRAM_SOURCE.replace(completion, "            move_checkpoint_images(messages)\n" + completion)
    return loop.replace("if __name__ == \"__main__\":", inspect.getsource(move_checkpoint_images)
                        + "\n\nif __name__ == \"__main__\":", 1)


class MineReconstructHarness(Harness[HarnessConfig]):
    SUPPORTS_MCP = True
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_TOOL_INTERCEPTION = True

    async def setup(self, runtime):
        await runtime.prepare_uv_script(_program_source(), self.config.resolved_env)

    async def launch(
        self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, tool_interception_url=None,
    ):
        system_prompt, prompt = self.resolve_prompt(data)
        args = []
        if tool_interception_url:
            args.append(f"--tool-interception-url={tool_interception_url}")
        return await launch_chat_program(
            _program_source(), self.config, ctx, trace, runtime, endpoint, secret,
            mcp_urls, system_prompt, prompt, extra_args=args,
            env=self.config.resolved_env, activate=False,
        )
