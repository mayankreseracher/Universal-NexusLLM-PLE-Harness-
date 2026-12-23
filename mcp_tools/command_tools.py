"""Command execution MCP tools for local testing (NOT registered by serve.py).

In the official PLE runtime, shell execution goes exclusively over the WebSocket
`exec` protocol frame so commands run inside the isolated task container.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path
from typing import Any, Dict

try:
    from ple_harness.mcp_tools import MCPToolRegistry
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]


def register_command_tools(registry: MCPToolRegistry, work_dir: str) -> None:
    base = Path(work_dir).resolve()

    async def command_run(
        command: str,
        timeout: float = 60.0,
        cwd: str = ".",
    ) -> Dict[str, Any]:
        """Run a shell command inside the local work directory."""
        run_cwd = (base / cwd).resolve()
        try:
            run_cwd.relative_to(base)
        except ValueError:
            return {"exit_code": -1, "stdout": "", "stderr": "cwd escapes work directory", "timed_out": False}
        if not run_cwd.exists():
            return {"exit_code": -1, "stdout": "", "stderr": f"cwd not found: {cwd}", "timed_out": False}

        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(run_cwd),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
                return {
                    "exit_code": -1,
                    "stdout": "",
                    "stderr": f"command timed out after {timeout}s",
                    "timed_out": True,
                }
            return {
                "exit_code": proc.returncode or 0,
                "stdout": stdout.decode("utf-8", errors="replace"),
                "stderr": stderr.decode("utf-8", errors="replace"),
                "timed_out": False,
            }
        except Exception as exc:  # noqa: BLE001
            return {"exit_code": -1, "stdout": "", "stderr": str(exc), "timed_out": False}

    async def command_which(tool: str) -> Dict[str, Any]:
        path = shutil.which(tool)
        return {"tool": tool, "path": path, "found": path is not None}

    registry.register(
        "command_run",
        command_run,
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout": {"type": "number", "default": 60.0},
                "cwd": {"type": "string", "default": "."},
            },
            "required": ["command"],
        },
    )
    registry.register(
        "command_which",
        command_which,
        {"type": "object", "properties": {"tool": {"type": "string"}}, "required": ["tool"]},
    )
