"""PLE Agent Harness — shim exposing the agent loop for compatibility with the
official repo layout (submission.yaml, serve.py, harness.py, artifacts/).
"""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, List, Optional

try:
    from ple_harness.agent import AgentOrchestra, PLEAgent
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
except ImportError:
    from agent import AgentOrchestra, PLEAgent  # type: ignore[no-redef]
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]

__all__ = ["PLEAgent", "AgentOrchestra", "solve"]


async def solve(
    session: str,
    instruction: str,
    workdir: str,
    send: Optional[Callable[[Dict[str, Any]], Awaitable[Any]]] = None,
    limits: Optional[Dict[str, Any]] = None,
    mcp_servers: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the agent loop on one task (taskbridge-compatible entry point)."""
    registry = MCPToolRegistry()
    register_engineering_tools(registry, workdir)
    register_scientific_tools(registry)

    agent = PLEAgent(registry)

    async def _send(frame: Dict[str, Any]) -> None:
        if send is not None:
            await send(frame)

    final_message = await agent.run(
        _send,
        session,
        instruction,
        workdir,
        limits=limits,
        mcp_servers=mcp_servers,
    )
    return {"status": "done", "session": session, "final_message": final_message}
