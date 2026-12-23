"""MCP tool registry for PLE engineering tasks."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Dict, Optional

ToolHandler = Callable[..., Awaitable[Dict[str, Any]]]


class MCPToolRegistry:
    """Registry of typed MCP tools the PLE agent can invoke inside task containers.

    Mirrors the UniversalDigitalTwinHarness MCPServer pattern (create_twin / get_state /
    run_simulation / validate / teardown / replay_trace) but specialized for civil /
    structural / electrical / mechanical engineering tasks.
    """

    def __init__(self) -> None:
        self._tools: Dict[str, ToolHandler] = {}
        self._schemas: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        handler: ToolHandler,
        input_schema: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._tools[name] = handler
        self._schemas[name] = input_schema or {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }

    def list_tools(self) -> Dict[str, Dict[str, Any]]:
        return {name: {"inputSchema": schema} for name, schema in self._schemas.items()}

    async def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name not in self._tools:
            return {"error": f"unknown tool: {name}"}
        try:
            return await self._tools[name](**arguments)
        except TypeError as exc:
            return {"error": f"tool {name} bad arguments: {exc}"}
        except Exception as exc:  # noqa: BLE001 — surface tool errors to agent
            return {"error": f"tool {name} failed: {exc}"}

    def has(self, name: str) -> bool:
        return name in self._tools
