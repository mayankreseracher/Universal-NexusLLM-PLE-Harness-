"""File system MCP tools for local unit testing (NOT registered by serve.py).

In the official PLE runtime, the harness container must relay all task-container
file operations through the WebSocket `read_file` / `write_file` protocol frames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

try:
    from ple_harness.mcp_tools import MCPToolRegistry
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]


def _safe_resolve(base: Path, rel_path: str) -> Path | None:
    target = (base / rel_path).resolve()
    try:
        target.relative_to(base)
        return target
    except ValueError:
        return None


def register_file_tools(registry: MCPToolRegistry, work_dir: str) -> None:
    base = Path(work_dir).resolve()

    async def file_read(path: str) -> Dict[str, Any]:
        target = _safe_resolve(base, path)
        if target is None:
            return {"error": "path escapes work directory"}
        if not target.exists():
            return {"error": f"file not found: {path}"}
        try:
            content = target.read_text(encoding="utf-8")
            return {"content": content, "size": len(content)}
        except UnicodeDecodeError:
            data = target.read_bytes()
            return {"binary": True, "size": len(data), "hex": data[:64].hex()}

    async def file_write(path: str, content: str) -> Dict[str, Any]:
        target = _safe_resolve(base, path)
        if target is None:
            return {"error": "path escapes work directory"}
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return {"written": True, "bytes": len(content.encode("utf-8")), "path": str(target.relative_to(base))}

    async def file_list(path: str = ".") -> Dict[str, Any]:
        target = _safe_resolve(base, path)
        if target is None:
            return {"error": "path escapes work directory"}
        if not target.exists():
            return {"error": f"directory not found: {path}"}
        entries = [
            {
                "name": child.name,
                "is_dir": child.is_dir(),
                "size": child.stat().st_size if child.is_file() else None,
            }
            for child in sorted(target.iterdir())
        ]
        return {"entries": entries, "path": str(target.relative_to(base))}

    async def file_glob(pattern: str) -> Dict[str, Any]:
        matches = []
        for p in base.glob(pattern):
            try:
                p.resolve().relative_to(base)
                matches.append(str(p.relative_to(base)))
            except ValueError:
                continue
        return {"matches": sorted(matches)}

    registry.register("file_read", file_read, {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]})
    registry.register("file_write", file_write, {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]})
    registry.register("file_list", file_list, {"type": "object", "properties": {"path": {"type": "string"}}})
    registry.register("file_glob", file_glob, {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]})
