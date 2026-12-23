"""PLE Agent Harness — WebSocket server implementing official PLE Serve Protocol v1.

Works identically in BOTH layouts:
  1. Nested inside NexusLLM:   python -m ple_harness.serve
  2. Standalone repo root:     /opt/harness/venv/bin/python {src}/serve.py

Per google-research/ple docs/protocol.md:
  - Listens on 0.0.0.0:$PORT within 120s of startup.
  - Max WebSocket frame size: 16 MiB (required for 10 MB base64 file transfers).
  - Never touches the task container filesystem directly; all file/command/MCP
    operations relay via `exec`, `read_file`, `write_file`, `http`.
  - Emits only valid one-way frames: `log`, `usage`, `done`, `error`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import websockets

_HERE = Path(__file__).resolve().parent
if _HERE.name == "ple_harness" and (_HERE.parent / "ple_harness" / "protocol.py").exists():
    if str(_HERE.parent) not in sys.path:
        sys.path.insert(0, str(_HERE.parent))
else:
    if str(_HERE) not in sys.path:
        sys.path.insert(0, str(_HERE))

try:
    from ple_harness.agent import PLEAgent
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.protocol import MAX_FRAME_BYTES, TaskSession
except ImportError:
    from agent import PLEAgent  # type: ignore[no-redef]
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
    from protocol import MAX_FRAME_BYTES, TaskSession  # type: ignore[no-redef]


_LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("ple_harness.serve")


class PLEHarnessServer:
    """WebSocket server creating an isolated TaskSession and PLEAgent per connection."""

    def __init__(self, host: str = "0.0.0.0", port: Optional[int] = None) -> None:
        self.host = host
        self.port = port if port is not None else int(os.environ.get("PORT", "8765"))
        self.registry = MCPToolRegistry()
        register_engineering_tools(self.registry, os.environ.get("PLE_WORK_DIR", "/workspace"))
        register_scientific_tools(self.registry)

    async def _run_task(self, session: TaskSession) -> None:
        agent = PLEAgent(tool_registry=self.registry)
        try:
            await agent.run_session(session)
        except asyncio.CancelledError:
            logger.info("Task %s cancelled", session.session_id)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Unhandled error running task %s", session.session_id)
            await session.send_error(f"Unhandled harness error: {type(exc).__name__}: {exc}")

    async def handler(self, websocket: Any) -> None:
        remote = getattr(websocket, "remote_address", "unknown")
        logger.info("Harness WebSocket connected from %s", remote)

        session: Optional[TaskSession] = None
        task_handle: Optional[asyncio.Task[None]] = None

        async def _send_raw(encoded: str) -> None:
            await websocket.send(encoded)

        try:
            async for raw in websocket:
                try:
                    msg = json.loads(raw)
                except (TypeError, json.JSONDecodeError) as exc:
                    logger.warning("Ignoring malformed incoming frame: %s", exc)
                    continue

                if not isinstance(msg, dict):
                    logger.warning("Ignoring non-object incoming frame")
                    continue

                ftype = msg.get("type")
                if ftype == "task":
                    if session is not None:
                        logger.warning("Ignoring duplicate task frame on active connection")
                        continue
                    sid = str(msg.get("session") or uuid.uuid4().hex)
                    instruction = str(msg.get("instruction") or "")
                    workdir = str(msg.get("workdir") or os.environ.get("PLE_WORK_DIR", "/workspace"))
                    limits = msg.get("limits") if isinstance(msg.get("limits"), dict) else {}
                    mcp_servers = msg.get("mcp_servers") if isinstance(msg.get("mcp_servers"), list) else []

                    logger.info("Received task %s (workdir=%s, mcp=%d): %s", sid, workdir, len(mcp_servers), instruction[:120])
                    session = TaskSession(
                        send_raw=_send_raw,
                        session_id=sid,
                        instruction=instruction,
                        workdir=workdir,
                        limits=limits,
                        mcp_servers=mcp_servers,
                    )
                    task_handle = asyncio.create_task(self._run_task(session))
                elif ftype == "result":
                    if session is not None:
                        session.handle_result(msg)
                else:
                    logger.warning("Ignoring unknown incoming frame type: %r", ftype)
        except websockets.ConnectionClosed:
            logger.info("WebSocket connection closed (%s)", remote)
        finally:
            if session is not None:
                session.close("WebSocket connection closed")
            if task_handle is not None and not task_handle.done():
                task_handle.cancel()
                try:
                    await task_handle
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def run_forever(self) -> None:
        stop = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                loop.add_signal_handler(sig, stop.set)
            except (NotImplementedError, RuntimeError):
                pass

        async with websockets.serve(
            self.handler,
            self.host,
            self.port,
            max_size=MAX_FRAME_BYTES,
            ping_interval=30,
            ping_timeout=120,
        ):
            logger.info("PLE harness server listening on %s:%d (max_frame=%d)", self.host, self.port, MAX_FRAME_BYTES)
            await stop.wait()


def main() -> None:
    server = PLEHarnessServer()
    try:
        asyncio.run(server.run_forever())
    except KeyboardInterrupt:
        logger.info("Shutting down PLE harness server")


if __name__ == "__main__":
    main()
