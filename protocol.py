"""Official PLE Serve Protocol v1 transport, validation, and MCP HTTP relay.

Per google-research/ple docs/protocol.md:
  - Harness listens on 0.0.0.0:$PORT as a WebSocket server (within 120s).
  - UTF-8 JSON text frames, max 16 MiB per frame.
  - Evaluator -> Harness:
      task   {type, protocol, session, instruction, workdir, limits, mcp_servers}
      result {type, id, ok, result|error}
  - Harness -> Evaluator requests (max 8 concurrent, id <= 128 chars):
      exec       {type, id, command, timeout_sec?}
      read_file  {type, id, path}
      write_file {type, id, path, content_b64, append?}
      http       {type, id, method, url, headers?, body_b64?, timeout_sec?}
  - Harness -> Evaluator one-way messages (no reply slot):
      log   {type, text}
      usage {type, model, input_tokens, output_tokens, cache_read_tokens?}
      done  {type, final_message}
      error {type, message}

Unknown frame types count as malformed frames; >20 malformed frames or any frame
>16 MiB terminates the task early as a harness fault. This module validates
every outgoing frame before transmission and never emits non-protocol frames.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import posixpath
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger("ple_harness.protocol")

PROTOCOL_VERSION = 1
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB WebSocket frame limit
MAX_FILE_BYTES = 10_000_000  # 10 MB per read_file/write_file frame
WRITE_CHUNK_BYTES = 6 * 1024 * 1024  # 6 MiB raw (~8 MiB base64) per chunk
MAX_CONCURRENT_REQUESTS = 8
MAX_ID_LEN = 128
MAX_OUTPUT_BYTES = 100 * 1024
MAX_LOG_CHARS = 8000

REQUEST_TYPES = frozenset({"exec", "read_file", "write_file", "http"})
ONE_WAY_TYPES = frozenset({"log", "usage", "done", "error"})
CLIENT_FRAME_TYPES = REQUEST_TYPES | ONE_WAY_TYPES

SendTextFn = Callable[[str], Awaitable[Any]]


class ProtocolError(ValueError):
    """Raised when an outgoing frame violates PLE Serve Protocol v1."""


def resolve_task_path(workdir: str, path: str) -> str:
    """Resolve a path inside the Linux task container using POSIX semantics."""
    raw = (path or "").strip()
    wd = (workdir or "/workspace").strip() or "/workspace"
    if not raw:
        return wd
    if raw.startswith("/"):
        return posixpath.normpath(raw)
    return posixpath.normpath(posixpath.join(wd, raw))


def validate_outgoing_frame(frame: Dict[str, Any]) -> str:
    """Validate a harness->evaluator frame and return its UTF-8 JSON encoding."""
    if not isinstance(frame, dict):
        raise ProtocolError("frame must be a JSON object")

    ftype = frame.get("type")
    if ftype not in CLIENT_FRAME_TYPES:
        raise ProtocolError(f"unsupported outgoing frame type: {ftype!r}")

    if ftype in REQUEST_TYPES:
        rid = frame.get("id")
        if not isinstance(rid, str) or not rid or len(rid) > MAX_ID_LEN:
            raise ProtocolError(f"invalid request id: {rid!r}")

    if ftype == "exec":
        cmd = frame.get("command")
        if not isinstance(cmd, str) or not cmd.strip() or "\x00" in cmd:
            raise ProtocolError("exec requires non-empty command without NUL bytes")
        if "timeout_sec" in frame:
            t = frame["timeout_sec"]
            if not isinstance(t, (int, float)) or t <= 0:
                raise ProtocolError("exec timeout_sec must be a positive number")

    elif ftype == "read_file":
        path = frame.get("path")
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ProtocolError("read_file requires non-empty path without NUL bytes")

    elif ftype == "write_file":
        path = frame.get("path")
        content_b64 = frame.get("content_b64")
        if not isinstance(path, str) or not path or "\x00" in path:
            raise ProtocolError("write_file requires non-empty path without NUL bytes")
        if not isinstance(content_b64, str):
            raise ProtocolError("write_file requires string content_b64")
        try:
            decoded = base64.b64decode(content_b64, validate=True)
        except Exception as exc:
            raise ProtocolError(f"write_file invalid base64: {exc}") from exc
        if len(decoded) > MAX_FILE_BYTES:
            raise ProtocolError(
                f"write_file payload {len(decoded)} bytes exceeds limit {MAX_FILE_BYTES}"
            )
        if "append" in frame and not isinstance(frame["append"], bool):
            raise ProtocolError("write_file append must be boolean")

    elif ftype == "http":
        method = frame.get("method")
        url = frame.get("url")
        if not isinstance(method, str) or not method.strip():
            raise ProtocolError("http requires non-empty method")
        if not isinstance(url, str) or not url.strip() or "\x00" in url:
            raise ProtocolError("http requires non-empty url without NUL bytes")
        if "body_b64" in frame and frame["body_b64"] is not None:
            if not isinstance(frame["body_b64"], str):
                raise ProtocolError("http body_b64 must be a string")
            try:
                base64.b64decode(frame["body_b64"], validate=True)
            except Exception as exc:
                raise ProtocolError(f"http invalid body_b64: {exc}") from exc

    elif ftype == "log":
        if not isinstance(frame.get("text"), str):
            raise ProtocolError("log requires string text")

    elif ftype == "usage":
        if not isinstance(frame.get("model"), str) or not frame["model"]:
            raise ProtocolError("usage requires non-empty model string")
        for key in ("input_tokens", "output_tokens"):
            val = frame.get(key)
            if not isinstance(val, int) or val < 0:
                raise ProtocolError(f"usage {key} must be a non-negative integer")
        if "cache_read_tokens" in frame:
            val = frame["cache_read_tokens"]
            if not isinstance(val, int) or val < 0:
                raise ProtocolError("usage cache_read_tokens must be a non-negative integer")

    elif ftype == "done":
        if not isinstance(frame.get("final_message"), str):
            raise ProtocolError("done requires string final_message")

    elif ftype == "error":
        if not isinstance(frame.get("message"), str):
            raise ProtocolError("error requires string message")

    encoded = json.dumps(frame, ensure_ascii=False)
    byte_len = len(encoded.encode("utf-8"))
    if byte_len > MAX_FRAME_BYTES:
        raise ProtocolError(
            f"encoded frame size {byte_len} bytes exceeds limit {MAX_FRAME_BYTES}"
        )
    return encoded


def truncate_head_tail(text: str, max_chars: int, label: str = "output") -> str:
    """Truncate text while preserving both head and tail context."""
    if len(text) <= max_chars:
        return text
    marker = f"\n\n... [{label} truncated: {len(text)} chars -> {max_chars} chars] ...\n\n"
    keep = max(max_chars - len(marker), 200)
    head = int(keep * 0.65)
    tail = keep - head
    return text[:head] + marker + text[-tail:]


class TaskSession:
    """Per-task PLE Protocol v1 WebSocket session."""

    def __init__(
        self,
        send_raw: SendTextFn,
        session_id: str,
        instruction: str,
        workdir: str = "/workspace",
        limits: Optional[Dict[str, Any]] = None,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self._send_raw = send_raw
        self.session_id = session_id
        self.instruction = instruction
        self.workdir = workdir or "/workspace"
        self.limits: Dict[str, Any] = dict(limits or {})
        self.mcp_servers: List[Dict[str, Any]] = list(mcp_servers or [])

        max_conc = int(self.limits.get("max_concurrent", MAX_CONCURRENT_REQUESTS) or MAX_CONCURRENT_REQUESTS)
        max_conc = max(1, min(max_conc, MAX_CONCURRENT_REQUESTS))
        self._sem = asyncio.Semaphore(max_conc)
        self._send_lock = asyncio.Lock()
        self._pending: Dict[str, asyncio.Future[Dict[str, Any]]] = {}
        self._closed = False
        self._terminal_sent = False

        self.default_exec_timeout: float = float(self.limits.get("exec_timeout_sec") or 120.0)
        self.agent_timeout_sec: float = float(self.limits.get("agent_timeout_sec") or 21600.0)
        self.max_output_bytes: int = int(self.limits.get("max_output_bytes") or MAX_OUTPUT_BYTES)

    @property
    def is_closed(self) -> bool:
        return self._closed

    @property
    def terminal_sent(self) -> bool:
        return self._terminal_sent

    def handle_result(self, msg: Dict[str, Any]) -> bool:
        """Resolve a pending request future from an incoming `result` frame."""
        rid = msg.get("id")
        if not isinstance(rid, str):
            return False
        fut = self._pending.get(rid)
        if fut is not None and not fut.done():
            fut.set_result(msg)
            return True
        return False

    def close(self, reason: str = "connection closed") -> None:
        """Mark session closed and fail all awaiting requests."""
        self._closed = True
        for rid, fut in list(self._pending.items()):
            if not fut.done():
                fut.set_result({"type": "result", "id": rid, "ok": False, "error": reason})
        self._pending.clear()

    async def _send_frame(self, frame: Dict[str, Any]) -> None:
        encoded = validate_outgoing_frame(frame)
        async with self._send_lock:
            if self._closed:
                raise ConnectionError("WebSocket session is closed")
            await self._send_raw(encoded)

    async def send_request(
        self,
        frame_type: str,
        payload: Dict[str, Any],
        wait_timeout_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Send a validated request frame and await its matching `result`."""
        if frame_type not in REQUEST_TYPES:
            return {"ok": False, "error": f"invalid request type: {frame_type}"}
        if self._closed:
            return {"ok": False, "error": "session closed"}

        rid = uuid.uuid4().hex
        frame: Dict[str, Any] = {"type": frame_type, "id": rid}
        frame.update(payload)

        timeout = wait_timeout_sec
        if timeout is None:
            req_t = float(payload.get("timeout_sec") or self.default_exec_timeout)
            timeout = max(req_t + 30.0, 120.0)

        try:
            encoded = validate_outgoing_frame(frame)
        except ProtocolError as exc:
            return {"ok": False, "error": f"invalid outgoing {frame_type} frame: {exc}"}

        async with self._sem:
            if self._closed:
                return {"ok": False, "error": "session closed"}
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Dict[str, Any]] = loop.create_future()
            self._pending[rid] = fut
            try:
                async with self._send_lock:
                    if self._closed:
                        return {"ok": False, "error": "session closed"}
                    await self._send_raw(encoded)
                msg = await asyncio.wait_for(fut, timeout=timeout)
            except asyncio.TimeoutError:
                return {"ok": False, "error": f"timeout ({timeout:.0f}s) awaiting result for {frame_type}"}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": f"transport error on {frame_type}: {exc}"}
            finally:
                self._pending.pop(rid, None)

        if not isinstance(msg, dict):
            return {"ok": False, "error": "non-dict result frame"}
        if msg.get("ok") is False:
            return {"ok": False, "error": str(msg.get("error", "request failed"))}

        res = msg.get("result")
        out: Dict[str, Any] = {"ok": True}
        if isinstance(res, dict):
            out.update(res)
        elif res is not None:
            out["result"] = res
        return out

    async def send_log(self, text: str) -> None:
        """Send an official one-way `log` frame (never raises)."""
        if self._closed or self._terminal_sent:
            return
        msg = str(text)
        if len(msg) > MAX_LOG_CHARS:
            msg = msg[:MAX_LOG_CHARS] + "... [truncated]"
        try:
            await self._send_frame({"type": "log", "text": msg})
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to send log frame: %s", exc)

    async def send_usage(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
    ) -> None:
        """Send an official one-way `usage` frame (never raises)."""
        if self._closed or self._terminal_sent:
            return
        frame: Dict[str, Any] = {
            "type": "usage",
            "model": str(model or "unknown"),
            "input_tokens": max(0, int(input_tokens)),
            "output_tokens": max(0, int(output_tokens)),
            "cache_read_tokens": max(0, int(cache_read_tokens)),
        }
        try:
            await self._send_frame(frame)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to send usage frame: %s", exc)

    async def send_done(self, final_message: str) -> None:
        """Send the official terminal `done` frame exactly once."""
        if self._closed or self._terminal_sent:
            return
        self._terminal_sent = True
        msg = str(final_message or "Task completed.")
        try:
            await self._send_frame({"type": "done", "final_message": msg})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to send done frame: %s", exc)

    async def send_error(self, message: str) -> None:
        """Send the official terminal `error` frame exactly once."""
        if self._closed or self._terminal_sent:
            return
        self._terminal_sent = True
        msg = str(message or "Unhandled harness error")
        try:
            await self._send_frame({"type": "error", "message": msg})
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to send error frame: %s", exc)

    # High-level protocol tool operations

    async def exec(self, command: str, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Run a shell command inside the task container."""
        cmd = str(command or "")
        if not cmd.strip():
            return {"ok": False, "error": "exec command cannot be empty"}
        if "\x00" in cmd:
            return {"ok": False, "error": "exec command cannot contain NUL bytes"}
        t = float(timeout_sec) if timeout_sec is not None else self.default_exec_timeout
        t = max(1.0, min(t, 3600.0))
        res = await self.send_request(
            "exec",
            {"command": cmd, "timeout_sec": t},
            wait_timeout_sec=t + 30.0,
        )
        return res

    async def read_file(self, path: str) -> Dict[str, Any]:
        """Read a file from the task container (base64-decoded safely)."""
        resolved = resolve_task_path(self.workdir, path)
        if not resolved or "\x00" in resolved:
            return {"ok": False, "error": "invalid file path"}
        res = await self.send_request("read_file", {"path": resolved}, wait_timeout_sec=120.0)
        if not res.get("ok"):
            return res

        b64 = res.pop("content_b64", None)
        out: Dict[str, Any] = {
            "ok": True,
            "path": resolved,
            "size": res.get("size"),
            "truncated": bool(res.get("truncated", False)),
        }
        if isinstance(b64, str):
            try:
                raw = base64.b64decode(b64)
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "path": resolved, "error": f"invalid base64 in read_file result: {exc}"}
            if out["size"] is None:
                out["size"] = len(raw)
            if b"\x00" in raw[:4096]:
                out["is_binary"] = True
                out["note"] = (
                    f"Binary file ({len(raw)} bytes). Use exec with Python/CLI tools "
                    f"(e.g. pypdf, openpyxl, ifcopenshell) to inspect {resolved}."
                )
            else:
                try:
                    out["content"] = raw.decode("utf-8")
                    out["is_binary"] = False
                except UnicodeDecodeError:
                    out["content"] = raw.decode("utf-8", errors="replace")
                    out["is_binary"] = False
                    out["encoding_warning"] = "decoded with replacement characters"
        elif "content" in res:
            out["content"] = str(res["content"])
            out["is_binary"] = False
        return out

    async def write_file(
        self,
        path: str,
        content: str | bytes,
        append: bool = False,
    ) -> Dict[str, Any]:
        """Write text or bytes to the task container, automatically chunking large payloads."""
        resolved = resolve_task_path(self.workdir, path)
        if not resolved or "\x00" in resolved:
            return {"ok": False, "error": "invalid file path"}

        data = content.encode("utf-8") if isinstance(content, str) else bytes(content)
        total = len(data)

        if total <= WRITE_CHUNK_BYTES:
            b64 = base64.b64encode(data).decode("ascii")
            payload: Dict[str, Any] = {"path": resolved, "content_b64": b64}
            if append:
                payload["append"] = True
            res = await self.send_request("write_file", payload, wait_timeout_sec=120.0)
            if not res.get("ok"):
                return res
            return {"ok": True, "path": resolved, "size": res.get("size", total), "chunks": 1}

        chunks = 0
        written = 0
        for offset in range(0, total, WRITE_CHUNK_BYTES):
            chunk = data[offset : offset + WRITE_CHUNK_BYTES]
            b64 = base64.b64encode(chunk).decode("ascii")
            payload = {
                "path": resolved,
                "content_b64": b64,
                "append": bool(append or offset > 0),
            }
            res = await self.send_request("write_file", payload, wait_timeout_sec=120.0)
            if not res.get("ok"):
                return {
                    "ok": False,
                    "path": resolved,
                    "error": f"chunk {chunks + 1} failed after {written} bytes: {res.get('error')}",
                }
            written += len(chunk)
            chunks += 1
        return {"ok": True, "path": resolved, "size": written, "chunks": chunks}

    async def http(
        self,
        method: str,
        url: str,
        headers: Optional[Dict[str, str]] = None,
        body: Optional[str | bytes] = None,
        body_b64: Optional[str] = None,
        timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        """Send an HTTP request from inside the task container (for local MCP servers)."""
        payload: Dict[str, Any] = {
            "method": str(method or "GET").upper(),
            "url": str(url or ""),
            "timeout_sec": max(1.0, min(float(timeout_sec or 60.0), 300.0)),
        }
        if headers:
            payload["headers"] = {str(k): str(v) for k, v in headers.items()}
        if body_b64 is not None:
            payload["body_b64"] = body_b64
        elif body is not None:
            raw_body = body.encode("utf-8") if isinstance(body, str) else bytes(body)
            payload["body_b64"] = base64.b64encode(raw_body).decode("ascii")

        res = await self.send_request(
            "http",
            payload,
            wait_timeout_sec=payload["timeout_sec"] + 30.0,
        )
        if not res.get("ok"):
            return res

        resp_b64 = res.pop("body_b64", None)
        body_bytes = b""
        if isinstance(resp_b64, str) and resp_b64:
            try:
                body_bytes = base64.b64decode(resp_b64)
            except Exception:  # noqa: BLE001
                body_bytes = b""
        return {
            "ok": True,
            "status": res.get("status"),
            "headers": res.get("headers") or {},
            "body_bytes": body_bytes,
            "body_text": body_bytes.decode("utf-8", errors="replace"),
        }


def _parse_jsonrpc_response(body_text: str, headers: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a JSON-RPC response delivered as either application/json or SSE."""
    stripped = (body_text or "").strip()
    if not stripped:
        return {}

    content_type = ""
    for k, v in (headers or {}).items():
        if str(k).lower() == "content-type":
            content_type = str(v).lower()
            break

    if "text/event-stream" in content_type or stripped.startswith("event:") or stripped.startswith("data:"):
        data_lines: List[str] = []
        last_obj: Dict[str, Any] = {}
        for line in stripped.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif line == "" and data_lines:
                candidate = "\n".join(data_lines)
                data_lines.clear()
                try:
                    parsed = json.loads(candidate)
                    if isinstance(parsed, dict):
                        last_obj = parsed
                except json.JSONDecodeError:
                    continue
        if data_lines:
            try:
                parsed = json.loads("\n".join(data_lines))
                if isinstance(parsed, dict):
                    last_obj = parsed
            except json.JSONDecodeError:
                pass
        if last_obj:
            return last_obj

    parsed = json.loads(stripped)
    return parsed if isinstance(parsed, dict) else {"result": parsed}


class MCPHttpClient:
    """Streamable-HTTP MCP client relayed exclusively through TaskSession.http()."""

    def __init__(self, session: TaskSession, name: str, url: str) -> None:
        self.session = session
        self.name = name
        self.url = url
        self._rpc_id = 0
        self._mcp_session_id: Optional[str] = None
        self._initialized = False
        self.tools: List[Dict[str, Any]] = []

    def _next_id(self) -> int:
        self._rpc_id += 1
        return self._rpc_id

    def _headers(self) -> Dict[str, str]:
        hdrs = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._mcp_session_id:
            hdrs["Mcp-Session-Id"] = self._mcp_session_id
        return hdrs

    def _capture_session_header(self, resp_headers: Dict[str, Any]) -> None:
        for k, v in (resp_headers or {}).items():
            if str(k).lower() == "mcp-session-id" and v:
                self._mcp_session_id = str(v)
                return

    async def _rpc(
        self,
        method: str,
        params: Optional[Dict[str, Any]] = None,
        notification: bool = False,
        timeout_sec: float = 60.0,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not notification:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        resp = await self.session.http(
            method="POST",
            url=self.url,
            headers=self._headers(),
            body=json.dumps(payload),
            timeout_sec=timeout_sec,
        )
        if not resp.get("ok"):
            return {"ok": False, "error": resp.get("error", "http request failed")}

        self._capture_session_header(resp.get("headers") or {})
        status = resp.get("status")
        if isinstance(status, int) and status >= 400:
            return {
                "ok": False,
                "status": status,
                "error": f"MCP server {self.name} HTTP {status}: {resp.get('body_text', '')[:500]}",
            }
        if notification:
            return {"ok": True}

        body_text = resp.get("body_text", "")
        if not body_text.strip():
            return {"ok": True, "result": {}}
        try:
            data = _parse_jsonrpc_response(body_text, resp.get("headers") or {})
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"MCP server {self.name} invalid JSON-RPC response: {exc}"}

        if "error" in data and data["error"]:
            return {"ok": False, "error": str(data["error"])}
        return {"ok": True, "result": data.get("result", data)}

    async def initialize(self) -> Tuple[bool, str]:
        if self._initialized:
            return True, ""
        res = await self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "universal-nexusllm-ple-harness", "version": "1.0.0"},
            },
        )
        if not res.get("ok"):
            return False, str(res.get("error", "initialize failed"))
        self._initialized = True
        await self._rpc("notifications/initialized", notification=True)
        return True, ""

    async def list_tools(self) -> Dict[str, Any]:
        ok, err = await self.initialize()
        if not ok:
            return {"ok": False, "server": self.name, "error": err}
        res = await self._rpc("tools/list", {})
        if not res.get("ok"):
            return {"ok": False, "server": self.name, "error": res.get("error")}
        result_obj = res.get("result") or {}
        tools = result_obj.get("tools", []) if isinstance(result_obj, dict) else []
        self.tools = tools if isinstance(tools, list) else []
        return {"ok": True, "server": self.name, "tools": self.tools}

    async def call_tool(
        self,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        timeout_sec: float = 120.0,
    ) -> Dict[str, Any]:
        ok, err = await self.initialize()
        if not ok:
            return {"ok": False, "server": self.name, "error": err}
        res = await self._rpc(
            "tools/call",
            {"name": tool_name, "arguments": arguments or {}},
            timeout_sec=timeout_sec,
        )
        if not res.get("ok"):
            return {"ok": False, "server": self.name, "tool": tool_name, "error": res.get("error")}
        return {"ok": True, "server": self.name, "tool": tool_name, "result": res.get("result")}
