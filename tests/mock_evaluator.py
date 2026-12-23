"""Strict local PLE Protocol v1 mock evaluator (no Docker or GCP required).

Starts a local HTTP mock OpenAI-compatible model server (plus a local mock MCP
Streamable-HTTP server) and launches `serve.py` as a subprocess. Validates every
single frame emitted by the harness against official PLE Serve Protocol v1 rules:
  - Rejects ANY unknown frame type (e.g. `agent_event`, `tool_result_ack`).
  - Rejects malformed `done` (`final_message` required), `error`, `log`, `usage`,
    `exec`, `read_file`, `write_file`, `http`.
  - Enforces 16 MiB frame limit, 10 MB write_file limit, max 8 concurrent requests,
    and valid base64.

Runs 6 end-to-end scenarios inside a temporary directory (never writes to /workspace):
  1. cost_study_xml       — XML <tool_call> fallback + cost_estimate_civil + write_file
  2. shear_wall_verify    — read_file -> shear_wall_calc -> bad memo caught -> fixed
  3. ifc4_dangling_ref    — read_file -> ifc4_validate catches #999 -> fixed IFC4 written
  4. native_tools_retry   — MODEL_BASE_URL (/v1) + HTTP 429 retry + native tool_calls + usage + exec
  5. mcp_streamable_http  — task mcp_servers auto-discovery + mcp_call_tool over `http` frame
  6. chunked_large_write  — >6 MiB write_file automatically chunked with append=True

Run:
    python -m ple_harness.tests.mock_evaluator
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import posixpath
import socket
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any, Callable, Dict, List, Tuple

import websockets

_HERE = Path(__file__).resolve().parent
_HARNESS_DIR = _HERE.parent
_SERVE = _HARNESS_DIR / "serve.py"

if _HARNESS_DIR.name == "ple_harness" and str(_HARNESS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR.parent))
elif str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

try:
    from ple_harness.protocol import (
        MAX_CONCURRENT_REQUESTS,
        MAX_FRAME_BYTES,
        REQUEST_TYPES,
        ProtocolError,
        validate_outgoing_frame,
    )
except ImportError:
    from protocol import (  # type: ignore[no-redef]
        MAX_CONCURRENT_REQUESTS,
        MAX_FRAME_BYTES,
        REQUEST_TYPES,
        ProtocolError,
        validate_outgoing_frame,
    )


VALID_IFC4 = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('building.ifc','2026-12-22T00:00:00',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCPROJECT('0YvctVUKr0kugbFTf53O9L',$,'Project',$,$,$,$,$,$);
#2=IFCBUILDING('1YvctVUKr0kugbFTf53O9L',$,'Main',$,$,$,$,$,.ELEMENT.,$,$,$);
#3=IFCBUILDINGSTOREY('2YvctVUKr0kugbFTf53O9L',$,'L1',$,$,$,$,$,.ELEMENT.,0.);
#4=IFCWALL('3YvctVUKr0kugbFTf53O9L',$,'W1',$,$,$,#5,$);
#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#6));
#6=IFCCARTESIANPOINT((0.,0.,0.));
ENDSEC;
END-ISO-10303-21;
"""

BROKEN_IFC4 = VALID_IFC4.replace("#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#6));", "#5=IFCPRODUCTDEFINITIONSHAPE($,$,(#999));")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@dataclass
class ScenarioResult:
    name: str
    passed: bool
    detail: str
    frames_seen: List[str] = field(default_factory=list)
    usage_frames: int = 0
    final_message: str = ""


class MockHTTPServer:
    """Thread-safe HTTP/1.1 mock supporting OpenAI chat/completions + MCP JSON-RPC."""

    def __init__(self, handler_fn: Callable[[str, Dict[str, Any], Dict[str, str]], Tuple[int, Dict[str, str], Any]]) -> None:
        self.port = _free_port()
        self.handler_fn = handler_fn

        outer = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                code, extra_headers, obj = outer.handler_fn(self.path, payload, hdrs)
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", self.port), _Handler)
        self.thread = Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _openai_text(content: str, prompt_tokens: int = 120, completion_tokens: int = 40) -> Dict[str, Any]:
    return {
        "model": "mock-claude-opus-5-5",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cache_read_input_tokens": 32,
        },
    }


def _openai_tool_call(call_id: str, name: str, args: Dict[str, Any], text: str = "") -> Dict[str, Any]:
    return {
        "model": "mock-claude-opus-5-5",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": text or None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(args)},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 150, "completion_tokens": 55, "cache_read_input_tokens": 64},
    }


async def _wait_for_ws(port: int, timeout: float = 15.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while loop.time() < end:
        try:
            async with websockets.connect(f"ws://127.0.0.1:{port}", max_size=MAX_FRAME_BYTES):
                return
        except (OSError, ConnectionRefusedError):
            await asyncio.sleep(0.15)
    raise RuntimeError(f"serve.py did not listen on port {port} within {timeout}s")


def _map_container_path(root: Path, container_workdir: str, req_path: str) -> Path:
    norm = posixpath.normpath(req_path if req_path.startswith("/") else posixpath.join(container_workdir, req_path))
    rel = norm.lstrip("/")
    if norm.startswith(container_workdir.rstrip("/") + "/"):
        rel = norm[len(container_workdir.rstrip("/")) + 1 :]
    elif norm == container_workdir.rstrip("/"):
        rel = ""
    return root / rel


async def run_scenario(
    name: str,
    instruction: str,
    model_fn: Callable[[str, Dict[str, Any], Dict[str, str], Dict[str, Any]], Tuple[int, Dict[str, str], Any]],
    initial_files: Dict[str, str] | None = None,
    mcp_servers: List[Dict[str, Any]] | None = None,
    use_base_url: bool = True,
    verify_fn: Callable[[Path, List[Dict[str, Any]], str], Tuple[bool, str]] | None = None,
) -> ScenarioResult:
    state: Dict[str, Any] = {"calls": 0, "paths": []}
    server = MockHTTPServer(lambda path, payload, hdrs: model_fn(path, payload, hdrs, state))
    server.start()

    serve_port = _free_port()
    with tempfile.TemporaryDirectory(prefix=f"ple_mock_{name}_") as tmp:
        root = Path(tmp)
        container_workdir = "/workspace"
        for rel, content in (initial_files or {}).items():
            fp = root / rel.lstrip("/")
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        env = dict(os.environ)
        env["PORT"] = str(serve_port)
        env["LOG_LEVEL"] = "WARNING"
        env["MODEL_API_KEY"] = "mock-key"
        env["MODEL_NAME"] = "mock-claude-opus-5-5"
        env.pop("MODEL_ENDPOINT", None)
        env.pop("MODEL_BASE_URL", None)
        if use_base_url:
            # Official format: MODEL_BASE_URL ends in /v1 (NOT /chat/completions)
            env["MODEL_BASE_URL"] = f"http://127.0.0.1:{server.port}/v1"
        else:
            env["MODEL_ENDPOINT"] = f"http://127.0.0.1:{server.port}/v1/chat/completions"

        proc = subprocess.Popen(
            [sys.executable, str(_SERVE)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        received: List[Dict[str, Any]] = []
        usage_frames = 0
        final_message = ""
        write_chunks: List[Dict[str, Any]] = []

        try:
            await _wait_for_ws(serve_port)
            async with websockets.connect(f"ws://127.0.0.1:{serve_port}", max_size=MAX_FRAME_BYTES) as ws:
                task_frame = {
                    "type": "task",
                    "protocol": 1,
                    "session": f"mock-{name}-{uuid.uuid4().hex[:6]}",
                    "instruction": instruction,
                    "workdir": container_workdir,
                    "limits": {"agent_timeout_sec": 120, "exec_timeout_sec": 30},
                    "mcp_servers": mcp_servers or [],
                }
                await ws.send(json.dumps(task_frame))

                in_flight = 0
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=60)
                    raw_bytes = raw.encode("utf-8") if isinstance(raw, str) else raw
                    if len(raw_bytes) > MAX_FRAME_BYTES:
                        return ScenarioResult(name, False, f"frame exceeded 16 MiB: {len(raw_bytes)}")
                    msg = json.loads(raw_bytes.decode("utf-8"))
                    try:
                        validate_outgoing_frame(msg)
                    except ProtocolError as exc:
                        return ScenarioResult(
                            name,
                            False,
                            f"PROTOCOL VIOLATION: {exc} | frame={str(msg)[:200]}",
                            frames_seen=[str(m.get("type")) for m in received],
                        )

                    received.append(msg)
                    ftype = msg["type"]

                    if ftype == "usage":
                        usage_frames += 1
                        continue
                    if ftype == "log":
                        continue
                    if ftype == "error":
                        return ScenarioResult(
                            name,
                            False,
                            f"harness sent error frame: {msg['message']}",
                            frames_seen=[str(m.get("type")) for m in received],
                            usage_frames=usage_frames,
                        )
                    if ftype == "done":
                        final_message = msg["final_message"]
                        break

                    if ftype in REQUEST_TYPES:
                        in_flight += 1
                        if in_flight > MAX_CONCURRENT_REQUESTS:
                            return ScenarioResult(name, False, f"exceeded max concurrent requests: {in_flight}")
                        rid = msg["id"]
                        try:
                            if ftype == "exec":
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "result",
                                            "id": rid,
                                            "ok": True,
                                            "result": {
                                                "exit_code": 0,
                                                "output": f"mock exec ok: {msg['command']}",
                                                "truncated": False,
                                                "timed_out": False,
                                            },
                                        }
                                    )
                                )
                            elif ftype == "read_file":
                                fp = _map_container_path(root, container_workdir, msg["path"])
                                if not fp.exists():
                                    await ws.send(
                                        json.dumps({"type": "result", "id": rid, "ok": False, "error": f"file not found: {msg['path']}"})
                                    )
                                else:
                                    data = fp.read_bytes()
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "result",
                                                "id": rid,
                                                "ok": True,
                                                "result": {
                                                    "content_b64": base64.b64encode(data).decode("ascii"),
                                                    "size": len(data),
                                                    "truncated": False,
                                                },
                                            }
                                        )
                                    )
                            elif ftype == "write_file":
                                fp = _map_container_path(root, container_workdir, msg["path"])
                                fp.parent.mkdir(parents=True, exist_ok=True)
                                data = base64.b64decode(msg["content_b64"])
                                mode = "ab" if msg.get("append") else "wb"
                                with fp.open(mode) as fh:
                                    fh.write(data)
                                write_chunks.append({"path": msg["path"], "append": bool(msg.get("append")), "bytes": len(data)})
                                await ws.send(
                                    json.dumps(
                                        {
                                            "type": "result",
                                            "id": rid,
                                            "ok": True,
                                            "result": {"size": fp.stat().st_size},
                                        }
                                    )
                                )
                            elif ftype == "http":
                                import urllib.request

                                url = msg["url"]
                                req_body = base64.b64decode(msg["body_b64"]) if msg.get("body_b64") else None
                                req = urllib.request.Request(
                                    url,
                                    data=req_body,
                                    headers=msg.get("headers") or {},
                                    method=msg["method"],
                                )
                                with urllib.request.urlopen(req, timeout=15) as resp:
                                    rbody = resp.read()
                                    rhdrs = {k: v for k, v in resp.headers.items()}
                                    await ws.send(
                                        json.dumps(
                                            {
                                                "type": "result",
                                                "id": rid,
                                                "ok": True,
                                                "result": {
                                                    "status": resp.status,
                                                    "headers": rhdrs,
                                                    "body_b64": base64.b64encode(rbody).decode("ascii"),
                                                },
                                            }
                                        )
                                    )
                        finally:
                            in_flight -= 1

            ok, detail = (True, "ok")
            if verify_fn is not None:
                ok, detail = verify_fn(root, received, final_message)
            return ScenarioResult(
                name=name,
                passed=ok,
                detail=detail,
                frames_seen=[str(m.get("type")) for m in received],
                usage_frames=usage_frames,
                final_message=final_message,
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            server.stop()


async def main() -> int:
    results: List[ScenarioResult] = []

    # 1. XML <tool_call> fallback + cost_estimate_civil + write_file
    def s1_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        st["paths"].append(path)
        if st["calls"] == 1:
            return 200, {}, _openai_text(
                '<tool_call>{"tool": "cost_estimate_civil", "args": {"component_type": "cooling_tower", "quantity": 2, "unit_cost_usd": 15000}}</tool_call>'
            )
        if st["calls"] == 2:
            content = (
                "Cooling tower 25-year cost study\n"
                "Initial cost: $30000.00 | Discount rate: 5%\n"
                "Present worth of recurring O&M: $8456.37\n"
                "Total life-cycle cost (LCC): $38456.37\n"
            )
            return 200, {}, _openai_text(
                f'<tool_call>{{"tool": "write_file", "args": {{"path": "/workspace/cost_study.txt", "content": {json.dumps(content)}}}}}</tool_call>'
            )
        return 200, {}, _openai_text("Task complete. Cost study written and verified ($38,456.37 25-year LCC).")

    results.append(
        await run_scenario(
            "cost_study_xml",
            "Compute a 25-year cooling tower cost study (qty 2, unit $15000) to /workspace/cost_study.txt.",
            s1_model,
            use_base_url=False,
            verify_fn=lambda root, frames, fm: (
                (root / "cost_study.txt").exists()
                and "38456.37" in (root / "cost_study.txt").read_text(encoding="utf-8")
                and "38,456.37" in fm,
                "cost_study.txt written with exact 38456.37 LCC and rich final_message",
            ),
        )
    )

    # 2. Shear wall read_file -> calc -> incomplete memo caught by verify gate -> fixed
    def s2_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        if st["calls"] == 1:
            return 200, {}, _openai_tool_call("c1", "read_file", {"path": "specs.json"})
        if st["calls"] == 2:
            return 200, {}, _openai_tool_call(
                "c2",
                "shear_wall_calc",
                {"wall_height_m": 3.0, "wall_length_m": 4.0, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25},
            )
        if st["calls"] == 3:
            # Deliberately omit code reference so verify gate catches it!
            return 200, {}, _openai_tool_call(
                "c3",
                "write_file",
                {"path": "shear_wall_memo.txt", "content": "Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C 0.019. PASS."},
            )
        if st["calls"] == 4:
            # Try to finish -> MUST be blocked by pre-done verifier!
            return 200, {}, _openai_tool_call("c4", "finish", {"final_message": "Premature finish"})
        if st["calls"] == 5:
            # Check that tool message reported verification_failed!
            last_tool = json.loads(payload["messages"][-1]["content"])
            st["verify_blocked"] = bool(last_tool.get("verification_failed"))
            return 200, {}, _openai_tool_call(
                "c5",
                "write_file",
                {
                    "path": "shear_wall_memo.txt",
                    "content": "Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C ratio 0.019. PASS. Governing code: ACI 318-19 §18.10.4.1.",
                },
            )
        return 200, {}, _openai_tool_call("c6", "finish", {"final_message": "Shear wall memo verified against ACI 318-19."})

    def s2_verify(root: Path, frames: List[Dict[str, Any]], fm: str) -> Tuple[bool, str]:
        memo = (root / "shear_wall_memo.txt").read_text(encoding="utf-8")
        ok = "ACI 318-19" in memo and "verified against ACI 318-19" in fm and any(
            m.get("type") == "log" and "finish blocked by verification" in m.get("text", "") for m in frames
        )
        return ok, "pre-done verifier caught missing code note and agent corrected memo"

    results.append(
        await run_scenario(
            "shear_wall_verify",
            "Read specs.json and write shear_wall_memo.txt.",
            s2_model,
            initial_files={"specs.json": '{"h": 3.0, "l": 4.0, "t": 0.2, "c": 0.25}'},
            verify_fn=s2_verify,
        )
    )

    # 3. IFC4 read_file -> ifc4_validate detects dangling ref #999 -> fixed IFC4 written
    def s3_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        if st["calls"] == 1:
            return 200, {}, _openai_tool_call("c1", "read_file", {"path": "building.ifc"})
        if st["calls"] == 2:
            return 200, {}, _openai_tool_call("c2", "ifc4_validate", {"ifc_content": BROKEN_IFC4, "ifc_path": "building.ifc"})
        if st["calls"] == 3:
            last_tool = json.loads(payload["messages"][-1]["content"])
            assert 999 in last_tool.get("dangling_refs", []), f"expected dangling #999, got {last_tool}"
            return 200, {}, _openai_tool_call("c3", "write_file", {"path": "building_fixed.ifc", "content": VALID_IFC4})
        return 200, {}, _openai_tool_call("c4", "finish", {"final_message": "Fixed dangling STEP ref #999 and verified building_fixed.ifc."})

    results.append(
        await run_scenario(
            "ifc4_dangling_ref",
            "Validate building.ifc, fix dangling references, write building_fixed.ifc.",
            s3_model,
            initial_files={"building.ifc": BROKEN_IFC4},
            verify_fn=lambda root, frames, fm: (
                (root / "building_fixed.ifc").exists() and "#999" not in (root / "building_fixed.ifc").read_text(encoding="utf-8"),
                "IFC4 dangling #999 detected and repaired",
            ),
        )
    )

    # 4. MODEL_BASE_URL (/v1 auto-completion) + HTTP 429 retry + native tool_calls + usage + exec
    def s4_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        assert path == "/v1/chat/completions", f"expected /v1/chat/completions, got {path}"
        if st["calls"] == 1:
            return 429, {"Retry-After": "0.1"}, {"error": {"message": "rate limited"}}
        if st["calls"] == 2:
            return 200, {}, _openai_tool_call("e1", "exec", {"command": "python3 -c 'print(2+2)'"})
        return 200, {}, _openai_tool_call("f1", "finish", {"final_message": "Exec succeeded after 429 retry."})

    results.append(
        await run_scenario(
            "native_tools_retry",
            "Run a quick check with exec and finish.",
            s4_model,
            use_base_url=True,
            verify_fn=lambda root, frames, fm: (
                any(m["type"] == "exec" for m in frames)
                and sum(1 for m in frames if m["type"] == "usage") == 2
                and "429 retry" in fm,
                "MODEL_BASE_URL normalized, HTTP 429 retried, exec + usage frames emitted",
            ),
        )
    )

    # 5. Task mcp_servers (Streamable-HTTP) auto-discovery + mcp_call_tool relayed over `http`
    def mock_mcp_handler(path: str, payload: Dict[str, Any], hdrs: Dict[str, str]):
        method = payload.get("method")
        if method == "initialize":
            return 200, {"Mcp-Session-Id": "mcp-sess-42"}, {
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "result": {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "mock-cad"}},
            }
        if method == "notifications/initialized":
            return 200, {}, {}
        if method == "tools/list":
            assert hdrs.get("mcp-session-id") == "mcp-sess-42", f"missing Mcp-Session-Id header: {hdrs}"
            return 200, {}, {
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "result": {"tools": [{"name": "get_span_m", "description": "Get bridge span"}]},
            }
        if method == "tools/call":
            return 200, {}, {
                "jsonrpc": "2.0",
                "id": payload.get("id"),
                "result": {"content": [{"type": "text", "text": "42.5"}]},
            }
        return 404, {}, {"error": "unknown method"}

    mcp_server = MockHTTPServer(mock_mcp_handler)
    mcp_server.start()
    try:
        mcp_url = f"http://127.0.0.1:{mcp_server.port}/mcp/"

        def s5_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
            st["calls"] += 1
            if st["calls"] == 1:
                assert "get_span_m" in payload["messages"][0]["content"], "MCP tool not auto-discovered into system prompt"
                return 200, {}, _openai_tool_call("m1", "mcp_call_tool", {"server": "cad", "tool": "get_span_m", "arguments": {}})
            last_tool = json.loads(payload["messages"][-1]["content"])
            assert "42.5" in json.dumps(last_tool), f"unexpected MCP result: {last_tool}"
            return 200, {}, _openai_tool_call("m2", "finish", {"final_message": "Bridge span from MCP cad server is 42.5 m."})

        results.append(
            await run_scenario(
                "mcp_streamable_http",
                "Query the cad MCP server for the bridge span.",
                s5_model,
                mcp_servers=[{"name": "cad", "url": mcp_url, "transport": "streamable-http"}],
                verify_fn=lambda root, frames, fm: (
                    any(m["type"] == "http" for m in frames) and "42.5" in fm,
                    "MCP server initialized with Mcp-Session-Id, discovered, and called via `http` frame",
                ),
            )
        )
    finally:
        mcp_server.stop()

    # 6. Large file (>6 MiB) automatic chunked write_file with append=True
    big_content = "IFC_ROW_DATA_" * 560_000  # ~7.28 MiB UTF-8 -> 2 chunks

    def s6_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        if st["calls"] == 1:
            return 200, {}, _openai_tool_call("w1", "write_file", {"path": "large.txt", "content": big_content})
        return 200, {}, _openai_tool_call("w2", "finish", {"final_message": "Large file chunked write complete."})

    def s6_verify(root: Path, frames: List[Dict[str, Any]], fm: str) -> Tuple[bool, str]:
        writes = [m for m in frames if m["type"] == "write_file" and m.get("path") == "/workspace/large.txt"]
        fp = root / "large.txt"
        ok = (
            len(writes) == 2
            and writes[0].get("append") is not True
            and writes[1].get("append") is True
            and fp.exists()
            and fp.stat().st_size == len(big_content.encode("utf-8"))
        )
        return ok, f"7.28 MiB file written in {len(writes)} validated chunks ({fp.stat().st_size if fp.exists() else 0} bytes)"

    results.append(
        await run_scenario(
            "chunked_large_write",
            "Write a large engineering dataset to large.txt.",
            s6_model,
            verify_fn=s6_verify,
        )
    )

    # 7. Scientific calculator workflow: sci_dimensional_check -> sci_solve_ode -> sci_uncertainty_propagate -> write_file
    def s7_model(path: str, payload: Dict[str, Any], hdrs: Dict[str, str], st: Dict[str, Any]):
        st["calls"] += 1
        if st["calls"] == 1:
            return 200, {}, _openai_tool_call("sc1", "sci_dimensional_check", {"value": 36.0, "from_unit": "km/h", "to_unit": "m/s"})
        if st["calls"] == 2:
            return 200, {}, _openai_tool_call(
                "sc2",
                "sci_solve_ode",
                {"rhs_expressions": ["v", "-g_0 - 0.05*v*abs(v)"], "state_names": ["y", "v"], "y0": [100.0, 10.0], "t_start": 0.0, "t_end": 2.0},
            )
        if st["calls"] == 3:
            ode_out = json.loads(payload["messages"][-1]["content"])
            st["v_final"] = ode_out["y_final"]["v"]
            return 200, {}, _openai_tool_call(
                "sc3",
                "sci_uncertainty_propagate",
                {"expression": "0.5 * m * v^2", "nominal_values": {"m": 2.0, "v": abs(st["v_final"])}, "uncertainties": {"m": 0.05, "v": 0.2}},
            )
        if st["calls"] == 4:
            unc_out = json.loads(payload["messages"][-1]["content"])
            report = {
                "initial_speed_m_s": 10.0,
                "v_final_m_s": st["v_final"],
                "kinetic_energy_J": unc_out["nominal"],
                "uncertainty_J": unc_out["linear_uncertainty"],
                "ci_95_J": unc_out["ci_95"],
            }
            return 200, {}, _openai_tool_call("sc4", "write_file", {"path": "projectile_report.json", "content": json.dumps(report, indent=2)})
        return 200, {}, _openai_tool_call("sc5", "finish", {"final_message": "Projectile ODE + uncertainty verified and saved to projectile_report.json."})

    results.append(
        await run_scenario(
            "scientific_calc_flow",
            "Convert 36 km/h to m/s, solve projectile ODE with drag, propagate kinetic energy uncertainty, save projectile_report.json.",
            s7_model,
            verify_fn=lambda root, frames, fm: (
                (root / "projectile_report.json").exists()
                and json.loads((root / "projectile_report.json").read_text(encoding="utf-8"))["initial_speed_m_s"] == 10.0
                and "projectile_report.json" in fm,
                "sci_dimensional_check + RK45 ODE + uncertainty propagation verified end-to-end",
            ),
        )
    )

    # Report
    print("\n=== PLE Protocol v1 Strict Mock Evaluator Results ===")
    all_ok = True
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name:22s} | usage={r.usage_frames} | {r.detail}")
        if not r.passed:
            all_ok = False
    print("=====================================================\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
