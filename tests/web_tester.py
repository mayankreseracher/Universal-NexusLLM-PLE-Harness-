"""Interactive Live Agent Cockpit for Universal NexusLLM PLE Harness.

Zero external dependencies beyond harness requirements (`websockets`, `httpx`).
Provides:
  - Live Local / Custom LLM Runner (Ollama, vLLM, SGLang, llama.cpp, fine-tuned
    OpenAI-compatible or Anthropic-compatible endpoints) driving real `serve.py`
  - One-click Model Auto-Detection (`/v1/models`)
  - Strict Protocol v1 Mock Scenario Runner
  - Visual Step-by-Step Agent Trace Timeline + Token/Cache KPI Bar + Artifact Inspector
  - Deterministic Scientific Calculator Workbench (zero-token local MCP tools)

Run:
    python tests/web_tester.py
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
import time
import urllib.request
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import websockets

_HERE = Path(__file__).resolve().parent
_HARNESS_DIR = _HERE.parent
_SERVE = _HARNESS_DIR / "serve.py"

if _HARNESS_DIR.name == "ple_harness" and str(_HARNESS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR.parent))
elif str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

try:
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.protocol import MAX_FRAME_BYTES, REQUEST_TYPES, ProtocolError, validate_outgoing_frame
    from ple_harness.tests import mock_evaluator as me
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
    from protocol import MAX_FRAME_BYTES, REQUEST_TYPES, ProtocolError, validate_outgoing_frame  # type: ignore[no-redef]
    from tests import mock_evaluator as me  # type: ignore[no-redef]


def find_free_port(preferred: int = 8788) -> int:
    for port in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return int(s.getsockname()[1])
        except OSError:
            continue
    raise RuntimeError("No free localhost port found")


_REG = MCPToolRegistry()
register_engineering_tools(_REG, ".")
register_scientific_tools(_REG)


def _summarize_trace(
    name: str,
    passed: bool,
    frames: List[Dict[str, Any]],
    artifacts: Dict[str, str],
    final_message: str,
    elapsed_ms: float,
    error: str = "",
) -> Dict[str, Any]:
    in_tok = 0
    out_tok = 0
    cache_tok = 0
    usage_count = 0
    compact_frames: List[Dict[str, Any]] = []
    for f in frames:
        ftype = f.get("type", "")
        item: Dict[str, Any] = {"type": ftype}
        if ftype == "log":
            item["text"] = f.get("text", "")
        elif ftype == "usage":
            usage_count += 1
            it = int(f.get("input_tokens") or 0)
            ot = int(f.get("output_tokens") or 0)
            ct = int(f.get("cache_read_tokens") or 0)
            in_tok += it
            out_tok += ot
            cache_tok += ct
            item.update({"model": f.get("model"), "input_tokens": it, "output_tokens": ot, "cache_read_tokens": ct})
        elif ftype == "exec":
            item.update({"id": f.get("id"), "command": f.get("command")})
        elif ftype == "read_file":
            item.update({"id": f.get("id"), "path": f.get("path")})
        elif ftype == "write_file":
            b = len(base64.b64decode(f["content_b64"])) if f.get("content_b64") else 0
            item.update({"id": f.get("id"), "path": f.get("path"), "bytes": b, "append": bool(f.get("append"))})
        elif ftype == "http":
            item.update({"id": f.get("id"), "method": f.get("method"), "url": f.get("url")})
        elif ftype == "done":
            item["final_message"] = f.get("final_message", "")
        elif ftype == "error":
            item["message"] = f.get("message", "")
        compact_frames.append(item)
    return {
        "scenario": name,
        "passed": passed,
        "error": error,
        "elapsed_ms": round(elapsed_ms, 1),
        "usage_frames": usage_count,
        "tokens": {"input": in_tok, "output": out_tok, "cached": cache_tok},
        "final_message": final_message,
        "artifacts": artifacts,
        "frames": compact_frames,
    }


def _collect_artifacts(root: Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not root.exists():
        return out
    for fp in sorted(root.rglob("*")):
        if not fp.is_file():
            continue
        rel = str(fp.relative_to(root)).replace("\\", "/")
        try:
            raw = fp.read_bytes()
            if len(raw) > 200_000:
                out[rel] = f"[{len(raw)} bytes — truncated preview]\n" + raw[:2000].decode("utf-8", errors="replace")
            else:
                out[rel] = raw.decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            out[rel] = f"[unreadable: {exc}]"
    return out


def _build_mock_scenario(name: str):
    if name == "cost_study_xml":
        def m(path, payload, hdrs, st):
            st["calls"] += 1
            if st["calls"] == 1:
                return 200, {}, me._openai_text('<tool_call>{"tool": "cost_estimate_civil", "args": {"component_type": "cooling_tower", "quantity": 2, "unit_cost_usd": 15000}}</tool_call>')
            if st["calls"] == 2:
                c = "Cooling tower 25-year cost study\nInitial cost: $30000.00 | Discount rate: 5%\nPresent worth: $8456.37\nTotal life-cycle cost (LCC): $38456.37\n"
                return 200, {}, me._openai_text(f'<tool_call>{{"tool": "write_file", "args": {{"path": "/workspace/cost_study.txt", "content": {json.dumps(c)}}}}}</tool_call>')
            return 200, {}, me._openai_text("Task complete. Cost study written and verified ($38,456.37 25-year LCC).")
        return ("Compute a 25-year cooling tower cost study (qty 2, unit $15000) to /workspace/cost_study.txt.", m, None)

    if name == "shear_wall_verify":
        def m(path, payload, hdrs, st):
            st["calls"] += 1
            if st["calls"] == 1:
                return 200, {}, me._openai_tool_call("c1", "read_file", {"path": "specs.json"})
            if st["calls"] == 2:
                return 200, {}, me._openai_tool_call("c2", "shear_wall_calc", {"wall_height_m": 3.0, "wall_length_m": 4.0, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25})
            if st["calls"] == 3:
                return 200, {}, me._openai_tool_call("c3", "write_file", {"path": "shear_wall_memo.txt", "content": "Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C 0.019. PASS."})
            if st["calls"] == 4:
                return 200, {}, me._openai_tool_call("c4", "finish", {"final_message": "Premature finish"})
            if st["calls"] == 5:
                return 200, {}, me._openai_tool_call("c5", "write_file", {"path": "shear_wall_memo.txt", "content": "Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C ratio 0.019. PASS. Governing code: ACI 318-19 §18.10.4.1."})
            return 200, {}, me._openai_tool_call("c6", "finish", {"final_message": "Shear wall memo verified against ACI 318-19."})
        return ("Read specs.json and write shear_wall_memo.txt.", m, {"specs.json": '{"h": 3.0, "l": 4.0, "t": 0.2, "c": 0.25}'})

    if name == "ifc4_dangling_ref":
        def m(path, payload, hdrs, st):
            st["calls"] += 1
            if st["calls"] == 1:
                return 200, {}, me._openai_tool_call("c1", "read_file", {"path": "building.ifc"})
            if st["calls"] == 2:
                return 200, {}, me._openai_tool_call("c2", "ifc4_validate", {"ifc_content": me.BROKEN_IFC4, "ifc_path": "building.ifc"})
            if st["calls"] == 3:
                return 200, {}, me._openai_tool_call("c3", "write_file", {"path": "building_fixed.ifc", "content": me.VALID_IFC4})
            return 200, {}, me._openai_tool_call("c4", "finish", {"final_message": "Fixed dangling STEP ref #999 and verified building_fixed.ifc."})
        return ("Validate building.ifc, fix dangling references, write building_fixed.ifc.", m, {"building.ifc": me.BROKEN_IFC4})

    if name == "scientific_calc_flow":
        def m(path, payload, hdrs, st):
            st["calls"] += 1
            if st["calls"] == 1:
                return 200, {}, me._openai_tool_call("sc1", "sci_dimensional_check", {"value": 36.0, "from_unit": "km/h", "to_unit": "m/s"})
            if st["calls"] == 2:
                return 200, {}, me._openai_tool_call("sc2", "sci_solve_ode", {"rhs_expressions": ["v", "-g_0 - 0.05*v*abs(v)"], "state_names": ["y", "v"], "y0": [100.0, 10.0], "t_start": 0.0, "t_end": 2.0})
            if st["calls"] == 3:
                ode_out = json.loads(payload["messages"][-1]["content"])
                st["v_final"] = ode_out["y_final"]["v"]
                return 200, {}, me._openai_tool_call("sc3", "sci_uncertainty_propagate", {"expression": "0.5 * m * v^2", "nominal_values": {"m": 2.0, "v": abs(st["v_final"])}, "uncertainties": {"m": 0.05, "v": 0.2}})
            if st["calls"] == 4:
                unc_out = json.loads(payload["messages"][-1]["content"])
                rep = {"initial_speed_m_s": 10.0, "v_final_m_s": st["v_final"], "kinetic_energy_J": unc_out["nominal"], "uncertainty_J": unc_out["linear_uncertainty"], "ci_95_J": unc_out["ci_95"]}
                return 200, {}, me._openai_tool_call("sc4", "write_file", {"path": "projectile_report.json", "content": json.dumps(rep, indent=2)})
            return 200, {}, me._openai_tool_call("sc5", "finish", {"final_message": "Projectile ODE + uncertainty verified and saved to projectile_report.json."})
        return ("Convert 36 km/h to m/s, solve projectile ODE with drag, propagate kinetic energy uncertainty, save projectile_report.json.", m, None)

    raise ValueError(f"Unknown scenario: {name}")


async def _run_mock(name: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    instr, model_fn, files = _build_mock_scenario(name)
    captured_frames: List[Dict[str, Any]] = []
    captured_artifacts: Dict[str, str] = {}

    def _cap(root: Path, frames: List[Dict[str, Any]], fm: str):
        captured_frames.extend(frames)
        captured_artifacts.update(_collect_artifacts(root))
        return True, "ok"

    res = await me.run_scenario(name, instr, model_fn, initial_files=files, verify_fn=_cap)
    return _summarize_trace(
        name=name,
        passed=res.passed,
        frames=captured_frames,
        artifacts=captured_artifacts,
        final_message=res.final_message,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        error="" if res.passed else res.detail,
    )


def _safe_map_path(root: Path, container_wd: str, req_path: str) -> Optional[Path]:
    norm = posixpath.normpath(req_path if req_path.startswith("/") else posixpath.join(container_wd, req_path))
    if norm.startswith(container_wd.rstrip("/") + "/"):
        rel = norm[len(container_wd.rstrip("/")) + 1 :]
    elif norm == container_wd.rstrip("/"):
        rel = ""
    else:
        return None
    target = (root / rel).resolve()
    try:
        target.relative_to(root.resolve())
        return target
    except ValueError:
        return None


async def _run_live_agent(
    base_url: str,
    model_name: str,
    api_key: str,
    instruction: str,
    max_rounds: int = 12,
    enable_critic: bool = False,
    enable_survey: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    serve_port = find_free_port(0)
    frames: List[Dict[str, Any]] = []
    final_message = ""
    error = ""
    passed = False

    with tempfile.TemporaryDirectory(prefix="ple_live_") as tmp:
        root = Path(tmp)
        container_wd = "/workspace"
        env = dict(os.environ)
        env["PORT"] = str(serve_port)
        env["LOG_LEVEL"] = "WARNING"
        env["MODEL_BASE_URL"] = base_url.strip()
        env["MODEL_NAME"] = model_name.strip()
        env["MODEL_API_KEY"] = api_key.strip() or "local-key"
        env["PLE_MAX_ROUNDS"] = str(max(1, min(int(max_rounds), 60)))
        env["PLE_ENABLE_DOMAIN_STUBS"] = "0"
        env["PLE_ENABLE_CRITIC"] = "1" if enable_critic else "0"
        env["PLE_WORKSPACE_SURVEY"] = "1" if enable_survey else "0"
        env.pop("MODEL_ENDPOINT", None)
        env.pop("ANTHROPIC_BASE_URL", None)

        proc = subprocess.Popen([sys.executable, str(_SERVE)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            await me._wait_for_ws(serve_port, timeout=15.0)
            async with websockets.connect(f"ws://127.0.0.1:{serve_port}", max_size=MAX_FRAME_BYTES) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "protocol": 1,
                    "session": f"live-{uuid.uuid4().hex[:8]}",
                    "instruction": instruction,
                    "workdir": container_wd,
                    "limits": {"agent_timeout_sec": 300, "exec_timeout_sec": 30},
                    "mcp_servers": [],
                }))
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=180)
                    msg = json.loads(raw)
                    try:
                        validate_outgoing_frame(msg)
                    except ProtocolError as exc:
                        error = f"Protocol violation: {exc}"
                        break
                    frames.append(msg)
                    ftype = msg["type"]
                    if ftype in ("log", "usage"):
                        continue
                    if ftype == "done":
                        final_message = msg.get("final_message", "")
                        passed = True
                        break
                    if ftype == "error":
                        error = msg.get("message", "agent error")
                        break
                    if ftype in REQUEST_TYPES:
                        rid = msg["id"]
                        if ftype == "read_file":
                            fp = _safe_map_path(root, container_wd, msg["path"])
                            if fp is None or not fp.exists():
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": f"file not found: {msg['path']}"}))
                            else:
                                data = fp.read_bytes()
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"content_b64": base64.b64encode(data).decode("ascii"), "size": len(data), "truncated": False}}))
                        elif ftype == "write_file":
                            fp = _safe_map_path(root, container_wd, msg["path"])
                            if fp is None:
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": "path escapes /workspace"}))
                            else:
                                fp.parent.mkdir(parents=True, exist_ok=True)
                                data = base64.b64decode(msg["content_b64"])
                                with fp.open("ab" if msg.get("append") else "wb") as fh:
                                    fh.write(data)
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"size": fp.stat().st_size}}))
                        elif ftype == "exec":
                            # Execute inside the isolated temp workspace with short timeout
                            try:
                                r = subprocess.run(
                                    msg["command"],
                                    cwd=str(root),
                                    shell=True,
                                    capture_output=True,
                                    text=True,
                                    timeout=min(float(msg.get("timeout_sec") or 20.0), 25.0),
                                )
                                combined = (r.stdout or "") + (r.stderr or "")
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"exit_code": r.returncode, "output": combined[:20000], "truncated": len(combined) > 20000, "timed_out": False}}))
                            except subprocess.TimeoutExpired:
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"exit_code": -1, "output": "command timed out", "truncated": False, "timed_out": True}}))
                        elif ftype == "http":
                            await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": "http disabled in local live tester"}))
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        artifacts = _collect_artifacts(root)
    return _summarize_trace(
        name=f"live:{model_name}",
        passed=passed,
        frames=frames,
        artifacts=artifacts,
        final_message=final_message,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        error=error,
    )


def _probe_models(base_url: str, api_key: str) -> Dict[str, Any]:
    url = base_url.strip().rstrip("/")
    if not url.endswith("/models"):
        url = f"{url}/models" if url.endswith("/v1") else f"{url}/v1/models"
    hdrs = {"Accept": "application/json"}
    if api_key.strip():
        hdrs["Authorization"] = f"Bearer {api_key.strip()}"
    req = urllib.request.Request(url, headers=hdrs, method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = [m.get("id") for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
    return {"ok": True, "url": url, "models": models}


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Universal NexusLLM — Agent Studio</title>
  <style>
    :root {
      --bg:#080d1a; --panel:#0f172a; --card:#131d33; --border:#1e293b;
      --text:#e2e8f0; --muted:#94a3b8; --blue:#3b82f6; --cyan:#06b6d4;
      --green:#10b981; --amber:#f59e0b; --purple:#a855f7; --red:#ef4444;
    }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:14px 24px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; gap:12px; }
    .brand h1 { margin:0; font-size:17px; font-weight:650; letter-spacing:-0.01em; }
    .brand p { margin:2px 0 0; font-size:12px; color:var(--muted); }
    .pill { font-size:12px; padding:5px 11px; border-radius:999px; background:#052e1f; color:#6ee7b7; border:1px solid #047857; white-space:nowrap; }
    .shell { max-width:1380px; margin:18px auto; padding:0 18px 28px; display:grid; grid-template-columns:1.55fr 1fr; gap:16px; align-items:start; }
    @media (max-width:1050px) { .shell { grid-template-columns:1fr; } }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:16px; }
    .card + .card { margin-top:14px; }
    .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
    .tabs { display:flex; gap:6px; border-bottom:1px solid var(--border); padding-bottom:10px; margin-bottom:14px; }
    .tab { background:transparent; color:var(--muted); border:1px solid transparent; border-radius:8px; padding:6px 12px; font-size:13px; cursor:pointer; font-weight:500; }
    .tab.active { background:var(--card); color:var(--text); border-color:#334155; }
    button.btn { background:var(--blue); color:#fff; border:none; border-radius:8px; padding:8px 13px; font-size:13px; font-weight:550; cursor:pointer; transition:0.15s; }
    button.btn:hover { background:#2563eb; }
    button.btn.sec { background:var(--card); color:var(--text); border:1px solid #334155; }
    button.btn.sec:hover { background:#1e293b; }
    button.btn.go { background:#059669; }
    button.btn.go:hover { background:#047857; }
    button:disabled { opacity:0.55; cursor:wait; }
    label { display:block; font-size:11px; text-transform:uppercase; letter-spacing:0.05em; color:var(--muted); margin:10px 0 4px; }
    input, select, textarea { width:100%; background:#060b16; color:var(--text); border:1px solid #334155; border-radius:8px; padding:8px 10px; font-size:13px; font-family:ui-monospace,Consolas,monospace; }
    .grid3 { display:grid; grid-template-columns:1.6fr 1fr 0.7fr; gap:8px; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
    .kpis { display:grid; grid-template-columns:repeat(5, 1fr); gap:8px; margin-bottom:14px; }
    @media (max-width:720px) { .kpis { grid-template-columns:repeat(2,1fr); } }
    .kpi { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px 12px; }
    .kpi .k { font-size:10px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }
    .kpi .v { font-size:16px; font-weight:700; margin-top:3px; }
    .ok { color:#34d399; } .err { color:#f87171; } .warn { color:#fbbf24; }
    .timeline { display:flex; flex-direction:column; gap:8px; max-height:470px; overflow:auto; padding-right:4px; }
    .ev { background:var(--card); border:1px solid var(--border); border-left:3px solid #475569; border-radius:9px; padding:9px 12px; font-size:13px; }
    .ev.log { border-left-color:#64748b; }
    .ev.usage { border-left-color:var(--purple); }
    .ev.read_file { border-left-color:var(--cyan); }
    .ev.write_file { border-left-color:var(--green); }
    .ev.exec { border-left-color:var(--amber); }
    .ev.http { border-left-color:#ec4899; }
    .ev.done { border-left-color:var(--green); background:#07231a; }
    .ev.error { border-left-color:var(--red); background:#2a0e12; }
    .ev-head { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:4px; }
    .tag { font-size:10px; font-weight:700; letter-spacing:0.06em; padding:2px 7px; border-radius:5px; text-transform:uppercase; background:#1e293b; color:#cbd5e1; }
    .mono { font-family:ui-monospace,Consolas,monospace; font-size:12px; color:#cbd5e1; white-space:pre-wrap; word-break:break-word; }
    .kv-grid { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px; }
    .kv { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px 10px; }
    .kv .k { font-size:10px; color:var(--muted); text-transform:uppercase; }
    .kv .v { font-size:14px; font-weight:600; font-family:ui-monospace,Consolas,monospace; margin-top:2px; }
    pre.raw { background:#050914; border:1px solid var(--border); border-radius:9px; padding:12px; font-size:12px; overflow:auto; max-height:440px; margin:0; line-height:1.45; }
    .hidden { display:none !important; }
    .note { font-size:12px; color:var(--muted); margin-top:8px; }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Universal NexusLLM — Agent Studio</h1>
      <p>Protocol v1 WebSocket Runtime · Dual API (Anthropic Cache / OpenAI-Compat) · Parallel Tools · TwinLedger</p>
    </div>
    <span class="pill" id="healthBadge">Connecting...</span>
  </header>

  <div class="shell">
    <div>
      <div class="card">
        <div class="tabs">
          <button class="tab active" id="modeMockBtn" onclick="setMode('mock')">Protocol Mock Scenarios</button>
          <button class="tab" id="modeLiveBtn" onclick="setMode('live')">Live Local / Custom LLM</button>
        </div>

        <div id="mockPanel">
          <div class="row">
            <button class="btn" onclick="runMock('scientific_calc_flow')">Scientific Calc + ODE</button>
            <button class="btn" onclick="runMock('shear_wall_verify')">Shear Wall + AutoFix</button>
            <button class="btn" onclick="runMock('ifc4_dangling_ref')">IFC4 Repair</button>
            <button class="btn sec" onclick="runMock('cost_study_xml')">Cost Study (XML)</button>
          </div>
          <p class="note">Verifies real <code>serve.py</code> WebSocket framing, chunking, validators, and <code>sci_*</code> tools with canned model turns ($0 cost).</p>
        </div>

        <div id="livePanel" class="hidden">
          <div class="grid3">
            <div>
              <label>OpenAI-Compat Base URL (Ollama / vLLM / Fine-Tuned)</label>
              <input id="liveUrl" value="http://127.0.0.1:11434/v1" placeholder="http://127.0.0.1:11434/v1"/>
            </div>
            <div>
              <label>Model Name</label>
              <input id="liveModel" value="qwen2.5-coder:7b" placeholder="model id"/>
            </div>
            <div>
              <label>Max Rounds</label>
              <input id="liveRounds" type="number" value="12" min="1" max="60"/>
            </div>
          </div>
          <div class="grid2">
            <div>
              <label>API Key (optional for local)</label>
              <input id="liveKey" type="password" placeholder="local-key"/>
            </div>
            <div style="display:flex;align-items:flex-end;gap:14px;padding-bottom:6px;font-size:12px;color:var(--muted);">
              <label style="margin:0;display:flex;align-items:center;gap:6px;text-transform:none;"><input id="liveCritic" type="checkbox" style="width:auto;"/> Critic pass</label>
              <label style="margin:0;display:flex;align-items:center;gap:6px;text-transform:none;"><input id="liveSurvey" type="checkbox" style="width:auto;"/> Workspace survey</label>
            </div>
          </div>
          <label>Task Prompt</label>
          <textarea id="livePrompt" rows="3">Convert 72 km/h to m/s using sci_dimensional_check, solve dy/dt = -0.5*y from t=0 to 2 with y(0)=10 using sci_solve_ode, write result.json to /workspace/result.json, then call finish.</textarea>
          <div class="row" style="margin-top:10px;">
            <button class="btn go" id="liveRunBtn" onclick="runLive()">Run Live Agent</button>
            <button class="btn sec" onclick="detectModels()">Detect Local Models</button>
            <span id="probeStatus" class="note" style="margin:0;"></span>
          </div>
          <p class="note">Executes in an isolated temporary <code>/workspace</code> with domain stubs hidden so the agent only sees lean protocol + <code>sci_*</code> tools.</p>
        </div>
      </div>

      <div class="card">
        <div class="kpis">
          <div class="kpi"><div class="k">Status</div><div class="v" id="kStatus">—</div></div>
          <div class="kpi"><div class="k">Frames</div><div class="v" id="kFrames">0</div></div>
          <div class="kpi"><div class="k">In / Out Tokens</div><div class="v" id="kTokens">0 / 0</div></div>
          <div class="kpi"><div class="k">Cached Tokens</div><div class="v" id="kCached">0</div></div>
          <div class="kpi"><div class="k">Elapsed</div><div class="v" id="kTime">—</div></div>
        </div>

        <div class="tabs">
          <button class="tab active" id="vTraceBtn" onclick="setView('trace')">Trace Timeline</button>
          <button class="tab" id="vArtBtn" onclick="setView('artifacts')">Artifacts (<span id="artCount">0</span>)</button>
          <button class="tab" id="vRawBtn" onclick="setView('raw')">Raw JSON</button>
        </div>

        <div id="vTrace" class="timeline">
          <div class="ev log"><div class="ev-head"><span class="tag">READY</span></div><div class="mono">Run a scenario or connect a local LLM to inspect the live Protocol v1 execution trace.</div></div>
        </div>
        <div id="vArt" class="hidden"></div>
        <pre id="vRaw" class="raw hidden">{ "status": "idle" }</pre>
      </div>
    </div>

    <div class="card">
      <h2 style="margin:0 0 4px;font-size:15px;">Scientific Calculator Workbench</h2>
      <p class="note" style="margin:0 0 10px;">Zero-token deterministic local MCP tools (pure Python stdlib, safe AST).</p>
      <label for="calcTool">Tool</label>
      <select id="calcTool" onchange="loadPreset()">
        <option value="sci_eval_expression">sci_eval_expression (eval / derivative / integral / root)</option>
        <option value="sci_dimensional_check">sci_dimensional_check (compound SI/Imperial units)</option>
        <option value="sci_solve_ode">sci_solve_ode (Dormand-Prince RK45)</option>
        <option value="sci_solve_linear_system">sci_solve_linear_system (Ax = b, det, cond)</option>
        <option value="sci_uncertainty_propagate">sci_uncertainty_propagate (linear + Monte Carlo)</option>
        <option value="sci_constants_lookup">sci_constants_lookup (CODATA + eng constants)</option>
      </select>
      <label for="calcArgs">Arguments (JSON)</label>
      <textarea id="calcArgs" rows="7"></textarea>
      <div class="row" style="margin-top:10px;">
        <button class="btn" onclick="runTool()">Execute Tool</button>
        <button class="btn sec" onclick="toggleCalcRaw()">Toggle Raw JSON</button>
      </div>
      <div id="calcCards" class="kv-grid"></div>
      <pre id="calcRaw" class="raw hidden" style="margin-top:10px;">{ "ready": true }</pre>
    </div>
  </div>

  <script>
    const PRESETS = {
      sci_eval_expression: { expression: "sin(x)", mode: "integral", var_name: "x", a: 0, b: 3.141592653589793 },
      sci_dimensional_check: { value: 36, from_unit: "km/h", to_unit: "m/s", check_equals_unit: "m/s" },
      sci_solve_ode: { rhs_expressions: ["v", "-g_0 - 0.05*v*abs(v)"], state_names: ["y", "v"], y0: [100, 10], t_start: 0, t_end: 2 },
      sci_solve_linear_system: { matrix_A: [[2,1,0],[1,3,1],[0,1,2]], vector_b: [1,2,3] },
      sci_uncertainty_propagate: { expression: "m * a", nominal_values: { m: 10, a: 2 }, uncertainties: { m: 0.3, a: 0.08 }, monte_carlo_samples: 2000 },
      sci_constants_lookup: { names: ["c", "h", "k_B", "sigma_sb", "steel_E"] }
    };

    function esc(s) {
      return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
    }

    function setMode(m) {
      document.getElementById("modeMockBtn").classList.toggle("active", m === "mock");
      document.getElementById("modeLiveBtn").classList.toggle("active", m === "live");
      document.getElementById("mockPanel").classList.toggle("hidden", m !== "mock");
      document.getElementById("livePanel").classList.toggle("hidden", m !== "live");
    }

    function setView(v) {
      document.getElementById("vTraceBtn").classList.toggle("active", v === "trace");
      document.getElementById("vArtBtn").classList.toggle("active", v === "artifacts");
      document.getElementById("vRawBtn").classList.toggle("active", v === "raw");
      document.getElementById("vTrace").classList.toggle("hidden", v !== "trace");
      document.getElementById("vArt").classList.toggle("hidden", v !== "artifacts");
      document.getElementById("vRaw").classList.toggle("hidden", v !== "raw");
    }

    function renderResult(d) {
      const stEl = document.getElementById("kStatus");
      stEl.textContent = d.passed ? "PASS" : "FAIL";
      stEl.className = "v " + (d.passed ? "ok" : "err");
      document.getElementById("kFrames").textContent = (d.frames || []).length;
      const t = d.tokens || { input: 0, output: 0, cached: 0 };
      document.getElementById("kTokens").textContent = t.input + " / " + t.output;
      document.getElementById("kCached").textContent = t.cached;
      document.getElementById("kTime").textContent = d.elapsed_ms ? d.elapsed_ms + " ms" : "—";

      const traceEl = document.getElementById("vTrace");
      const cards = [];
      if (d.error) {
        cards.push('<div class="ev error"><div class="ev-head"><span class="tag">ERROR</span></div><div class="mono">' + esc(d.error) + '</div></div>');
      }
      for (const f of (d.frames || [])) {
        let body = "";
        let meta = "";
        if (f.type === "log") body = f.text;
        else if (f.type === "usage") { meta = f.model || ""; body = "in=" + f.input_tokens + " · out=" + f.output_tokens + " · cached=" + f.cache_read_tokens; }
        else if (f.type === "read_file") body = f.path;
        else if (f.type === "write_file") { meta = f.bytes + " B" + (f.append ? " (append)" : ""); body = f.path; }
        else if (f.type === "exec") body = f.command;
        else if (f.type === "http") { meta = f.method; body = f.url; }
        else if (f.type === "done") body = f.final_message;
        else if (f.type === "error") body = f.message;
        cards.push('<div class="ev ' + esc(f.type) + '"><div class="ev-head"><span class="tag">' + esc(f.type) + '</span><span style="font-size:11px;color:#94a3b8;">' + esc(meta) + '</span></div><div class="mono">' + esc(body) + '</div></div>');
      }
      traceEl.innerHTML = cards.join("") || '<div class="ev log"><div class="mono">No frames emitted.</div></div>';

      const arts = d.artifacts || {};
      const keys = Object.keys(arts);
      document.getElementById("artCount").textContent = keys.length;
      const artEl = document.getElementById("vArt");
      artEl.innerHTML = keys.length
        ? keys.map(k => '<div style="margin-bottom:10px;"><div style="font-size:12px;color:#7dd3fc;margin-bottom:4px;font-family:monospace;">' + esc(k) + '</div><pre class="raw">' + esc(arts[k]) + '</pre></div>').join("")
        : '<div class="note">No artifacts written in this run.</div>';

      document.getElementById("vRaw").textContent = JSON.stringify(d, null, 2);
    }

    async function runMock(name) {
      document.getElementById("kStatus").textContent = "RUN...";
      document.getElementById("kStatus").className = "v warn";
      const r = await fetch("/api/run_scenario", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ scenario: name }) });
      renderResult(await r.json());
    }

    async function detectModels() {
      const p = document.getElementById("probeStatus");
      p.textContent = "Probing...";
      const r = await fetch("/api/probe_models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ base_url: document.getElementById("liveUrl").value, api_key: document.getElementById("liveKey").value })
      });
      const d = await r.json();
      if (d.ok && d.models.length) {
        document.getElementById("liveModel").value = d.models[0];
        p.textContent = "Found " + d.models.length + " model(s): " + d.models.slice(0, 3).join(", ");
      } else {
        p.textContent = d.error || "No models found at endpoint";
      }
    }

    async function runLive() {
      const btn = document.getElementById("liveRunBtn");
      btn.disabled = true;
      document.getElementById("kStatus").textContent = "LIVE...";
      document.getElementById("kStatus").className = "v warn";
      try {
        const r = await fetch("/api/run_live", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base_url: document.getElementById("liveUrl").value,
            model_name: document.getElementById("liveModel").value,
            api_key: document.getElementById("liveKey").value,
            max_rounds: Number(document.getElementById("liveRounds").value || 12),
            enable_critic: document.getElementById("liveCritic").checked,
            enable_survey: document.getElementById("liveSurvey").checked,
            instruction: document.getElementById("livePrompt").value
          })
        });
        renderResult(await r.json());
      } finally {
        btn.disabled = false;
      }
    }

    function loadPreset() {
      document.getElementById("calcArgs").value = JSON.stringify(PRESETS[document.getElementById("calcTool").value], null, 2);
    }

    function toggleCalcRaw() {
      document.getElementById("calcRaw").classList.toggle("hidden");
    }

    async function runTool() {
      const t = document.getElementById("calcTool").value;
      const cardsEl = document.getElementById("calcCards");
      const rawEl = document.getElementById("calcRaw");
      try {
        const args = JSON.parse(document.getElementById("calcArgs").value);
        const r = await fetch("/api/tool", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tool: t, args }) });
        const d = await r.json();
        rawEl.textContent = JSON.stringify(d, null, 2);
        const res = d.result || {};
        cardsEl.innerHTML = Object.entries(res).map(([k, v]) =>
          '<div class="kv"><div class="k">' + esc(k) + '</div><div class="v">' + esc(typeof v === "object" ? JSON.stringify(v) : v) + '</div></div>'
        ).join("");
      } catch (err) {
        cardsEl.innerHTML = '<div class="kv"><div class="k">error</div><div class="v err">' + esc(err) + '</div></div>';
      }
    }

    async function checkHealth() {
      try {
        const r = await fetch("/api/health");
        const d = await r.json();
        document.getElementById("healthBadge").textContent = "Online · " + d.sci_count + " sci + " + d.total_count + " total tools";
      } catch (e) {
        document.getElementById("healthBadge").textContent = "Offline";
      }
    }

    loadPreset();
    checkHealth();
    runTool();
  </script>
</body>
</html>
"""


class CockpitHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path.startswith("/?"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", HTML_PAGE.encode("utf-8"))
            return
        if self.path == "/api/health":
            tools = sorted(_REG.list_tools().keys())
            sci_count = sum(1 for t in tools if t.startswith("sci_"))
            self._send(HTTPStatus.OK, "application/json", json.dumps({"ok": True, "sci_count": sci_count, "total_count": len(tools), "tools": tools}).encode("utf-8"))
            return
        self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode("utf-8"))
            return

        if self.path == "/api/tool":
            tool = str(body.get("tool") or "")
            args = body.get("args") or {}
            res = asyncio.run(_REG.call(tool, args))
            self._send(HTTPStatus.OK, "application/json", json.dumps({"tool": tool, "result": res}, indent=2).encode("utf-8"))
            return

        if self.path == "/api/run_scenario":
            scenario = str(body.get("scenario") or "scientific_calc_flow")
            try:
                res = asyncio.run(_run_mock(scenario))
                self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"passed": False, "error": str(exc)}).encode("utf-8"))
            return

        if self.path == "/api/probe_models":
            try:
                res = _probe_models(str(body.get("base_url") or ""), str(body.get("api_key") or ""))
                self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send(HTTPStatus.OK, "application/json", json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}).encode("utf-8"))
            return

        if self.path == "/api/run_live":
            try:
                res = asyncio.run(_run_live_agent(
                    base_url=str(body.get("base_url") or ""),
                    model_name=str(body.get("model_name") or ""),
                    api_key=str(body.get("api_key") or ""),
                    instruction=str(body.get("instruction") or ""),
                    max_rounds=int(body.get("max_rounds") or 12),
                    enable_critic=bool(body.get("enable_critic")),
                    enable_survey=bool(body.get("enable_survey")),
                ))
                self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            except Exception as exc:  # noqa: BLE001
                self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"passed": False, "error": str(exc)}).encode("utf-8"))
            return

        self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')

    def log_message(self, *args: Any) -> None:
        pass


def main() -> None:
    port = int(os.environ.get("WEB_TESTER_PORT") or find_free_port(8788))
    server = ThreadingHTTPServer(("127.0.0.1", port), CockpitHandler)
    print(f"Universal NexusLLM Agent Studio listening on http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
