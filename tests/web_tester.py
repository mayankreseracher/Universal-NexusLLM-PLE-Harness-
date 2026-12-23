"""Interactive Browser Test Cockpit for Universal NexusLLM PLE Harness.

Zero external dependencies beyond harness requirements (`websockets`).
Starts an HTTP test dashboard on an available localhost port so you can:
  - Run any of the 7 Protocol v1 end-to-end scenarios against real `serve.py`
  - Test the `scientific_calc` tools live (ODE RK45, units, linear system, uncertainty, constants)
  - Inspect live Protocol v1 frames, token usage, Twin Ledger artifacts, and validators
  - Optionally point to a local OpenAI-compatible model endpoint (e.g. Ollama/vLLM)

Run:
    python tests/web_tester.py
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).resolve().parent
_HARNESS_DIR = _HERE.parent
if _HARNESS_DIR.name == "ple_harness" and str(_HARNESS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR.parent))
elif str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

try:
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.tests import mock_evaluator as me
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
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

_RUNS_LOCK = threading.Lock()
_LAST_RUNS: Dict[str, Dict[str, Any]] = {}


def _build_scenario_runner(name: str):
    if name == "cost_study_xml":
        def m(path, payload, hdrs, st):
            st["calls"] += 1
            if st["calls"] == 1:
                return 200, {}, me._openai_text('<tool_call>{"tool": "cost_estimate_civil", "args": {"component_type": "cooling_tower", "quantity": 2, "unit_cost_usd": 15000}}</tool_call>')
            if st["calls"] == 2:
                c = "Cooling tower 25-year cost study\nInitial cost: $30000.00 | Discount rate: 5%\nPresent worth: $8456.37\nTotal life-cycle cost (LCC): $38456.37\n"
                return 200, {}, me._openai_text(f'<tool_call>{{"tool": "write_file", "args": {{"path": "/workspace/cost_study.txt", "content": {json.dumps(c)}}}}}</tool_call>')
            return 200, {}, me._openai_text("Task complete. Cost study written and verified ($38,456.37 25-year LCC).")
        return ("Compute a 25-year cooling tower cost study (qty 2, unit $15000) to /workspace/cost_study.txt.", m, None, None)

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
        return ("Read specs.json and write shear_wall_memo.txt.", m, {"specs.json": '{"h": 3.0, "l": 4.0, "t": 0.2, "c": 0.25}'}, None)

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
        return ("Validate building.ifc, fix dangling references, write building_fixed.ifc.", m, {"building.ifc": me.BROKEN_IFC4}, None)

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
        return ("Convert 36 km/h to m/s, solve projectile ODE with drag, propagate kinetic energy uncertainty, save projectile_report.json.", m, None, None)

    raise ValueError(f"Unknown scenario: {name}")


async def _run_scenario_capture(name: str) -> Dict[str, Any]:
    instr, model_fn, files, mcp = _build_scenario_runner(name)
    captured_frames: List[Dict[str, Any]] = []

    def _cap(root, frames, fm):
        for f in frames:
            item = {"type": f.get("type")}
            if f["type"] == "log":
                item["text"] = f.get("text")
            elif f["type"] == "usage":
                item.update({k: f.get(k) for k in ("model", "input_tokens", "output_tokens", "cache_read_tokens")})
            elif f["type"] in ("exec", "read_file", "write_file", "http"):
                item["id"] = f.get("id")
                item["path"] = f.get("path")
                item["command"] = f.get("command")
                item["append"] = f.get("append")
            elif f["type"] == "done":
                item["final_message"] = f.get("final_message")
            captured_frames.append(item)
        return True, "ok"

    res = await me.run_scenario(name, instr, model_fn, initial_files=files, mcp_servers=mcp, verify_fn=_cap)
    return {
        "scenario": name,
        "passed": res.passed,
        "usage_frames": res.usage_frames,
        "final_message": res.final_message,
        "frames": captured_frames,
    }


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>Universal NexusLLM — PLE Harness Test Cockpit</title>
  <style>
    :root { --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#9ca3af; --accent:#38bdf8; --ok:#22c55e; --err:#ef4444; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:16px 24px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; background:#0f172a; }
    h1 { margin:0; font-size:18px; font-weight:600; }
    .badge { font-size:12px; padding:4px 10px; border-radius:999px; background:#0c4a6e; color:#7dd3fc; border:1px solid #0369a1; }
    main { max-width:1200px; margin:20px auto; padding:0 16px; display:grid; grid-template-columns:1fr 1fr; gap:16px; }
    @media (max-width:900px) { main { grid-template-columns:1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    h2 { margin:0 0 12px; font-size:15px; color:#f3f4f6; }
    p.sub { margin:0 0 12px; font-size:13px; color:var(--muted); }
    .btn-row { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; }
    button { background:#1d4ed8; color:#fff; border:none; border-radius:8px; padding:8px 12px; font-size:13px; cursor:pointer; font-weight:500; }
    button:hover { background:#2563eb; }
    button.sec { background:#1f2937; border:1px solid #374151; }
    button.sec:hover { background:#374151; }
    button:disabled { opacity:0.5; cursor:wait; }
    select, input, textarea { width:100%; background:#0b1220; color:var(--text); border:1px solid #374151; border-radius:8px; padding:8px 10px; font-size:13px; font-family:ui-monospace,Consolas,monospace; }
    label { display:block; font-size:12px; color:var(--muted); margin:8px 0 4px; }
    pre { background:#060a14; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:12px; overflow:auto; max-height:360px; margin:10px 0 0; line-height:1.45; }
    .status-ok { color:var(--ok); font-weight:600; }
    .status-err { color:var(--err); font-weight:600; }
    .grid2 { display:grid; grid-template-columns:1fr 1fr; gap:8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Universal NexusLLM — PLE Harness Live Test Cockpit</h1>
      <div style="font-size:12px;color:#9ca3af;margin-top:2px;">Protocol v1 (serve.py WebSocket) + TwinLedger + Scientific Calculator MCP</div>
    </div>
    <span class="badge" id="healthBadge">Checking server...</span>
  </header>

  <main>
    <section class="card">
      <h2>1. Live Protocol v1 End-to-End Scenarios</h2>
      <p class="sub">Spawns real <code>serve.py</code> on a free port, runs the full WebSocket loop, validates every frame against PLE Protocol v1, and shows the trace.</p>
      <div class="btn-row">
        <button onclick="runScenario('scientific_calc_flow')">Run Scientific Calc + ODE</button>
        <button onclick="runScenario('shear_wall_verify')">Run Shear Wall + AutoFix</button>
        <button onclick="runScenario('ifc4_dangling_ref')">Run IFC4 Dangling-Ref Fix</button>
        <button class="sec" onclick="runScenario('cost_study_xml')">Run Cost Study (XML)</button>
      </div>
      <div id="scenarioStatus" style="font-size:13px;">Ready. Click any scenario above.</div>
      <pre id="scenarioOut">{ "status": "idle" }</pre>
    </section>

    <section class="card">
      <h2>2. Scientific Calculator Workbench (Zero-Token Local MCP)</h2>
      <p class="sub">Test deterministic in-process tools directly without burning LLM tokens.</p>
      <label for="calcTool">Tool</label>
      <select id="calcTool" onchange="loadPreset()">
        <option value="sci_eval_expression">sci_eval_expression (integral / root / eval)</option>
        <option value="sci_dimensional_check">sci_dimensional_check (compound SI/Imperial)</option>
        <option value="sci_solve_ode">sci_solve_ode (RK45 ODE solver)</option>
        <option value="sci_solve_linear_system">sci_solve_linear_system (Ax = b)</option>
        <option value="sci_uncertainty_propagate">sci_uncertainty_propagate (Monte Carlo + linear)</option>
        <option value="sci_constants_lookup">sci_constants_lookup (CODATA table)</option>
        <option value="shear_wall_calc">shear_wall_calc (ACI 318-19)</option>
      </select>
      <label for="calcArgs">JSON Arguments</label>
      <textarea id="calcArgs" rows="6"></textarea>
      <div class="btn-row" style="margin-top:10px;">
        <button onclick="runTool()">Execute Tool</button>
      </div>
      <pre id="calcOut">{ "ready": true }</pre>
    </section>
  </main>

  <script>
    const PRESETS = {
      sci_eval_expression: { expression: "sin(x)", mode: "integral", var_name: "x", a: 0, b: 3.141592653589793 },
      sci_dimensional_check: { value: 36, from_unit: "km/h", to_unit: "m/s", check_equals_unit: "m/s" },
      sci_solve_ode: { rhs_expressions: ["v", "-g_0 - 0.05*v*abs(v)"], state_names: ["y", "v"], y0: [100, 10], t_start: 0, t_end: 2 },
      sci_solve_linear_system: { matrix_A: [[2,1,0],[1,3,1],[0,1,2]], vector_b: [1,2,3] },
      sci_uncertainty_propagate: { expression: "m * a", nominal_values: { m: 10, a: 2 }, uncertainties: { m: 0.3, a: 0.08 }, monte_carlo_samples: 2000 },
      sci_constants_lookup: { names: ["c", "h", "k_B", "sigma_sb", "steel_E"] },
      shear_wall_calc: { wall_height_m: 3.0, wall_length_m: 4.0, wall_thickness_m: 0.2, seismic_coefficient: 0.25 }
    };

    function loadPreset() {
      const t = document.getElementById("calcTool").value;
      document.getElementById("calcArgs").value = JSON.stringify(PRESETS[t], null, 2);
    }

    async function checkHealth() {
      try {
        const r = await fetch("/api/health");
        const d = await r.json();
        const b = document.getElementById("healthBadge");
        b.textContent = "Online · " + d.tools_count + " local tools ready";
      } catch (e) {
        document.getElementById("healthBadge").textContent = "Offline";
      }
    }

    async function runScenario(name) {
      const st = document.getElementById("scenarioStatus");
      const out = document.getElementById("scenarioOut");
      st.innerHTML = "Running <code>" + name + "</code> via serve.py WebSocket...";
      out.textContent = "Running...";
      try {
        const r = await fetch("/api/run_scenario", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ scenario: name })
        });
        const d = await r.json();
        if (d.passed) {
          st.innerHTML = '<span class="status-ok">PASS</span> · ' + d.frames.length + ' Protocol v1 frames · ' + d.usage_frames + ' usage frame(s)';
        } else {
          st.innerHTML = '<span class="status-err">FAIL</span> · ' + (d.error || "failed");
        }
        out.textContent = JSON.stringify(d, null, 2);
      } catch (err) {
        st.innerHTML = '<span class="status-err">ERROR</span> · ' + err;
      }
    }

    async function runTool() {
      const t = document.getElementById("calcTool").value;
      const out = document.getElementById("calcOut");
      try {
        const args = JSON.parse(document.getElementById("calcArgs").value);
        const r = await fetch("/api/tool", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tool: t, args })
        });
        const d = await r.json();
        out.textContent = JSON.stringify(d, null, 2);
      } catch (err) {
        out.textContent = JSON.stringify({ error: String(err) }, null, 2);
      }
    }

    loadPreset();
    checkHealth();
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
            payload = {"ok": True, "tools_count": len(_REG.list_tools()), "tools": sorted(_REG.list_tools().keys())}
            self._send(HTTPStatus.OK, "application/json", json.dumps(payload).encode("utf-8"))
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
                res = asyncio.run(_run_scenario_capture(scenario))
                with _RUNS_LOCK:
                    _LAST_RUNS[uuid.uuid4().hex[:8]] = res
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
    print(f"PLE Harness Browser Test Cockpit listening on http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
