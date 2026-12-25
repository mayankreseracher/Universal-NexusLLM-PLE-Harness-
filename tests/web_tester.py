"""PLE Competition Agent Studio — Interactive Dashboard & Deliverable Gate UI.

Provides:
  1. Task Ingestion Panel (Load from artifacts/ or built-in PLE task presets)
  2. Agent Workflow Panel (color-coded clickable trace: DONE / THINKING / FAILED / WARNING)
  3. Deliverable Gate Panel (Filename | Exists | Size | Format Check | Status + Repair Round)
  4. KPI Dashboard (Score, Cost ($), Time Remaining, Tasks Completed, Gate Pass Rate)
  5. Score-vs-Cost Pareto Plot (live SVG scatter plot updating per task)
  6. Artifacts Panel (generated files with View / Fix actions)
  7. Live Local / Custom LLM Runner & Scientific Calculator Workbench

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
_ARTIFACTS_DIR = _HARNESS_DIR / "artifacts"

if _HARNESS_DIR.name == "ple_harness" and str(_HARNESS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR.parent))
elif str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

try:
    from ple_harness.agent import extract_expected_deliverables
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.protocol import MAX_FRAME_BYTES, REQUEST_TYPES, ProtocolError, validate_outgoing_frame
    from ple_harness.tests import mock_evaluator as me
    from ple_harness.validators import validate_artifact_content
except ImportError:
    from agent import extract_expected_deliverables  # type: ignore[no-redef]
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
    from protocol import MAX_FRAME_BYTES, REQUEST_TYPES, ProtocolError, validate_outgoing_frame  # type: ignore[no-redef]
    from tests import mock_evaluator as me  # type: ignore[no-redef]
    from validators import validate_artifact_content  # type: ignore[no-redef]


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
_LIVE_JOBS: Dict[str, Dict[str, Any]] = {}

import atexit
import threading

_ACTIVE_SERVE_LOCK = threading.Lock()
_ACTIVE_SERVE_PROC: Optional[subprocess.Popen] = None


def _kill_active_serve() -> None:
    global _ACTIVE_SERVE_PROC
    with _ACTIVE_SERVE_LOCK:
        if _ACTIVE_SERVE_PROC is not None and _ACTIVE_SERVE_PROC.poll() is None:
            try:
                _ACTIVE_SERVE_PROC.terminate()
                _ACTIVE_SERVE_PROC.wait(timeout=3)
            except Exception:  # noqa: BLE001
                try:
                    _ACTIVE_SERVE_PROC.kill()
                except Exception:  # noqa: BLE001
                    pass
        _ACTIVE_SERVE_PROC = None


atexit.register(_kill_active_serve)

_BUILTIN_TASKS: List[Dict[str, Any]] = [
    {
        "task_id": "ple-dev-shear-wall-01",
        "instruction": (
            "Read /workspace/specs.json, call shear_wall_calc using its exact dimensions and seismic parameters "
            "(include rho_t >= 0.0025 transverse reinforcement check), and write /workspace/shear_wall_memo.txt "
            "containing: aspect ratio <= 3.0 check, shear demand Vu, nominal shear capacity Vn (concrete + steel), "
            "strength reduction factor phi, design capacity phi*Vn, D/C <= 1.0 check, reinforcement design note "
            "(ACI 318-19 §18.10.2.1), PASS/FAIL verdict, and governing code ACI 318-19 §18.10.4.1. Then call finish."
        ),
        "expected_deliverables": ["/workspace/shear_wall_memo.txt"],
        "hard_constraints": ["ACI 318-19 D/C <= 1.0", "Aspect ratio <= 3.0", "min rho_t >= 0.0025", "SI units (m, kN, MPa)"],
        "scenario": "shear_wall_verify",
    },
    {
        "task_id": "ple-dev-ifc4-02",
        "instruction": (
            "Read /workspace/building.ifc directly with read_file, call ifc4_validate to find dangling STEP #ref IDs, "
            "repair them (point to valid defined entity IDs), write the valid IFC4 file to /workspace/building_fixed.ifc, "
            "re-check with ifc4_validate, and call finish."
        ),
        "expected_deliverables": ["/workspace/building_fixed.ifc"],
        "hard_constraints": ["ISO-10303-21 STEP", "FILE_SCHEMA(('IFC4'))", "0 dangling #refs"],
        "scenario": "ifc4_dangling_ref",
    },
    {
        "task_id": "ple-dev-projectile-03",
        "instruction": "Convert 36 km/h to m/s, solve projectile ODE with drag, propagate kinetic energy uncertainty, save projectile_report.json.",
        "expected_deliverables": ["/workspace/projectile_report.json"],
        "hard_constraints": ["SI units (m/s, J)", "Valid JSON", "95% CI reported"],
        "scenario": "scientific_calc_flow",
    },
    {
        "task_id": "ple-dev-cooling-04",
        "instruction": (
            "No input files exist in /workspace. Call cost_estimate_civil(component_type='cooling_tower', quantity=2, "
            "unit_cost_usd=15000, years=25, discount_rate=0.05), write /workspace/cost_study.txt including initial cost, "
            "25-year study period, 5% discount rate, present worth, and total life-cycle cost (LCC), then call finish."
        ),
        "expected_deliverables": ["/workspace/cost_study.txt"],
        "hard_constraints": ["25-year horizon", "5% discount rate", "Present worth + LCC"],
        "scenario": "cost_study_xml",
    },
]


def _load_artifacts_tasks() -> Dict[str, Any]:
    tasks: List[Dict[str, Any]] = []
    if _ARTIFACTS_DIR.exists():
        for fp in sorted(_ARTIFACTS_DIR.rglob("*.json")):
            try:
                data = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(data, dict) and ("instruction" in data or "task_id" in data or "id" in data):
                    instr = str(data.get("instruction") or "")
                    tid = str(data.get("task_id") or data.get("id") or fp.stem)
                    deliv = data.get("deliverables") or extract_expected_deliverables(instr)
                    tasks.append({
                        "task_id": tid,
                        "instruction": instr,
                        "expected_deliverables": deliv,
                        "hard_constraints": data.get("constraints") or ["Loaded from artifacts/"],
                        "source": str(fp.relative_to(_HARNESS_DIR)),
                    })
            except Exception:  # noqa: BLE001
                continue

    if not tasks:
        hf_cache = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--google--physical-engineerings-last-exam"
        if hf_cache.exists():
            cards_files = sorted(hf_cache.rglob("task_cards.jsonl"))
            if cards_files:
                try:
                    for line in cards_files[-1].read_text(encoding="utf-8").splitlines():
                        if not line.strip():
                            continue
                        c = json.loads(line)
                        tid = str(c.get("task_id") or "")
                        instr = str(c.get("instruction") or "")
                        deliv = c.get("deliverables") or extract_expected_deliverables(instr)
                        domain = str(c.get("domain_name") or c.get("domain") or "engineering")
                        grading = str(c.get("grading") or "")
                        tasks.append({
                            "task_id": tid,
                            "instruction": instr,
                            "expected_deliverables": deliv,
                            "hard_constraints": [f"Domain: {domain}", f"Grading: {grading}", f"Timeout: {c.get('agent_timeout_min', 360)}m"],
                            "source": "hf-dev-set",
                        })
                except Exception:  # noqa: BLE001
                    tasks = []

    return {"from_artifacts": len(tasks) > 0, "tasks": tasks if tasks else _BUILTIN_TASKS}


def _evaluate_gate(expected: List[str], artifacts: Dict[str, str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    specs_dict: Optional[Dict[str, Any]] = None
    if "specs.json" in artifacts:
        try:
            parsed_sp = json.loads(artifacts["specs.json"])
            if isinstance(parsed_sp, dict):
                specs_dict = parsed_sp
        except json.JSONDecodeError:
            specs_dict = None
    seen = set()
    # Evaluate expected deliverables (and non-input generated artifacts; never fail on intentionally broken input `building.ifc`)
    input_names = {"building.ifc"}
    all_paths = list(expected) + [
        f"/workspace/{k}" if not k.startswith("/") else k
        for k in artifacts.keys()
        if k not in input_names or f"/workspace/{k}" in expected
    ]
    for p in all_paths:
        norm = p.lstrip("/")
        if norm.startswith("workspace/"):
            norm = norm[len("workspace/"):]
        if norm in seen:
            continue
        seen.add(norm)
        content = artifacts.get(norm)
        exists = content is not None
        size = len(content.encode("utf-8")) if content is not None else 0
        fmt_status = "PASS"
        detail = "Valid"
        if not exists:
            fmt_status = "FAIL"
            detail = "Missing file"
        elif size == 0:
            fmt_status = "FAIL"
            detail = "Empty file"
        else:
            res = validate_artifact_content(norm, content, specs=specs_dict)
            if res is not None and res.get("status") == "FAIL":
                fmt_status = "FAIL"
                detail = "; ".join(res.get("errors") or ["Validation failed"])
            elif norm.endswith(".json"):
                try:
                    json.loads(content)
                except json.JSONDecodeError as exc:
                    fmt_status = "FAIL"
                    detail = f"Invalid JSON: {exc}"
        rows.append({
            "filename": p,
            "exists": exists,
            "size": size,
            "format_check": detail,
            "status": fmt_status,
        })
    return rows


def _summarize_trace(
    name: str,
    passed: bool,
    frames: List[Dict[str, Any]],
    artifacts: Dict[str, str],
    expected_deliverables: List[str],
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
            txt = f.get("text", "")
            item["text"] = txt
            item["level"] = "WARNING" if ("blocked" in txt.lower() or "flagged" in txt.lower() or "warning" in txt.lower()) else "THINKING"
        elif ftype == "usage":
            usage_count += 1
            it = int(f.get("input_tokens") or 0)
            ot = int(f.get("output_tokens") or 0)
            ct = int(f.get("cache_read_tokens") or 0)
            in_tok += it
            out_tok += ot
            cache_tok += ct
            item.update({"model": f.get("model"), "input_tokens": it, "output_tokens": ot, "cache_read_tokens": ct, "level": "THINKING"})
        elif ftype == "exec":
            item.update({"id": f.get("id"), "command": f.get("command"), "level": "THINKING"})
        elif ftype == "read_file":
            item.update({"id": f.get("id"), "path": f.get("path"), "level": "THINKING"})
        elif ftype == "write_file":
            b = len(base64.b64decode(f["content_b64"])) if f.get("content_b64") else 0
            item.update({"id": f.get("id"), "path": f.get("path"), "bytes": b, "append": bool(f.get("append")), "level": "DONE"})
        elif ftype == "http":
            item.update({"id": f.get("id"), "method": f.get("method"), "url": f.get("url"), "level": "THINKING"})
        elif ftype == "done":
            item.update({"final_message": f.get("final_message", ""), "level": "DONE"})
        elif ftype == "error":
            item.update({"message": f.get("message", ""), "level": "FAILED"})
        compact_frames.append(item)

    gate_rows = _evaluate_gate(expected_deliverables, artifacts)
    # Approximate Opus-tier cost ($15/1M in, $75/1M out, $1.5/1M cached)
    est_cost = (max(0, in_tok - cache_tok) * 15e-6) + (cache_tok * 1.5e-6) + (out_tok * 75e-6)
    score = 1.0 if (passed and all(r["status"] == "PASS" for r in gate_rows)) else 0.0

    return {
        "scenario": name,
        "passed": passed,
        "score": score,
        "cost_usd": round(est_cost, 5),
        "error": error,
        "elapsed_ms": round(elapsed_ms, 1),
        "usage_frames": usage_count,
        "tokens": {"input": in_tok, "output": out_tok, "cached": cache_tok},
        "final_message": final_message,
        "artifacts": artifacts,
        "gate": gate_rows,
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
            out[rel] = raw[:2000].decode("utf-8", errors="replace") if len(raw) > 200_000 else raw.decode("utf-8", errors="replace")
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
        return ("Compute a 25-year cooling tower cost study (qty 2, unit $15000) to /workspace/cost_study.txt.", m, None, ["/workspace/cost_study.txt"])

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
        return ("Read specs.json and write shear_wall_memo.txt.", m, {"specs.json": '{"h": 3.0, "l": 4.0, "t": 0.2, "c": 0.25}'}, ["/workspace/shear_wall_memo.txt"])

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
        return ("Validate building.ifc, fix dangling references, write building_fixed.ifc.", m, {"building.ifc": me.BROKEN_IFC4}, ["/workspace/building_fixed.ifc"])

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
        return ("Convert 36 km/h to m/s, solve projectile ODE with drag, propagate kinetic energy uncertainty, save projectile_report.json.", m, None, ["/workspace/projectile_report.json"])

    raise ValueError(f"Unknown scenario: {name}")


async def _run_mock(name: str) -> Dict[str, Any]:
    t0 = time.perf_counter()
    instr, model_fn, files, expected = _build_mock_scenario(name)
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
        expected_deliverables=expected,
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
    elif norm.startswith("/tmp/"):
        rel = ".tmp/" + norm[len("/tmp/"):]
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
    max_rounds: int = 16,
    enable_critic: bool = False,
    enable_survey: bool = False,
    job_id: Optional[str] = None,
    expected_deliverables: Optional[List[str]] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    serve_port = find_free_port(0)
    frames: List[Dict[str, Any]] = []
    final_message = ""
    error = ""
    passed = False
    expected = list(expected_deliverables) if expected_deliverables else extract_expected_deliverables(instruction, "/workspace")

    def _sync_job(root_dir: Path, done_flag: bool = False) -> Dict[str, Any]:
        snap = _summarize_trace(
            name=f"live:{model_name or 'local'}",
            passed=passed,
            frames=list(frames),
            artifacts=_collect_artifacts(root_dir),
            expected_deliverables=expected,
            final_message=final_message,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            error=error,
        )
        snap["running"] = not done_flag
        if job_id is not None:
            _LIVE_JOBS[job_id] = snap
        return snap

    with tempfile.TemporaryDirectory(prefix="ple_live_") as tmp:
        root = Path(tmp)
        container_wd = "/workspace"
        # Seed sample input files for built-in dev tasks if applicable
        if "specs.json" in instruction and not (root / "specs.json").exists():
            (root / "specs.json").write_text('{"wall_height_m": 3.0, "wall_length_m": 4.0, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25, "concrete_grade_mpa": 25.0}', encoding="utf-8")
        if "building.ifc" in instruction and not (root / "building.ifc").exists():
            (root / "building.ifc").write_text(me.BROKEN_IFC4, encoding="utf-8")

        if not model_name.strip():
            try:
                probed = _probe_models(base_url, api_key)
                if probed.get("models"):
                    model_name = str(probed["models"][0])
            except Exception:  # noqa: BLE001
                pass

        env = dict(os.environ)
        env["PORT"] = str(serve_port)
        env["LOG_LEVEL"] = "WARNING"
        env["MODEL_BASE_URL"] = base_url.strip()
        env["MODEL_NAME"] = model_name.strip()
        env["MODEL_API_KEY"] = api_key.strip() or "local-key"
        env["PLE_MAX_ROUNDS"] = str(max(1, min(int(max_rounds), 60)))
        env["PLE_MAX_TOKENS"] = "4096"
        env["PLE_ENABLE_DOMAIN_STUBS"] = "1"
        env["PLE_ENABLE_CRITIC"] = "1" if enable_critic else "0"
        env["PLE_WORKSPACE_SURVEY"] = "1" if enable_survey else "0"
        env.pop("MODEL_ENDPOINT", None)
        env.pop("ANTHROPIC_BASE_URL", None)

        _kill_active_serve()
        global _ACTIVE_SERVE_PROC
        proc = subprocess.Popen([sys.executable, str(_SERVE)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with _ACTIVE_SERVE_LOCK:
            _ACTIVE_SERVE_PROC = proc
        try:
            await me._wait_for_ws(serve_port, timeout=15.0)
            async with websockets.connect(f"ws://127.0.0.1:{serve_port}", max_size=MAX_FRAME_BYTES) as ws:
                await ws.send(json.dumps({
                    "type": "task",
                    "protocol": 1,
                    "session": f"live-{uuid.uuid4().hex[:8]}",
                    "instruction": instruction,
                    "workdir": container_wd,
                    "limits": {"agent_timeout_sec": 900, "exec_timeout_sec": 30},
                    "mcp_servers": [],
                }))
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=300)
                    msg = json.loads(raw)
                    try:
                        validate_outgoing_frame(msg)
                    except ProtocolError as exc:
                        error = f"Protocol violation: {exc}"
                        break
                    frames.append(msg)
                    _sync_job(root, done_flag=False)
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
                            import shlex as _shlex
                            cmd_str = str(msg["command"])
                            use_shell = True
                            run_cmd: Any = cmd_str
                            # On Windows local testing, execute `python3 -c ...` via active interpreter without cmd.exe single-quote issues
                            if os.name == "nt":
                                import re as _re
                                root_posix = str(root.resolve()).replace("\\", "/")
                                cmd_str = _re.sub(r"/workspace(?=/|$|\s|'|\"|;|&|\))", root_posix, cmd_str)
                                cmd_str = _re.sub(r"/tmp(?=/|$|\s|'|\"|;|&|\))", root_posix + "/.tmp", cmd_str)
                                if cmd_str.lstrip().startswith("python3 "):
                                    try:
                                        argv = _shlex.split(cmd_str, posix=True)
                                        argv[0] = sys.executable
                                        run_cmd = argv
                                        use_shell = False
                                    except ValueError:
                                        run_cmd = f'"{sys.executable}" ' + cmd_str.lstrip()[8:]
                            try:
                                r = subprocess.run(run_cmd, cwd=str(root), shell=use_shell, capture_output=True, text=True, timeout=20.0)
                                combined = (r.stdout or "") + (r.stderr or "")
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"exit_code": r.returncode, "output": combined[:20000], "truncated": len(combined) > 20000, "timed_out": False}}))
                            except subprocess.TimeoutExpired:
                                await ws.send(json.dumps({"type": "result", "id": rid, "ok": True, "result": {"exit_code": -1, "output": "command timed out", "truncated": False, "timed_out": True}}))
                        elif ftype == "http":
                            await ws.send(json.dumps({"type": "result", "id": rid, "ok": False, "error": "http disabled in local live tester"}))
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
        finally:
            _kill_active_serve()

        return _sync_job(root, done_flag=True)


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
  <title>Universal NexusLLM — PLE Competition Agent Studio</title>
  <style>
    :root {
      --bg:#070b14; --panel:#0f172a; --card:#131d33; --border:#1e293b;
      --text:#e2e8f0; --muted:#94a3b8; --blue:#3b82f6; --cyan:#06b6d4;
      --green:#10b981; --amber:#f59e0b; --purple:#a855f7; --red:#ef4444;
    }
    * { box-sizing:border-box; }
    body { margin:0; font-family:Inter,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
    header { padding:12px 22px; background:var(--panel); border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
    header h1 { margin:0; font-size:16px; font-weight:700; }
    header p { margin:2px 0 0; font-size:11px; color:var(--muted); }
    .pill { font-size:12px; padding:4px 10px; border-radius:999px; background:#052e1f; color:#6ee7b7; border:1px solid #047857; }
    .wrap { max-width:1440px; margin:14px auto; padding:0 16px 24px; }
    .kpis { display:grid; grid-template-columns:repeat(5,1fr); gap:10px; margin-bottom:14px; }
    @media (max-width:850px) { .kpis { grid-template-columns:repeat(2,1fr); } }
    .kpi { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:10px 14px; }
    .kpi .k { font-size:10px; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); }
    .kpi .v { font-size:18px; font-weight:700; margin-top:3px; }
    .main-grid { display:grid; grid-template-columns:1.25fr 1fr; gap:14px; align-items:start; }
    @media (max-width:1050px) { .main-grid { grid-template-columns:1fr; } }
    .card { background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; margin-bottom:14px; }
    .card h2 { margin:0 0 10px; font-size:14px; font-weight:650; display:flex; justify-content:space-between; align-items:center; }
    .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
    button.btn { background:var(--blue); color:#fff; border:none; border-radius:7px; padding:7px 12px; font-size:12px; font-weight:600; cursor:pointer; }
    button.btn:hover { background:#2563eb; }
    button.btn.sec { background:var(--card); color:var(--text); border:1px solid #334155; }
    button.btn.go { background:#059669; }
    button.btn.warn { background:#d97706; }
    input, select, textarea { width:100%; background:#060b16; color:var(--text); border:1px solid #334155; border-radius:7px; padding:7px 9px; font-size:12px; font-family:ui-monospace,Consolas,monospace; }
    label { display:block; font-size:10px; text-transform:uppercase; color:var(--muted); margin:8px 0 3px; }
    .ev { background:var(--card); border:1px solid var(--border); border-left:3px solid #475569; border-radius:8px; padding:8px 10px; margin-bottom:7px; cursor:pointer; }
    .ev.DONE { border-left-color:var(--green); }
    .ev.THINKING { border-left-color:var(--cyan); }
    .ev.WARNING { border-left-color:var(--amber); }
    .ev.FAILED { border-left-color:var(--red); }
    .ev-head { display:flex; justify-content:space-between; font-size:11px; font-weight:600; }
    .ev-body { display:none; margin-top:6px; font-family:ui-monospace,Consolas,monospace; font-size:11px; color:#cbd5e1; white-space:pre-wrap; word-break:break-word; }
    .ev.open .ev-body { display:block; }
    table { width:100%; border-collapse:collapse; font-size:12px; }
    th, td { text-align:left; padding:7px 8px; border-bottom:1px solid var(--border); }
    th { font-size:10px; text-transform:uppercase; color:var(--muted); }
    .ok { color:#34d399; font-weight:700; } .err { color:#f87171; font-weight:700; } .warn-t { color:#fbbf24; font-weight:700; }
    pre.raw { background:#050914; border:1px solid var(--border); border-radius:8px; padding:10px; font-size:11px; overflow:auto; max-height:240px; margin:6px 0 0; }
    .timeline { max-height:320px; overflow:auto; }
    .hidden { display:none !important; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Universal NexusLLM — PLE Competition Agent Studio</h1>
      <p>google-cloud/gemini-3.8-flash · Protocol v1 · TwinLedger · Deliverable Gate &amp; Repair</p>
    </div>
    <span class="pill" id="healthBadge">Connecting...</span>
  </header>

  <div class="wrap">
    <!-- 4. KPI DASHBOARD -->
    <div class="kpis">
      <div class="kpi"><div class="k">Score</div><div class="v" id="kScore">—</div></div>
      <div class="kpi"><div class="k">Est. Cost ($)</div><div class="v" id="kCost">$0.0000</div></div>
      <div class="kpi"><div class="k">Time Remaining (6h)</div><div class="v" id="kTime">06:00:00</div></div>
      <div class="kpi"><div class="k">Tasks Completed</div><div class="v" id="kDone">0</div></div>
      <div class="kpi"><div class="k">Gate Pass Rate</div><div class="v" id="kGate">—</div></div>
    </div>

    <div class="main-grid">
      <div>
        <!-- 1. TASK INGESTION PANEL -->
        <div class="card">
          <h2>1. Task Ingestion Panel <button class="btn sec" onclick="loadArtifactsTasks()">Load from artifacts/</button></h2>
          <div class="row" style="margin-bottom:8px;">
            <select id="taskSelect" onchange="selectTask()" style="flex:1;"></select>
            <button class="btn go" id="runTaskBtn" onclick="runSelectedTask()">Run Task (Live AI)</button>
          </div>
          <div style="font-size:12px;background:#060b16;border:1px solid var(--border);border-radius:8px;padding:9px;">
            <div><strong>Task ID:</strong> <span id="tId" style="color:#7dd3fc;">—</span></div>
            <div style="margin-top:4px;"><strong>Instruction:</strong> <span id="tInstr">—</span></div>
            <div style="margin-top:4px;"><strong>Expected Deliverables:</strong> <span id="tDeliv" style="color:#6ee7b7;">—</span></div>
            <div style="margin-top:4px;"><strong>Hard Constraints:</strong> <span id="tConst" style="color:#fcd34d;">—</span></div>
          </div>
          <details style="margin-top:8px;font-size:12px;">
            <summary style="cursor:pointer;color:var(--muted);">Provider / API Key Override (Google Gemini / GCP Proxy / Local llama.cpp)</summary>
            <div class="row" style="margin-top:6px;">
              <select id="providerPreset" onchange="applyProviderPreset()" style="flex:1;">
                <option value="local">Local llama.cpp / Ollama (127.0.0.1:11434)</option>
                <option value="gemini">Google Gemini API (AI Studio Key)</option>
                <option value="gcp_proxy">Google Cloud Model Proxy (localhost:4000)</option>
              </select>
              <input id="liveUrl" value="http://127.0.0.1:11434/v1" style="flex:1.3;" placeholder="Base URL"/>
              <input id="liveModel" value="" style="flex:1;" placeholder="Model ID"/>
            </div>
            <div class="row" style="margin-top:6px;">
              <input id="liveKey" type="password" value="" style="flex:1.5;" placeholder="API Key (AIza... for Gemini, or MODEL_PROXY_KEY)"/>
              <button class="btn sec" onclick="detectModels()">Detect</button>
              <button class="btn" onclick="runLiveCustom()">Run Live LLM</button>
            </div>
            <textarea id="livePrompt" rows="2" style="margin-top:6px;" placeholder="Custom instruction..."></textarea>
          </details>
        </div>

        <!-- 2. AGENT WORKFLOW PANEL -->
        <div class="card">
          <h2>2. Agent Workflow Panel <span style="font-size:11px;color:var(--muted);font-weight:400;">Click entry to expand</span></h2>
          <div id="workflowList" class="timeline">
            <div class="ev THINKING open"><div class="ev-head"><span>🔄 READY</span><span>Protocol v1</span></div><div class="ev-body">Select a task above and click Run Task.</div></div>
          </div>
        </div>

        <!-- 6. ARTIFACTS PANEL -->
        <div class="card">
          <h2>6. Artifacts Panel <span id="artCount" style="font-size:11px;color:var(--muted);">0 files</span></h2>
          <div id="artifactsList"><div style="font-size:12px;color:var(--muted);">No artifacts generated yet.</div></div>
        </div>
      </div>

      <div>
        <!-- 3. DELIVERABLE GATE PANEL -->
        <div class="card">
          <h2>
            3. Deliverable Gate Panel
            <button class="btn warn" id="repairBtn" onclick="triggerRepair()" disabled>Trigger Repair Round [1]</button>
          </h2>
          <table>
            <thead><tr><th>Filename</th><th>Exists</th><th>Size</th><th>Format Check</th><th>Status</th></tr></thead>
            <tbody id="gateBody"><tr><td colspan="5" style="color:var(--muted);">Run a task to evaluate deliverables.</td></tr></tbody>
          </table>
          <div id="gateNote" style="font-size:11px;color:var(--muted);margin-top:8px;"></div>
        </div>

        <!-- 5. SCORE-VS-COST PARETO PLOT -->
        <div class="card">
          <h2>5. Score-vs-Cost Pareto Plot <span style="font-size:11px;color:var(--muted);font-weight:400;">Live per-task</span></h2>
          <svg id="paretoSvg" viewBox="0 0 420 210" width="100%" style="background:#060b16;border:1px solid var(--border);border-radius:8px;">
            <line x1="45" y1="15" x2="45" y2="175" stroke="#334155"/>
            <line x1="45" y1="175" x2="400" y2="175" stroke="#334155"/>
            <text x="220" y="198" text-anchor="middle" fill="#94a3b8" font-size="10">Estimated Cost (USD)</text>
            <text x="14" y="95" text-anchor="middle" fill="#94a3b8" font-size="10" transform="rotate(-90 14 95)">Score (0–1)</text>
            <text x="38" y="22" text-anchor="end" fill="#64748b" font-size="9">1.0</text>
            <text x="38" y="175" text-anchor="end" fill="#64748b" font-size="9">0.0</text>
            <g id="paretoPoints"></g>
          </svg>
        </div>

        <!-- Scientific Calculator Quick Check -->
        <div class="card">
          <h2>Scientific Calculator Quick Check</h2>
          <div class="row" style="margin-bottom:6px;">
            <select id="calcTool" onchange="loadPreset()" style="flex:1;">
              <option value="sci_eval_expression">sci_eval_expression</option>
              <option value="sci_dimensional_check">sci_dimensional_check</option>
              <option value="sci_solve_ode">sci_solve_ode (RK45)</option>
              <option value="sci_solve_linear_system">sci_solve_linear_system</option>
              <option value="sci_uncertainty_propagate">sci_uncertainty_propagate</option>
              <option value="sci_constants_lookup">sci_constants_lookup</option>
            </select>
            <button class="btn" onclick="runTool()">Run</button>
          </div>
          <textarea id="calcArgs" rows="3"></textarea>
          <pre id="calcOut" class="raw" style="max-height:110px;">{}</pre>
        </div>
      </div>
    </div>
  </div>

  <script>
    let TASKS = [];
    let HISTORY = [];
    let REPAIR_ROUND = 1;
    let LAST_RUN = null;
    const OPEN_ARTIFACTS = new Set();
    const OPEN_FRAMES = new Set();

    const PRESETS = {
      sci_eval_expression: { expression: "sin(x)", mode: "integral", var_name: "x", a: 0, b: 3.141592653589793 },
      sci_dimensional_check: { value: 36, from_unit: "km/h", to_unit: "m/s", check_equals_unit: "m/s" },
      sci_solve_ode: { rhs_expressions: ["v", "-g_0 - 0.05*v*abs(v)"], state_names: ["y", "v"], y0: [100, 10], t_start: 0, t_end: 2 },
      sci_solve_linear_system: { matrix_A: [[2,1,0],[1,3,1],[0,1,2]], vector_b: [1,2,3] },
      sci_uncertainty_propagate: { expression: "m * a", nominal_values: { m: 10, a: 2 }, uncertainties: { m: 0.3, a: 0.08 } },
      sci_constants_lookup: { names: ["c", "h", "k_B", "sigma_sb", "steel_E"] }
    };

    function esc(s) { return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;"); }

    async function loadArtifactsTasks() {
      const r = await fetch("/api/artifacts");
      const d = await r.json();
      TASKS = d.tasks || [];
      const sel = document.getElementById("taskSelect");
      sel.innerHTML = TASKS.map((t, i) => '<option value="' + i + '">' + esc(t.task_id) + (d.from_artifacts ? ' [artifacts/]' : ' [preset]') + '</option>').join("");
      selectTask();
    }

    function selectTask() {
      const t = TASKS[Number(document.getElementById("taskSelect").value || 0)];
      if (!t) return;
      document.getElementById("tId").textContent = t.task_id;
      document.getElementById("tInstr").textContent = t.instruction;
      document.getElementById("tDeliv").textContent = (t.expected_deliverables || []).join(", ") || "none";
      document.getElementById("tConst").textContent = (t.hard_constraints || []).join(" · ");
      document.getElementById("livePrompt").value = t.instruction;
    }

    function fmtTimeLeft(ms) {
      const rem = Math.max(0, Math.floor((21600000 - ms) / 1000));
      const h = String(Math.floor(rem / 3600)).padStart(2, "0");
      const m = String(Math.floor((rem % 3600) / 60)).padStart(2, "0");
      const s = String(rem % 60).padStart(2, "0");
      return h + ":" + m + ":" + s;
    }

    function renderRun(d, commitHistory = true) {
      LAST_RUN = d;
      if (commitHistory) {
        HISTORY.push(d);
      }
      const list = commitHistory ? HISTORY : HISTORY.concat([d]);
      const totalTasks = list.length;
      const avgScore = (list.reduce((a, x) => a + (x.score || 0), 0) / totalTasks).toFixed(2);
      const totalCost = list.reduce((a, x) => a + (x.cost_usd || 0), 0).toFixed(5);
      const gatePasses = list.filter(x => (x.gate || []).every(g => g.status === "PASS")).length;

      document.getElementById("kScore").textContent = avgScore;
      document.getElementById("kCost").textContent = "$" + totalCost;
      document.getElementById("kTime").textContent = fmtTimeLeft(d.elapsed_ms || 0);
      document.getElementById("kDone").textContent = totalTasks;
      document.getElementById("kGate").textContent = Math.round((gatePasses / totalTasks) * 100) + "%";

    // Workflow trace
      const wf = document.getElementById("workflowList");
      const frameList = d.frames || [];
      if (frameList.length === 0) {
        const msg = d.error ? ("Error: " + d.error) : (d.running ? "Waiting for first Protocol v1 frame from serve.py..." : "No Protocol v1 frames received for this run.");
        wf.innerHTML = '<div class="ev ' + (d.error ? "FAILED" : "THINKING") + ' open"><div class="ev-head"><span>' + (d.error ? "🔴 FAILED" : "🔄 THINKING") + '</span><span>' + esc(d.scenario || "") + '</span></div><div class="ev-body">' + esc(msg) + '</div></div>';
      } else {
        wf.innerHTML = frameList.map((f, idx) => {
          const lv = f.level || "THINKING";
          const icon = lv === "DONE" ? "🟢" : (lv === "FAILED" ? "🔴" : (lv === "WARNING" ? "⚠️" : "🔄"));
          const summary = f.path || f.command || f.text || f.final_message || f.message || ("in=" + (f.input_tokens || 0) + " out=" + (f.output_tokens || 0));
          const isOpen = OPEN_FRAMES.has(idx) ? " open" : "";
          return '<div class="ev ' + esc(lv) + isOpen + '" onclick="toggleFrame(' + idx + ', this)">' +
            '<div class="ev-head"><span>' + icon + ' ' + esc(lv) + ' · ' + esc(f.type) + '</span><span>' + esc(String(summary).slice(0, 48)) + '</span></div>' +
            '<div class="ev-body">' + esc(JSON.stringify(f, null, 2)) + '</div></div>';
        }).join("");
      }

      // Deliverable Gate
      const gate = d.gate || [];
      document.getElementById("gateBody").innerHTML = gate.map(g =>
        '<tr><td>' + esc(g.filename) + '</td><td>' + (g.exists ? "✅" : "❌") + '</td><td>' + g.size + ' B</td><td>' + esc(g.format_check) + '</td><td class="' + (g.status === "PASS" ? "ok" : "err") + '">' + (g.status === "PASS" ? "✅ PASS" : "❌ FAIL") + '</td></tr>'
      ).join("") || '<tr><td colspan="5">No deliverables checked.</td></tr>';
      const hasFail = gate.some(g => g.status === "FAIL");
      const rBtn = document.getElementById("repairBtn");
      rBtn.disabled = !hasFail;
      rBtn.textContent = "Trigger Repair Round [" + REPAIR_ROUND + "]";

      // Artifacts
      const arts = d.artifacts || {};
      const keys = Object.keys(arts);
      document.getElementById("artCount").textContent = keys.length + " file(s)";
      document.getElementById("artifactsList").innerHTML = keys.map(k => {
        const hid = OPEN_ARTIFACTS.has(k) ? "" : " hidden";
        const enc = encodeURIComponent(k);
        return '<div style="margin-bottom:8px;"><div class="row" style="justify-content:space-between;"><strong style="font-size:12px;color:#7dd3fc;">' + esc(k) + '</strong>' +
          '<div class="row"><button class="btn sec" onclick="toggleArt(\\'' + enc + '\\')">' + (OPEN_ARTIFACTS.has(k) ? "Hide" : "View") + '</button><button class="btn warn" onclick="triggerRepair()">Fix</button></div></div>' +
          '<pre class="raw' + hid + '" data-art="' + enc + '">' + esc(arts[k]) + '</pre></div>';
      }).join("") || '<div style="font-size:12px;color:var(--muted);">No files written.</div>';

      // Pareto plot
      const maxCost = Math.max(0.01, ...HISTORY.map(x => x.cost_usd || 0));
      document.getElementById("paretoPoints").innerHTML = HISTORY.map((x, i) => {
        const cx = 45 + ((x.cost_usd || 0) / maxCost) * 340;
        const cy = 175 - (x.score || 0) * 150;
        const fill = (x.score || 0) >= 1 ? "#10b981" : "#ef4444";
        return '<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) + '" r="5" fill="' + fill + '"><title>' + esc(x.scenario) + ' ($' + x.cost_usd + ', score=' + x.score + ')</title></circle>';
      }).join("");
    }

    function toggleFrame(idx, el) {
      if (OPEN_FRAMES.has(idx)) OPEN_FRAMES.delete(idx); else OPEN_FRAMES.add(idx);
      el.classList.toggle("open");
    }

    function toggleArt(encKey) {
      const k = decodeURIComponent(encKey);
      if (OPEN_ARTIFACTS.has(k)) OPEN_ARTIFACTS.delete(k); else OPEN_ARTIFACTS.add(k);
      const pre = document.querySelector('pre[data-art="' + encKey + '"]');
      if (pre) {
        pre.classList.toggle("hidden", !OPEN_ARTIFACTS.has(k));
        const btn = pre.previousElementSibling.querySelector("button.sec");
        if (btn) btn.textContent = OPEN_ARTIFACTS.has(k) ? "Hide" : "View";
      }
    }

    async function runSelectedTask() {
      const btn = document.getElementById("runTaskBtn");
      btn.disabled = true;
      btn.textContent = "Running AI...";
      document.getElementById("workflowList").innerHTML = '<div class="ev THINKING open"><div class="ev-head"><span>🔄 THINKING</span><span>Calling live model...</span></div><div class="ev-body">Executing serve.py against ' + esc(document.getElementById("liveUrl").value) + '</div></div>';
      try {
        await runLiveCustom();
      } finally {
        btn.disabled = false;
        btn.textContent = "Run Task (Live AI)";
      }
    }

    async function _pollJob(jobId) {
      while (true) {
        await new Promise(res => setTimeout(res, 1500));
        const pr = await fetch("/api/run_status?id=" + encodeURIComponent(jobId));
        const snap = await pr.json();
        renderRun(snap, !snap.running);
        if (!snap.running) break;
      }
    }

    async function triggerRepair() {
      if (!LAST_RUN) return;
      const rBtn = document.getElementById("repairBtn");
      const runBtn = document.getElementById("runTaskBtn");
      rBtn.disabled = true;
      runBtn.disabled = true;
      const failing = (LAST_RUN.gate || []).filter(g => g.status === "FAIL");
      const issuesText = failing.length
        ? failing.map(g => g.filename + ": " + g.format_check).join("; ")
        : "Re-verify all deliverables";
      document.getElementById("gateNote").textContent = "Running targeted repair round " + REPAIR_ROUND + " (" + issuesText + ")...";
      try {
        const r = await fetch("/api/repair", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scenario: LAST_RUN.scenario,
            round: REPAIR_ROUND,
            issues: failing,
            base_url: document.getElementById("liveUrl").value,
            model_name: document.getElementById("liveModel").value,
            api_key: document.getElementById("liveKey").value,
          }),
        });
        const data = await r.json();
        if (data.job_id) {
          await _pollJob(data.job_id);
        } else {
          renderRun(data);
        }
        REPAIR_ROUND += 1;
        document.getElementById("gateNote").textContent = "Targeted repair round completed — gate re-evaluated.";
      } finally {
        runBtn.disabled = false;
      }
    }

    function applyProviderPreset() {
      const p = document.getElementById("providerPreset").value;
      if (p === "gemini") {
        document.getElementById("liveUrl").value = "https://generativelanguage.googleapis.com/v1beta/openai";
        document.getElementById("liveModel").value = "gemini-2.5-flash";
      } else if (p === "gcp_proxy") {
        document.getElementById("liveUrl").value = "http://127.0.0.1:4000/v1";
        document.getElementById("liveModel").value = "gemini-3.8-flash";
      } else {
        document.getElementById("liveUrl").value = "http://127.0.0.1:11434/v1";
        document.getElementById("liveModel").value = "";
      }
    }

    async function detectModels() {
      const r = await fetch("/api/probe_models", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ base_url: document.getElementById("liveUrl").value, api_key: document.getElementById("liveKey").value }) });
      const d = await r.json();
      if (d.ok && d.models.length) document.getElementById("liveModel").value = d.models[0];
    }

    async function runLiveCustom() {
      const selTask = TASKS[Number(document.getElementById("taskSelect").value || 0)];
      const r = await fetch("/api/run_live", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          base_url: document.getElementById("liveUrl").value,
          model_name: document.getElementById("liveModel").value,
          api_key: document.getElementById("liveKey").value,
          instruction: document.getElementById("livePrompt").value,
          expected_deliverables: (selTask && selTask.expected_deliverables) || [],
          max_rounds: 16,
          enable_critic: false,
          enable_survey: false
        })
      });
      const startData = await r.json();
      if (!startData.job_id) { renderRun(startData); return; }
      await _pollJob(startData.job_id);
    }

    function loadPreset() { document.getElementById("calcArgs").value = JSON.stringify(PRESETS[document.getElementById("calcTool").value], null, 2); }
    async function runTool() {
      const r = await fetch("/api/tool", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ tool: document.getElementById("calcTool").value, args: JSON.parse(document.getElementById("calcArgs").value) }) });
      document.getElementById("calcOut").textContent = JSON.stringify((await r.json()).result, null, 2);
    }

    async function checkHealth() {
      const r = await fetch("/api/health");
      const d = await r.json();
      document.getElementById("healthBadge").textContent = "Online · " + d.sci_count + " sci + " + d.total_count + " total tools";
    }

    loadPreset();
    checkHealth();
    loadArtifactsTasks();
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
            self._send(HTTPStatus.OK, "application/json", json.dumps({"ok": True, "sci_count": sci_count, "total_count": len(tools)}).encode("utf-8"))
            return
        if self.path == "/api/artifacts":
            self._send(HTTPStatus.OK, "application/json", json.dumps(_load_artifacts_tasks()).encode("utf-8"))
            return
        if self.path.startswith("/api/run_status"):
            jid = self.path.split("id=", 1)[1].split("&", 1)[0] if "id=" in self.path else ""
            snap = _LIVE_JOBS.get(jid) or {"running": False, "passed": False, "error": "unknown job", "frames": [], "gate": [], "artifacts": {}, "tokens": {"input": 0, "output": 0, "cached": 0}}
            self._send(HTTPStatus.OK, "application/json", json.dumps(snap).encode("utf-8"))
            return
        self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        body = json.loads(raw.decode("utf-8")) if raw else {}

        if self.path == "/api/tool":
            res = asyncio.run(_REG.call(str(body.get("tool") or ""), body.get("args") or {}))
            self._send(HTTPStatus.OK, "application/json", json.dumps({"result": res}).encode("utf-8"))
            return
        if self.path == "/api/run_scenario":
            res = asyncio.run(_run_mock(str(body.get("scenario") or "scientific_calc_flow")))
            self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            return
        if self.path == "/api/repair":
            import threading
            scen = str(body.get("scenario") or "")
            issues = body.get("issues") or []
            if scen.startswith("live:"):
                model_name = scen.split(":", 1)[1]
                if model_name == "local":
                    model_name = ""
                issue_lines = "\n".join(f"- {i.get('filename')}: {i.get('format_check')}" for i in issues) or "- Re-verify all deliverables"
                repair_prompt = f"REPAIR ROUND {body.get('round', 1)}: Fix these deliverable gate issues and call finish:\n{issue_lines}"
                jid = uuid.uuid4().hex[:10]
                _LIVE_JOBS[jid] = {"running": True, "scenario": scen, "passed": False, "frames": [], "gate": [], "artifacts": {}, "tokens": {"input": 0, "output": 0, "cached": 0}}
                def _bg_rep():
                    asyncio.run(_run_live_agent(
                        base_url=str(body.get("base_url") or "http://127.0.0.1:11434/v1"),
                        model_name=model_name,
                        api_key=str(body.get("api_key") or ""),
                        instruction=repair_prompt,
                        max_rounds=10,
                        enable_critic=False,
                        enable_survey=False,
                        job_id=jid,
                    ))
                threading.Thread(target=_bg_rep, daemon=True).start()
                self._send(HTTPStatus.OK, "application/json", json.dumps({"ok": True, "job_id": jid}).encode("utf-8"))
            else:
                res = asyncio.run(_run_mock(scen or "shear_wall_verify"))
                self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            return
        if self.path == "/api/probe_models":
            try:
                res = _probe_models(str(body.get("base_url") or ""), str(body.get("api_key") or ""))
            except Exception as exc:  # noqa: BLE001
                res = {"ok": False, "error": str(exc)}
            self._send(HTTPStatus.OK, "application/json", json.dumps(res).encode("utf-8"))
            return
        if self.path == "/api/run_live":
            import threading
            jid = uuid.uuid4().hex[:10]
            _LIVE_JOBS[jid] = {"running": True, "scenario": "live", "passed": False, "frames": [], "gate": [], "artifacts": {}, "tokens": {"input": 0, "output": 0, "cached": 0}}
            def _bg():
                asyncio.run(_run_live_agent(
                    base_url=str(body.get("base_url") or ""),
                    model_name=str(body.get("model_name") or ""),
                    api_key=str(body.get("api_key") or ""),
                    instruction=str(body.get("instruction") or ""),
                    max_rounds=int(body.get("max_rounds") or 16),
                    enable_critic=bool(body.get("enable_critic")),
                    enable_survey=bool(body.get("enable_survey")),
                    job_id=jid,
                    expected_deliverables=body.get("expected_deliverables") or None,
                ))
            threading.Thread(target=_bg, daemon=True).start()
            self._send(HTTPStatus.OK, "application/json", json.dumps({"ok": True, "job_id": jid}).encode("utf-8"))
            return
        self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')

    def log_message(self, *args: Any) -> None:
        pass


def main() -> None:
    port = int(os.environ.get("WEB_TESTER_PORT") or find_free_port(8788))
    server = ThreadingHTTPServer(("127.0.0.1", port), CockpitHandler)
    print(f"PLE Competition Agent Studio listening on http://127.0.0.1:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
