"""Unit tests for PLE Agent Harness (run via pytest ple_harness/tests/test_harness.py)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

_HARNESS_DIR = Path(__file__).resolve().parents[1]
if _HARNESS_DIR.name != "ple_harness" and str(_HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(_HARNESS_DIR))

try:
    from ple_harness.agent import (
        PLEAgent,
        _build_openai_tool_defs,
        compact_messages,
        extract_expected_deliverables,
        is_unambiguous_done,
        parse_xml_tool_calls,
    )
    from ple_harness.mcp_tools import MCPToolRegistry
    from ple_harness.mcp_tools.engineering_tools import register_engineering_tools
    from ple_harness.mcp_tools.file_tools import register_file_tools
    from ple_harness.mcp_tools.model_tools import ModelClient, resolve_backend, resolve_chat_endpoint
    from ple_harness.mcp_tools.scientific_calc import register_scientific_tools
    from ple_harness.protocol import (
        MAX_FILE_BYTES,
        ProtocolError,
        _parse_jsonrpc_response,
        resolve_task_path,
        truncate_head_tail,
        validate_outgoing_frame,
    )
    from ple_harness.twin_ledger import EngineeringTwinLedger
    from ple_harness.validators import (
        validate_artifact_content,
        validate_artifacts,
        validate_cost_study,
        validate_footing_settlement_memo,
        validate_generic_engineering_file,
        validate_ifc4_model,
        validate_shear_wall_memo,
    )
except ImportError:
    from agent import (  # type: ignore[no-redef]
        PLEAgent,
        _build_openai_tool_defs,
        compact_messages,
        extract_expected_deliverables,
        is_unambiguous_done,
        parse_xml_tool_calls,
    )
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]
    from mcp_tools.engineering_tools import register_engineering_tools  # type: ignore[no-redef]
    from mcp_tools.file_tools import register_file_tools  # type: ignore[no-redef]
    from mcp_tools.model_tools import ModelClient, resolve_backend, resolve_chat_endpoint  # type: ignore[no-redef]
    from mcp_tools.scientific_calc import register_scientific_tools  # type: ignore[no-redef]
    from protocol import (  # type: ignore[no-redef]
        MAX_FILE_BYTES,
        ProtocolError,
        _parse_jsonrpc_response,
        resolve_task_path,
        truncate_head_tail,
        validate_outgoing_frame,
    )
    from twin_ledger import EngineeringTwinLedger  # type: ignore[no-redef]
    from validators import (  # type: ignore[no-redef]
        validate_artifact_content,
        validate_artifacts,
        validate_cost_study,
        validate_footing_settlement_memo,
        validate_generic_engineering_file,
        validate_ifc4_model,
        validate_shear_wall_memo,
    )

HARNESS_DIR = _HARNESS_DIR

VALID_IFC4 = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
FILE_NAME('ok.ifc','2026-12-22T00:00:00',(''),(''),'','','');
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


def test_protocol_rejects_unknown_and_malformed_frames():
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "agent_event", "event": "started"})
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "tool_result_ack", "id": "1"})
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "done", "summary": "Task complete"})  # missing final_message
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "exec", "id": "1", "command": ""})
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "read_file", "id": "1", "path": "/a\x00b"})
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "write_file", "id": "1", "path": "/a", "content_b64": "!!!notb64!!!"})
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "exec", "id": "x" * 129, "command": "ls"})
    too_big = base64.b64encode(b"a" * (MAX_FILE_BYTES + 1)).decode("ascii")
    with pytest.raises(ProtocolError):
        validate_outgoing_frame({"type": "write_file", "id": "1", "path": "/a", "content_b64": too_big})


def test_protocol_accepts_valid_frames():
    validate_outgoing_frame({"type": "log", "text": "hello"})
    validate_outgoing_frame({"type": "usage", "model": "m", "input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 2})
    validate_outgoing_frame({"type": "done", "final_message": "All deliverables verified."})
    validate_outgoing_frame({"type": "error", "message": "boom"})
    validate_outgoing_frame({"type": "write_file", "id": "w1", "path": "/workspace/a.txt", "content_b64": base64.b64encode(b"hi").decode(), "append": True})


def test_resolve_task_path_posix():
    assert resolve_task_path("/workspace", "sub/a.ifc") == "/workspace/sub/a.ifc"
    assert resolve_task_path("/app", "/etc/hosts") == "/etc/hosts"
    assert resolve_task_path("/workspace", "../workspace/b.txt") == "/workspace/b.txt"


def test_parse_sse_and_json_rpc():
    obj = _parse_jsonrpc_response('event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"ok":true}}\n\n', {"Content-Type": "text/event-stream"})
    assert obj["result"] == {"ok": True}
    obj2 = _parse_jsonrpc_response('{"jsonrpc":"2.0","id":2,"result":{"x":42}}', {"Content-Type": "application/json"})
    assert obj2["result"] == {"x": 42}


def test_xml_tool_call_parser_handles_nested_braces_and_errors():
    text = (
        'Step 1:\n'
        '<tool_call>{"tool": "http", "args": {"method": "POST", "url": "http://127.0.0.1:8000/mcp", '
        '"headers": {"Content-Type": "application/json"}, "body": "{\\"a\\": 1}"}}</tool_call>\n'
        '<tool_call>{"tool": "write_file", "args": {"path": "x.txt", "content": "a}b{c}}d"}}</tool_call>\n'
        '<tool_call>{bad json}</tool_call>'
    )
    calls = parse_xml_tool_calls(text)
    assert len(calls) == 3
    assert calls[0]["tool"] == "http"
    assert calls[0]["args"]["headers"] == {"Content-Type": "application/json"}
    assert calls[1]["args"]["content"] == "a}b{c}}d"
    assert calls[2]["tool"] == "__parse_error__"
    assert "parse_error" in calls[2]


def test_is_unambiguous_done_rejects_false_positives():
    assert not is_unambiguous_done("Once that is done, I will verify the shear wall.")
    assert not is_unambiguous_done("I haven't finished checking the IFC file yet.")
    assert not is_unambiguous_done("Next, I will run the cost script.")
    assert not is_unambiguous_done('Task complete <tool_call>{"tool":"exec","args":{"command":"ls"}}</tool_call>')
    assert is_unambiguous_done("Task complete. All deliverables written to /workspace.")
    assert is_unambiguous_done("All deliverables have been verified and saved.")


def test_compact_messages_preserves_tool_pairs_and_system():
    ledger = EngineeringTwinLedger("s1", "/workspace")
    ledger.record_read("/workspace/a.txt", content="hello", size=5)
    ledger.record_write("/workspace/b.txt", "output", 6)
    ledger.record_verification("/workspace/b.txt", "PASS")
    ledger.record_checkpoint(1, "write_file", "wrote /workspace/b.txt")

    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "TASK"},
    ]
    for i in range(15):
        msgs.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"c{i}", "type": "function", "function": {"name": "exec", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": "X" * 500})
    out = compact_messages(msgs, max_chars=2000, files_read=["a.txt"], files_written=["b.txt"], min_keep_tail=6, ledger=ledger)
    assert out[0]["content"] == "SYS"
    assert out[1]["content"] == "TASK"
    assert "Twin Ledger Hash:" in out[2]["content"]
    assert "/workspace/b.txt" in out[2]["content"]
    assert out[3]["role"] != "tool"


def test_twin_inspired_unit_and_robotics_tools_and_generic_validators():
    async def _run():
        reg = MCPToolRegistry()
        register_engineering_tools(reg, ".")

        conv = await reg.call("unit_convert_and_check", {"value": 100.0, "from_unit": "kPa", "to_unit": "psi"})
        assert abs(conv["converted"] - 14.50377377) < 1e-4

        mismatch = await reg.call("unit_convert_and_check", {"value": 10.0, "from_unit": "kN", "to_unit": "MPa"})
        assert "error" in mismatch

        dyn_ok = await reg.call(
            "robotics_dynamics_check",
            {"link_mass_kg": 10.0, "link_length_m": 1.0, "payload_kg": 5.0, "rated_payload_kg": 10.0, "max_joint_torque_nm": 150.0},
        )
        assert dyn_ok["pass"] is True

        dyn_fail = await reg.call(
            "robotics_dynamics_check",
            {"link_mass_kg": 20.0, "link_length_m": 2.0, "payload_kg": 15.0, "rated_payload_kg": 10.0, "max_joint_torque_nm": 100.0},
        )
        assert dyn_fail["pass"] is False

    asyncio.run(_run())

    assert validate_generic_engineering_file("out.json", "{bad") ["status"] == "FAIL"
    assert validate_generic_engineering_file("script.py", "def f(:\n  pass")["status"] == "FAIL"
    assert validate_generic_engineering_file("report.md", "Result: TODO compute")["status"] == "FAIL"
    assert validate_generic_engineering_file("data.csv", "a,b\n1,2\n3")["status"] == "FAIL"
    assert validate_generic_engineering_file("robot.urdf", "<robot><link name='a'/></robot>") is None
    assert validate_artifact_content("ok.json", '{"x": 1.5}') is None


def test_truncate_head_tail():
    text = "HEAD_" * 100 + "MID_" * 500 + "_TAIL" * 100
    t = truncate_head_tail(text, 800, "exec")
    assert len(t) <= 800
    assert t.startswith("HEAD_")
    assert t.endswith("_TAIL")
    assert "truncated" in t


def test_resolve_chat_endpoint_variants():
    with patch.dict(os.environ, {"MODEL_BASE_URL": "http://localhost:4000/v1"}, clear=True):
        assert resolve_chat_endpoint() == ("http://localhost:4000/v1/chat/completions", True)
    with patch.dict(os.environ, {"MODEL_BASE_URL": "http://localhost:4000"}, clear=True):
        assert resolve_chat_endpoint() == ("http://localhost:4000/v1/chat/completions", True)
    with patch.dict(os.environ, {"MODEL_ENDPOINT": "https://gw.example/custom/chat"}, clear=True):
        assert resolve_chat_endpoint() == ("https://gw.example/custom/chat", True)
    with patch.dict(os.environ, {}, clear=True):
        assert resolve_chat_endpoint() == (None, False)


def test_model_client_recovers_from_400_params():
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        seen_payloads.append(body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported parameter: temperature"}})
        if "max_tokens" in body:
            return httpx.Response(400, json={"error": {"message": "Use max_completion_tokens instead"}})
        if "tools" in body:
            return httpx.Response(400, json={"error": {"message": "tools parameter not supported"}})
        return httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            },
        )

    async def _run():
        client = ModelClient(max_retries=1)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            with patch.dict(os.environ, {"MODEL_BASE_URL": "http://mock/v1", "MODEL_API_KEY": "k"}, clear=True):
                res = await client.chat(
                    messages=[{"role": "user", "content": "hi"}],
                    tools=[{"type": "function", "function": {"name": "exec", "parameters": {}}}],
                    temperature=0.2,
                )
            return res
        finally:
            await client.aclose()

    res = asyncio.run(_run())
    assert res["ok"] is True
    assert res["completion"] == "ok"
    assert res["tools_unsupported"] is True
    assert res["usage"] == {"input_tokens": 11, "output_tokens": 7, "cache_read_tokens": 0}
    assert len(seen_payloads) == 4


def test_engineering_tools_math_and_edge_cases():
    async def _run():
        reg = MCPToolRegistry()
        register_engineering_tools(reg, ".")

        # Baseline cooling tower cost matches exact LCC
        c = await reg.call("cost_estimate_civil", {"component_type": "cooling_tower", "quantity": 2, "unit_cost_usd": 15000})
        assert c["initial_cost_usd"] == 30000.0
        assert c["total_life_cycle_cost_usd"] == 38456.37

        # Escalation r == g + replacement + salvage
        c2 = await reg.call(
            "cost_estimate_civil",
            {
                "component_type": "chiller",
                "quantity": 1,
                "unit_cost_usd": 100000,
                "years": 20,
                "discount_rate": 0.05,
                "escalation_rate": 0.05,
                "annual_om_usd": 2000,
                "annual_energy_usd": 3000,
                "replacement_cost_usd": 20000,
                "replacement_year": 10,
                "salvage_value_usd": 10000,
            },
        )
        assert c2["total_life_cycle_cost_usd"] > 100000
        assert c2["present_worth_replacement_usd"] > 0
        assert c2["present_worth_salvage_usd"] > 0

        # Squat shear wall alpha_c = 0.25 vs slender alpha_c = 0.17
        sw_squat = await reg.call("shear_wall_calc", {"wall_height_m": 3, "wall_length_m": 4, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25})
        sw_slender = await reg.call("shear_wall_calc", {"wall_height_m": 10, "wall_length_m": 4, "wall_thickness_m": 0.2, "seismic_coefficient": 0.25})
        assert sw_squat["alpha_c"] == 0.25
        assert sw_slender["alpha_c"] == 0.17
        assert sw_squat["shear_capacity_kN"] == 750.0

        # Footing invalid nu rejected; consolidation included when provided
        bad_f = await reg.call("footing_settlement_calc", {"footing_width_m": 2, "footing_length_m": 3, "load_kN": 500, "soil_elastic_modulus_mpa": 10, "poisson_ratio": 0.5})
        assert "error" in bad_f
        fc = await reg.call(
            "footing_settlement_calc",
            {
                "footing_width_m": 2,
                "footing_length_m": 3,
                "load_kN": 500,
                "soil_elastic_modulus_mpa": 10,
                "clay_thickness_m": 4.0,
                "compression_index_Cc": 0.25,
                "initial_void_ratio_e0": 0.9,
                "initial_effective_stress_kPa": 60.0,
            },
        )
        assert fc["consolidation_settlement_mm"] > 0
        assert fc["total_settlement_mm"] > fc["settlement_mm"]

        # IFC4 catches IFCBUILDINGSTOREY != IFCBUILDING, typo fix IFCPRODUCTDEFINITIONSHAPE, dangling refs, duplicate IDs/GUIDs
        only_storey = VALID_IFC4.replace("#2=IFCBUILDING('1YvctVUKr0kugbFTf53O9L',$,'Main',$,$,$,$,$,.ELEMENT.,$,$,$);\n", "")
        r1 = await reg.call("ifc4_validate", {"ifc_content": only_storey})
        assert r1["checks"]["has_ifcbuilding"] is False
        assert r1["checks"]["has_product_shape"] is True
        assert r1["all_core_present"] is False

        ok_r = await reg.call("ifc4_validate", {"ifc_content": VALID_IFC4})
        assert ok_r["all_core_present"] is True
        assert ok_r["checks"]["has_product_shape"] is True

    asyncio.run(_run())


def test_validators_strict_and_empty_dir():
    assert validate_footing_settlement_memo("summary comment command average pressure 100 kPa shape factor 1.2 consolidation PASS")["status"] == "FAIL"
    assert validate_shear_wall_memo("Aspect ratio 0.75. Shear demand 14.4 kN. Shear capacity 750 kN. D/C 0.019. PASS. ACI 318-19.")["status"] == "PASS"
    assert validate_ifc4_model(VALID_IFC4)["status"] == "PASS"
    assert validate_cost_study("Initial cost $30000. 25-year LCC $38456.37. Discount rate 5%. Present worth $8456.37.")["status"] == "PASS"

    with tempfile.TemporaryDirectory() as tmp:
        assert validate_artifacts(tmp)["overall"] == "FAIL"


def test_file_tools_blocks_prefix_traversal():
    async def _run():
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "work"
            sibling = Path(tmp) / "work_secret"
            base.mkdir()
            sibling.mkdir()
            (sibling / "flag.txt").write_text("SECRET", encoding="utf-8")

            reg = MCPToolRegistry()
            register_file_tools(reg, str(base))
            res = await reg.call("file_read", {"path": "../work_secret/flag.txt"})
            assert "error" in res and "escapes" in res["error"]

    asyncio.run(_run())


def test_standalone_repo_root_import():
    """Verify copying ple_harness/ flat into a dedicated submission repo root imports cleanly."""
    with tempfile.TemporaryDirectory(prefix="ple_standalone_") as tmp:
        dst = Path(tmp) / "Universal-NexusLLM-PLE-Harness-"
        shutil.copytree(HARNESS_DIR, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        proc = subprocess.run(
            [sys.executable, str(dst / "runner.py")],
            cwd=str(dst),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"standalone runner failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "PASS" in proc.stdout

        proc2 = subprocess.run(
            [sys.executable, str(dst / "tests" / "mock_evaluator.py")],
            cwd=str(dst),
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc2.returncode == 0, f"standalone mock_evaluator failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"
        assert "[PASS] chunked_large_write" in proc2.stdout


def test_scientific_calculator_suite():
    async def _run():
        reg = MCPToolRegistry()
        register_scientific_tools(reg)

        # 1. Constants lookup (exact CODATA)
        c = await reg.call("sci_constants_lookup", {"names": ["c", "k_B", "sigma_sb"]})
        assert c["constants"]["c"]["value"] == 299792458.0
        assert c["constants"]["k_B"]["value"] == 1.380649e-23

        # 2. Compound dimensional check & conversion
        u1 = await reg.call("sci_dimensional_check", {"value": 36.0, "from_unit": "km/h", "to_unit": "m/s"})
        assert abs(u1["converted"] - 10.0) < 1e-9
        u2 = await reg.call("sci_dimensional_check", {"value": 1.0, "from_unit": "kN*m", "to_unit": "J", "check_equals_unit": "kg*m^2/s^2"})
        assert abs(u2["converted"] - 1000.0) < 1e-9
        assert u2["dimensional_consistent"] is True
        u_bad = await reg.call("sci_dimensional_check", {"value": 10.0, "from_unit": "kW", "to_unit": "kJ"})
        assert u_bad["dimensional_consistent"] is False

        # 3. Safe AST eval + calculus (integral of sin(x) on [0, pi] == 2) + root + derivative
        integ = await reg.call("sci_eval_expression", {"expression": "sin(x)", "mode": "integral", "var_name": "x", "a": 0.0, "b": 3.141592653589793})
        assert abs(integ["result"] - 2.0) < 1e-7
        deriv = await reg.call("sci_eval_expression", {"expression": "x^3 + 2*x", "mode": "derivative", "var_name": "x", "at_point": 2.0})
        assert abs(deriv["result"] - 14.0) < 1e-5
        root = await reg.call("sci_eval_expression", {"expression": "cos(x) - x", "mode": "root", "var_name": "x", "a": 0.0, "b": 1.0})
        assert abs(root["root"] - 0.73908513) < 1e-6

        # Security: disallow code injection
        bad_expr = await reg.call("sci_eval_expression", {"expression": "__import__('os').system('echo pwn')"})
        assert "error" in bad_expr

        # 4. Linear system Ax = b & det
        lin = await reg.call("sci_solve_linear_system", {"matrix_A": [[2, 1, 0], [1, 3, 1], [0, 1, 2]], "vector_b": [1, 2, 3]})
        assert abs(lin["determinant"] - 8.0) < 1e-7
        assert lin["max_residual"] < 1e-12

        # 5. Adaptive RK45 ODE solver: dy/dt = -0.5*y, y(0)=10 -> y(2)=10*exp(-1)=3.6787944
        ode = await reg.call(
            "sci_solve_ode",
            {"rhs_expressions": ["-0.5 * y"], "state_names": ["y"], "y0": [10.0], "t_start": 0.0, "t_end": 2.0, "tol": 1e-8},
        )
        assert abs(ode["y_final"]["y"] - 3.678794412) < 1e-6

        # 6. Uncertainty propagation (F = m * a)
        unc = await reg.call(
            "sci_uncertainty_propagate",
            {"expression": "m * a", "nominal_values": {"m": 10.0, "a": 2.0}, "uncertainties": {"m": 0.3, "a": 0.08}, "monte_carlo_samples": 1500},
        )
        assert unc["nominal"] == 20.0
        # sqrt((2*0.3)^2 + (10*0.08)^2) = sqrt(0.36 + 0.64) = 1.0
        assert abs(unc["linear_uncertainty"] - 1.0) < 1e-3
        assert unc["ci_95"][0] < 20.0 < unc["ci_95"][1]

    asyncio.run(_run())


def test_anthropic_native_caching_thinking_and_tool_use():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content.decode())))
        return httpx.Response(
            200,
            json={
                "model": "claude-opus-5-5",
                "stop_reason": "tool_use",
                "content": [
                    {"type": "text", "text": "Checking unit conversion."},
                    {"type": "tool_use", "id": "tu_1", "name": "sci_dimensional_check", "input": {"value": 36, "from_unit": "km/h", "to_unit": "m/s"}},
                ],
                "usage": {"input_tokens": 200, "output_tokens": 40, "cache_read_input_tokens": 150},
            },
        )

    async def _run():
        client = ModelClient(max_retries=1)
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            with patch.dict(
                os.environ,
                {
                    "ANTHROPIC_BASE_URL": "https://proxy.example",
                    "ANTHROPIC_API_KEY": "sk-test",
                    "PLE_PROMPT_CACHE": "1",
                    "PLE_THINKING_BUDGET": "2048",
                },
                clear=True,
            ):
                backend, url, _ = resolve_backend()
                assert backend == "anthropic"
                assert url == "https://proxy.example/v1/messages"
                res = await client.chat(
                    messages=[{"role": "system", "content": "SYS"}, {"role": "user", "content": "HI"}],
                    tools=[{"type": "function", "function": {"name": "exec", "description": "run", "parameters": {"type": "object"}}}],
                    max_tokens=8192,
                )
            return res
        finally:
            await client.aclose()

    res = asyncio.run(_run())
    assert res["backend"] == "anthropic"
    assert res["usage"]["cache_read_tokens"] == 150
    assert res["tool_calls"][0]["tool"] == "sci_dimensional_check"
    sent_url, sent_body = seen[0]
    assert sent_url.endswith("/v1/messages")
    assert sent_body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent_body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert sent_body["thinking"] == {"type": "enabled", "budget_tokens": 2048}


def test_trimmed_schemas_and_critic_pass_and_parallel_exec():
    reg = MCPToolRegistry()
    register_engineering_tools(reg, ".")
    register_scientific_tools(reg)

    lean_names = {t["function"]["name"] for t in _build_openai_tool_defs(reg, has_mcp=False, include_domain_stubs=False)}
    assert "shear_wall_calc" not in lean_names
    assert "robotics_dynamics_check" not in lean_names
    assert "sci_solve_ode" in lean_names
    assert "exec" in lean_names

    class _FakeModel:
        def __init__(self):
            self.calls = 0

        async def chat(self, messages, tools=None, temperature=0.2, max_tokens=None):
            self.calls += 1
            if self.calls == 1:
                # Parallel two tool calls (two writes) in one turn
                return {
                    "ok": True,
                    "model": "fake",
                    "completion": "",
                    "tool_calls": [
                        {"id": "p1", "tool": "write_file", "args": {"path": "a.txt", "content": "alpha"}},
                        {"id": "p2", "tool": "write_file", "args": {"path": "b.txt", "content": "beta"}},
                    ],
                    "usage": {"input_tokens": 10, "output_tokens": 10, "cache_read_tokens": 0},
                }
            if self.calls == 2:
                return {
                    "ok": True,
                    "model": "fake",
                    "completion": "",
                    "tool_calls": [{"id": "f1", "tool": "finish", "args": {"final_message": "done"}}],
                    "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0},
                }
            if self.calls == 3:
                # Fresh-context critic call!
                assert "independent strict engineering reviewer" in messages[0]["content"]
                return {
                    "ok": True,
                    "model": "fake",
                    "completion": '{"verdict": "REVISE", "issues": ["Missing unit on b.txt"]}',
                    "tool_calls": [],
                    "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0},
                }
            if self.calls == 4:
                return {
                    "ok": True,
                    "model": "fake",
                    "completion": "",
                    "tool_calls": [{"id": "w3", "tool": "write_file", "args": {"path": "b.txt", "content": "beta kN"}}],
                    "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0},
                }
            return {
                "ok": True,
                "model": "fake",
                "completion": "",
                "tool_calls": [{"id": "f2", "tool": "finish", "args": {"final_message": "Revised b.txt with units."}}],
                "usage": {"input_tokens": 10, "output_tokens": 5, "cache_read_tokens": 0},
            }

        async def aclose(self):
            pass

    async def _run():
        fm = _FakeModel()
        agent = PLEAgent(
            tool_registry=reg,
            model_client=fm,
            enable_domain_stubs=False,
            enable_workspace_survey=True,
            enable_critic_pass=True,
        )
        sent = []
        try:
            from ple_harness.protocol import TaskSession as TS
        except ImportError:
            from protocol import TaskSession as TS  # type: ignore[no-redef]
        session_box = {}

        async def _send_raw(encoded):
            obj = json.loads(encoded)
            sent.append(obj)
            if obj.get("type") in ("exec", "write_file"):
                asyncio.get_running_loop().call_soon(
                    session_box["s"].handle_result,
                    {"type": "result", "id": obj["id"], "ok": True, "result": {"exit_code": 0, "output": "numpy", "size": 5}},
                )

        ts = TS(_send_raw, "s-critic", "Write a.txt and b.txt with units.", "/workspace")
        session_box["s"] = ts
        final_msg = await agent.run_session(ts)
        return final_msg, sent

    final_msg, sent = asyncio.run(_run())
    assert "Revised b.txt" in final_msg
    assert any(m.get("type") == "exec" for m in sent)  # workspace survey executed
    assert sum(1 for m in sent if m.get("type") == "write_file" and m.get("path") != "/tmp/ple_checkpoint.md") == 3
    assert any("critic flagged" in m.get("text", "").lower() for m in sent if m.get("type") == "log")


def test_deliverable_gate_extraction_and_checkpoint():
    paths = extract_expected_deliverables(
        "Read input.csv, compute stress, and write /workspace/report.json and model.ifc.",
        "/workspace",
    )
    assert "/workspace/input.csv" in paths
    assert "/workspace/report.json" in paths
    assert "/workspace/model.ifc" in paths

    reg = MCPToolRegistry()
    register_scientific_tools(reg)

    class _GateModel:
        def __init__(self):
            self.calls = 0

        async def chat(self, messages, tools=None, temperature=0.2, max_tokens=None):
            self.calls += 1
            if self.calls == 1:
                return {"ok": True, "model": "m", "completion": "", "tool_calls": [{"id": "f1", "tool": "finish", "args": {"final_message": "done"}}], "usage": {"input_tokens": 5, "output_tokens": 5, "cache_read_tokens": 0}}
            if self.calls == 2:
                return {"ok": True, "model": "m", "completion": "", "tool_calls": [{"id": "w1", "tool": "write_file", "args": {"path": "report.json", "content": '{"ok": true}'}}], "usage": {"input_tokens": 5, "output_tokens": 5, "cache_read_tokens": 0}}
            return {"ok": True, "model": "m", "completion": "", "tool_calls": [{"id": "f2", "tool": "finish", "args": {"final_message": "Repaired report.json."}}], "usage": {"input_tokens": 5, "output_tokens": 5, "cache_read_tokens": 0}}

        async def aclose(self):
            pass

    async def _run():
        try:
            from ple_harness.protocol import TaskSession as TS
        except ImportError:
            from protocol import TaskSession as TS  # type: ignore[no-redef]
        sent = []
        box = {}
        exec_calls = 0

        async def _send_raw(encoded):
            nonlocal exec_calls
            obj = json.loads(encoded)
            sent.append(obj)
            if obj.get("type") == "exec":
                exec_calls += 1
                out = '["MISSING: /workspace/report.json"]' if exec_calls == 1 else "[]"
                asyncio.get_running_loop().call_soon(
                    box["s"].handle_result,
                    {"type": "result", "id": obj["id"], "ok": True, "result": {"exit_code": 0, "output": out}},
                )
            elif obj.get("type") == "write_file":
                asyncio.get_running_loop().call_soon(
                    box["s"].handle_result,
                    {"type": "result", "id": obj["id"], "ok": True, "result": {"size": 12}},
                )

        ts = TS(_send_raw, "s-gate", "Write /workspace/report.json", "/workspace")
        box["s"] = ts
        agent = PLEAgent(tool_registry=reg, model_client=_GateModel(), enable_domain_stubs=False)
        fm = await agent.run_session(ts)
        return fm, sent

    fm, sent = asyncio.run(_run())
    assert "Repaired report.json" in fm
    assert any(m.get("type") == "write_file" and m.get("path") == "/tmp/ple_checkpoint.md" for m in sent)
    assert any("deliverable gate flagged" in m.get("text", "").lower() for m in sent if m.get("type") == "log")


def test_strict_shear_wall_verifier_catches_inversion_formula_si_and_specs():
    specs = {
        "wall_height_m": 3.0,
        "wall_length_m": 4.0,
        "wall_thickness_m": 0.2,
        "seismic_coefficient": 0.25,
        "concrete_grade_mpa": 25.0,
    }
    # Actual V7 memo failure pattern: inverted wall_length/wall_height = 1.33 + bad Vu formula
    bad_memo = (
        "GIVEN: Wall height 3.0 m, Wall length 4.0 m, Wall thickness 0.2 m, "
        "Seismic coefficient 0.25, Concrete grade 25.0 MPa.\n"
        "Aspect ratio = wall_length / wall_height = 4.0 / 3.0 = 1.33 <= 3.0\n"
        "Shear demand Vu = wall_height x wall_length x seismic_coefficient = 3.0 kN\n"
        "Shear capacity phi*Vn = 750 kN. D/C ratio = 0.019. PASS. ACI 318-19 §18.10.4.1."
    )
    res_bad = validate_shear_wall_memo(bad_memo, specs=specs)
    assert res_bad["status"] == "FAIL"
    assert res_bad["checks"]["correct_ar_convention"] is False
    assert res_bad["checks"]["valid_vu_formula"] is False
    assert res_bad["checks"]["matches_specs"] is False

    # Non-SI unit check
    non_si = (
        "Aspect ratio h_w / l_w = 0.75. Shear demand Vu = 14.4 kN. "
        "Shear capacity phi*Vn = 750 kN (50 ksi steel). D/C ratio = 0.019. PASS. ACI 318-19."
    )
    res_unit = validate_shear_wall_memo(non_si, specs=None)
    assert res_unit["status"] == "FAIL"
    assert res_unit["checks"]["si_units_consistent"] is False

    # Clean ACI 318-19 memo matching specs.json passes
    good_memo = (
        "GIVEN: Wall height h_w = 3.0 m, Wall length l_w = 4.0 m, Wall thickness t = 0.2 m, "
        "Seismic coefficient C = 0.25, Concrete grade f'c = 25.0 MPa.\n"
        "Aspect ratio h_w / l_w = 3.0 / 4.0 = 0.75 <= 3.0.\n"
        "Shear demand Vu = C * W = 0.25 * 57.6 = 14.4 kN.\n"
        "Shear capacity phi*Vn = 0.75 * 1000 = 750 kN. D/C ratio = 0.019 <= 1.0.\n"
        "PASS. Governing code: ACI 318-19 §18.10.4.1."
    )
    res_good = validate_shear_wall_memo(good_memo, specs=specs)
    assert res_good["status"] == "PASS"
