# Universal NexusLLM PLE Harness

Agent harness for **Physical-Engineering's Last Exam (PLE)** — solving long-horizon civil, structural, electrical, and mechanical engineering tasks over PLE Serve Protocol v1.

Inspired by:
- **UniversalDigitalTwinHarness**: desired vs. reported deliverable ledger (`TwinLedger`), SHA-256 checkpoint hashing, rigid-body dynamics/inertia verification, and multi-discipline deliverable validation.
- **NexusLLM**: `RequestBudget`-style mandatory prefix preservation (Radix/KV cache friendly) + buffering context compaction.

## Directory layout

Works identically both nested under `ple_harness/` and standalone at the repository root:

```text
├── __init__.py            # Package exports
├── protocol.py            # PLE Serve Protocol v1 + MCP Streamable-HTTP relay
├── twin_ledger.py         # Desired vs. reported deliverable hashes & checkpoint ledger
├── serve.py               # WebSocket harness server (0.0.0.0:$PORT, 16 MiB frames)
├── agent.py               # Plan -> execute -> verify -> correct loop (dual tool-calling)
├── harness.py             # taskbridge-compatible shim exposing solve()
├── runner.py              # Local engineering calc + validator smoke check
├── submission.yaml        # PLE harness runtime & model configuration
├── requirements.txt       # Build-time Python deps (httpx, pydantic, websockets)
├── validators.py          # Multi-discipline artifact & syntax/integrity validators
├── mcp_tools/
│   ├── __init__.py        # MCPToolRegistry
│   ├── model_tools.py     # ModelClient (MODEL_BASE_URL, retries, 400 recovery, usage)
│   ├── engineering_tools.py  # shear_wall_calc, footing_settlement_calc, ifc4_validate, cost_estimate_civil, unit_convert_and_check, robotics_dynamics_check
│   ├── scientific_calc.py # sci_constants_lookup, sci_dimensional_check, sci_eval_expression, sci_solve_linear_system, sci_solve_ode, sci_uncertainty_propagate
│   ├── file_tools.py      # Local-only file tools (NOT registered by serve.py)
│   └── command_tools.py   # Local-only command tools (NOT registered by serve.py)
└── tests/
    ├── mock_evaluator.py  # Strict Protocol v1 multi-scenario end-to-end test harness
    ├── web_tester.py      # Interactive browser test cockpit for local verification
    └── test_harness.py    # Unit tests (pytest)
```

## Protocol v1 compliance

| Requirement | Implementation |
|---|---|
| WebSocket on `0.0.0.0:$PORT` within 120s, max frame 16 MiB | `serve.py` (`max_size=16 MiB`) |
| Evaluator -> harness: `task`, `result` | `serve.py` -> isolated per-connection `TaskSession` |
| Harness -> evaluator requests (<=8 concurrent, id <=128): `exec`, `read_file`, `write_file`, `http` | `protocol.py:TaskSession` (validated before send) |
| Chunked `write_file` (<=10 MB/frame, `append: true`) | `TaskSession.write_file()` |
| One-way frames only: `log`, `usage`, `done` (`final_message`), `error` | `protocol.py:TaskSession` (zero unknown frames) |
| Task `mcp_servers` (`streamable-http`) relayed over `http` frames | `protocol.py:MCPHttpClient` |
| `MODEL_BASE_URL` (`/v1` -> `/chat/completions`), `MODEL_API_KEY`, `MODEL_NAME` | `mcp_tools/model_tools.py:ModelClient` |
| Retries on HTTP 429/5xx + HTTP 400 param compatibility | `mcp_tools/model_tools.py:ModelClient` |
| No direct access to task container filesystem | `serve.py` registers only calc helpers; all I/O relays over WS |

## Running tests locally

From the repository root:

```bash
python runner.py
python tests/mock_evaluator.py
python -m pytest tests/test_harness.py -v
python tests/web_tester.py
```
