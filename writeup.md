# Universal NexusLLM PLE Harness — Technical Writeup

- **Repository:** https://github.com/mayankreseracher/Universal-NexusLLM-PLE-Harness-
- **Commit SHA:** `d56be09b5b0c1a031c737d6b32ddfa61fd2b12a0` *(update after final `artifacts/` commit)*
- **Model:** `google-cloud/gemini-3.8-flash`

---

## 1. System Architecture and Design Rationale

The harness separates container transport (`serve.py`, `protocol.py`), agent orchestration (`agent.py`), deterministic state tracking (`twin_ledger.py`), and in-process scientific computation (`mcp_tools/scientific_calc.py`).

![System Architecture](figures/architecture.svg)

Key design choices:
- **Strict PLE Serve Protocol v1 (`protocol.py`):** Every outgoing frame is validated before transmission (`exec`, `read_file`, `write_file`, `http`, `log`, `usage`, `done`, `error`), preventing malformed-frame penalties. WebSocket `max_size` is set to `16 MiB` with automatic `6 MiB` chunked `write_file` (`append: true`) for large CAD/IFC/data deliverables.
- **Dual-API Model Client (`mcp_tools/model_tools.py`):** Supports native Anthropic Messages (`cache_control: {"type": "ephemeral"}` on system prompt, tool schemas, and prior turns, plus `PLE_THINKING_BUDGET`) and OpenAI-compatible endpoints, with exponential-backoff retries on HTTP 429/5xx and automatic HTTP 400 parameter recovery.
- **Immutable-Prefix Context Compaction (`RequestBudget`):** Keeps `messages[:2]` byte-identical across all rounds to maximize KV/prefix cache hits while summarizing older buffering turns into a SHA-256-hashed `EngineeringTwinLedger`.

---

## 2. Tool Selection and Integration Strategy

- **Trimmed Default Schemas:** Simplified domain stubs are disabled by default (`PLE_ENABLE_DOMAIN_STUBS=0`) so the model is not tempted to use preliminary formulas instead of task-specific code calculations, and per-turn schema token overhead stays low.
- **In-Process Scientific Calculator (`scientific_calc.py`):** Six zero-dependency pure-Python tools (`sci_constants_lookup`, `sci_dimensional_check`, `sci_eval_expression`, `sci_solve_linear_system`, `sci_solve_ode` RK45, `sci_uncertainty_propagate`) eliminate multi-turn `exec` boilerplate for routine math, compound SI/Imperial unit checks, ODEs, and uncertainty propagation.
- **Parallel Tool Dispatch & MCP Relay:** Independent tool calls execute concurrently via `asyncio.gather` (capped at 8 concurrent requests), and task-provided Streamable-HTTP MCP servers are auto-discovered and invoked over `http` frames.

---

## 3. Verification and Self-Correction Mechanisms

1. **Turn-1 Workspace Survey:** Maps workspace files and installed Python engineering packages (`numpy`, `scipy`, `sympy`, `ifcopenshell`, `pypdf`, `openpyxl`, `ezdxf`) in one `exec` call.
2. **Multi-Discipline Deliverable Gate & Repair:** Before `finish` is accepted, `agent.py` extracts expected deliverables from the task instruction, verifies existence, non-empty size, and format integrity (`zip`/`docx`/`xlsx` CRC, JSON parse, Python `py_compile`, IFC4 STEP header, PDF `%PDF-`/`%%EOF`), writes `/tmp/ple_checkpoint.md`, and triggers up to 2 targeted repair rounds. A `2700s` (45-minute) reserve is held before the 6-hour deadline for gate + repair.
3. **Fresh-Context Critic Pass:** An independent zero-history reviewer audits written deliverables against the verbatim task instruction and returns `PASS` or `REVISE` issues.

---

## 4. Performance Analysis and Cost Optimization

- **Prompt Caching & Lean Schemas:** Ephemeral cache markers on the immutable system/tool prefix and trimmed tool definitions reduce input token cost over long-horizon trajectories.
- **Dev-Set Results:** `[PENDING — run uv run python eval/run.py against the 29 public dev tasks and generate score-vs-cost Pareto plot]`

---

## 5. Failure Analysis and Lessons Learned

- **Protocol & Local Verification:** Verified `19/19` unit tests and `7/7` strict Protocol v1 mock scenarios (including deliverable gate repair, chunked writes, HTTP 429 retries, and MCP Streamable-HTTP relay).
- **Dev-Set Failure Breakdown:** `[PENDING — populate from eval/run.py artifacts/manifest.json]`
