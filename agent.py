"""PLE Agent — plan -> execute -> verify -> correct loop over PLE Serve Protocol v1.

Key capabilities:
  - Dual tool calling: native OpenAI `tools`/`tool_calls` with automatic fallback
    to a brace-balanced `<tool_call>{...}</tool_call>` JSON parser.
  - Strict protocol compliance: emits only official `exec`, `read_file`,
    `write_file`, `http`, `log`, `usage`, `done`, `error` frames.
  - Task MCP server discovery & relay via Streamable-HTTP over `http` frames.
  - Automatic head+tail truncation and context compaction for long 6-hour runs.
  - Time-budget awareness with wrap-up grace window so partial deliverables and
    a rich `final_message` are always submitted before timeout.
  - Deterministic pre-`done` self-verification via `validators.py` with bounded
    correction nudges.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shlex
import time
import uuid
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

try:
    from ple_harness.mcp_tools.model_tools import ModelClient
    from ple_harness.protocol import (
        MCPHttpClient,
        TaskSession,
        resolve_task_path,
        truncate_head_tail,
    )
    from ple_harness.twin_ledger import EngineeringTwinLedger
    from ple_harness.validators import validate_artifact_content
except ImportError:
    from mcp_tools.model_tools import ModelClient  # type: ignore[no-redef]
    from protocol import (  # type: ignore[no-redef]
        MCPHttpClient,
        TaskSession,
        resolve_task_path,
        truncate_head_tail,
    )
    from twin_ledger import EngineeringTwinLedger  # type: ignore[no-redef]
    from validators import validate_artifact_content  # type: ignore[no-redef]

logger = logging.getLogger("ple_harness.agent")

SendFn = Callable[[Dict[str, Any]], Awaitable[Any]]
CallToolFn = Callable[[str, Dict[str, Any]], Awaitable[Dict[str, Any]]]

PROTOCOL_TOOLS = frozenset({"exec", "read_file", "write_file", "http"})
HIDDEN_LOCAL_TOOLS = frozenset({"model_query", "file_read", "file_write", "file_list", "file_glob", "command_run", "command_which"})
DOMAIN_STUB_TOOLS = frozenset({
    "shear_wall_calc",
    "footing_settlement_calc",
    "cost_estimate_civil",
    "unit_convert_and_check",
    "robotics_dynamics_check",
})


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


DEFAULT_MAX_ROUNDS = int(os.environ.get("PLE_MAX_ROUNDS", "120"))
DEFAULT_MAX_TOOL_RESULT_CHARS = int(os.environ.get("PLE_MAX_TOOL_RESULT_CHARS", "40000"))
DEFAULT_MAX_CONTEXT_CHARS = int(os.environ.get("PLE_MAX_CONTEXT_CHARS", "320000"))
DEFAULT_MAX_VERIFY_NUDGES = int(os.environ.get("PLE_MAX_VERIFY_NUDGES", "2"))
DEFAULT_ENABLE_DOMAIN_STUBS = _env_flag("PLE_ENABLE_DOMAIN_STUBS", default=True)
DEFAULT_ENABLE_SURVEY = _env_flag("PLE_WORKSPACE_SURVEY", default=False)
DEFAULT_ENABLE_CRITIC = _env_flag("PLE_ENABLE_CRITIC", default=False)

_OPEN_TAG = "<tool_call>"
_CLOSE_TAG = "</tool_call>"


def parse_xml_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Parse `<tool_call>{...}</tool_call>` blocks using a brace-safe JSON decoder."""
    if not text or _OPEN_TAG not in text:
        return []

    decoder = json.JSONDecoder()
    calls: List[Dict[str, Any]] = []
    pos = 0

    while True:
        start = text.find(_OPEN_TAG, pos)
        if start == -1:
            break
        body_start = start + len(_OPEN_TAG)
        end = text.find(_CLOSE_TAG, body_start)
        if end == -1:
            # Handle malformed unclosed tag cleanly by reporting parse error
            raw_snippet = text[body_start : body_start + 120].strip()
            calls.append(
                {
                    "id": uuid.uuid4().hex[:16],
                    "tool": "__parse_error__",
                    "args": {},
                    "parse_error": f"unclosed <tool_call> tag near: {raw_snippet!r}",
                }
            )
            break

        raw_block = text[body_start:end].strip()
        pos = end + len(_CLOSE_TAG)

        # Strip optional markdown code fences inside the tag
        if raw_block.startswith("```"):
            raw_block = re.sub(r"^```(?:json)?\s*", "", raw_block, flags=re.I)
            raw_block = re.sub(r"\s*```$", "", raw_block)

        brace_idx = raw_block.find("{")
        if brace_idx == -1:
            calls.append(
                {
                    "id": uuid.uuid4().hex[:16],
                    "tool": "__parse_error__",
                    "args": {},
                    "parse_error": f"no JSON object found in <tool_call>: {raw_block[:120]!r}",
                }
            )
            continue

        try:
            obj, _ = decoder.raw_decode(raw_block, brace_idx)
        except json.JSONDecodeError as exc:
            calls.append(
                {
                    "id": uuid.uuid4().hex[:16],
                    "tool": "__parse_error__",
                    "args": {},
                    "parse_error": f"invalid JSON in <tool_call>: {exc}",
                }
            )
            continue

        if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str) or not obj["tool"].strip():
            calls.append(
                {
                    "id": uuid.uuid4().hex[:16],
                    "tool": "__parse_error__",
                    "args": {},
                    "parse_error": "tool_call JSON must contain string field 'tool'",
                }
            )
            continue

        args = obj.get("args", {})
        if not isinstance(args, dict):
            calls.append(
                {
                    "id": str(obj.get("id") or uuid.uuid4().hex[:16]),
                    "tool": obj["tool"],
                    "args": {},
                    "parse_error": f"tool_call 'args' must be a JSON object, got {type(args).__name__}",
                }
            )
            continue

        calls.append(
            {
                "id": str(obj.get("id") or uuid.uuid4().hex[:16]),
                "tool": obj["tool"].strip(),
                "args": args,
            }
        )

    return calls


_PENDING_PHRASES = (
    "not yet",
    "haven't finished",
    "have not finished",
    "still need to",
    "next, i will",
    "next i will",
    "now i will",
    "let me ",
    "i'll ",
    "i will now",
    "before finishing",
    "once that is done",
    "once this is done",
    "once done",
    "after that is done",
    "to be verified",
)

_DONE_PHRASES = (
    "task complete",
    "task is complete",
    "task completed",
    "all required artifacts",
    "all deliverables have been",
    "all deliverables are",
    "final summary",
)


_DELIVERABLE_PATH_RE = re.compile(
    r"(?:/workspace/|/app/|/tmp/|(?<![A-Za-z0-9_./-]))([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.(?:pdf|docx|xlsx|zip|json|csv|ifc|ifc4|py|txt|md|urdf|sdf|xml|yaml|yml))\b",
    re.I,
)


def extract_expected_deliverables(instruction: str, workdir: str = "/workspace") -> List[str]:
    """Extract likely deliverable file paths named in the task instruction."""
    seen: List[str] = []
    for m in _DELIVERABLE_PATH_RE.finditer(instruction or ""):
        raw = m.group(0)
        resolved = resolve_task_path(workdir, raw)
        if resolved not in seen:
            seen.append(resolved)
    return seen[:12]


def is_unambiguous_done(text: str) -> bool:
    """Return True only when assistant text clearly declares final task completion."""
    if not text or _OPEN_TAG in text:
        return False
    lowered = text.strip().lower()
    if any(p in lowered for p in _PENDING_PHRASES):
        return False
    return any(p in lowered for p in _DONE_PHRASES)


def compact_messages(
    messages: List[Dict[str, Any]],
    max_chars: int,
    files_read: List[str],
    files_written: List[str],
    min_keep_tail: int = 12,
    ledger: Optional[EngineeringTwinLedger] = None,
) -> List[Dict[str, Any]]:
    """NexusLLM RequestBudget-inspired compaction.

    Keeps an immutable mandatory prefix (`messages[:2]`, preserving Radix/KV
    prefix cache hits) and an intact recent window (`tail`), while compressing
    older buffering turns into the Twin Ledger checkpoint summary.
    """
    total = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages)
    if total <= max_chars or len(messages) <= min_keep_tail + 3:
        return messages

    head = messages[:2]
    cut = max(2, len(messages) - min_keep_tail)

    # Walk backwards until tail starts at a user or assistant message without splitting tool replies
    while cut > 2 and messages[cut].get("role") == "tool":
        cut -= 1

    older = messages[2:cut]
    tail = messages[cut:]

    notes: List[str] = []
    for m in older:
        role = m.get("role", "")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                names = ", ".join(tc.get("function", {}).get("name", "?") for tc in tcs)
                notes.append(f"- assistant called: {names}")
            elif m.get("content"):
                notes.append(f"- assistant: {str(m['content'])[:160].replace(chr(10), ' ')}")
        elif role == "tool":
            snippet = str(m.get("content", ""))[:180].replace("\n", " ")
            notes.append(f"  -> result: {snippet}")
        elif role == "user":
            snippet = str(m.get("content", ""))[:160].replace("\n", " ")
            notes.append(f"- user: {snippet}")

    # Keep ledger bounded
    if len(notes) > 40:
        notes = notes[:10] + [f"... ({len(notes) - 30} earlier steps omitted) ..."] + notes[-20:]

    ledger_block = ledger.render_compact_summary() if ledger is not None else (
        f"Files read so far: {', '.join(files_read[-20:]) or 'none'}\n"
        f"Files written so far: {', '.join(files_written[-20:]) or 'none'}"
    )
    summary_lines = [
        "[CONTEXT COMPACTED — RequestBudget buffering turns summarized; mandatory prefix preserved]",
        ledger_block,
        "Older turns trace:",
        *notes,
    ]
    return head + [{"role": "user", "content": "\n".join(summary_lines)}] + tail


def _build_openai_tool_defs(
    registry: Any,
    has_mcp: bool,
    include_domain_stubs: bool = DEFAULT_ENABLE_DOMAIN_STUBS,
) -> List[Dict[str, Any]]:
    """Build OpenAI Chat Completions `tools` definitions."""
    defs: List[Dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "exec",
                "description": "Run a shell command (bash -c) inside the isolated task container workdir. Returns exit_code, combined output, truncated, timed_out.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to run."},
                        "timeout_sec": {"type": "number", "description": "Optional timeout in seconds (default 120)."},
                    },
                    "required": ["command"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the task container (decoded from base64). Relative paths resolve against workdir.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write a UTF-8 text file to the task container (automatically chunked for large files). Relative paths resolve against workdir.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "append": {"type": "boolean", "default": False},
                    },
                    "required": ["path", "content"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "http",
                "description": "Send an HTTP request from inside the task container (e.g., to local task MCP servers).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "method": {"type": "string", "default": "GET"},
                        "url": {"type": "string"},
                        "headers": {"type": "object"},
                        "body": {"type": "string"},
                        "timeout_sec": {"type": "number", "default": 60},
                    },
                    "required": ["method", "url"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Call when ALL required deliverables are written, read back, and verified. Pass a thorough engineering summary in final_message (read by rubric judges).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "final_message": {"type": "string", "description": "Clear engineering summary of deliverables, governing codes/assumptions, key numerical results, and verification checks."},
                    },
                    "required": ["final_message"],
                },
            },
        },
    ]

    if has_mcp:
        defs.extend(
            [
                {
                    "type": "function",
                    "function": {
                        "name": "mcp_list_tools",
                        "description": "List tools exposed by task-provided local MCP servers (CAD/BIM/docs/spreadsheets/etc.).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "server": {"type": "string", "description": "Optional server name; omit to list all."},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "mcp_call_tool",
                        "description": "Call a tool on a task-provided local MCP server via Streamable-HTTP.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "server": {"type": "string"},
                                "tool": {"type": "string"},
                                "arguments": {"type": "object"},
                            },
                            "required": ["server", "tool"],
                        },
                    },
                },
            ]
        )

    if registry is not None and hasattr(registry, "list_tools"):
        for name, meta in registry.list_tools().items():
            if name in HIDDEN_LOCAL_TOOLS or name in PROTOCOL_TOOLS:
                continue
            if not include_domain_stubs and name in DOMAIN_STUB_TOOLS:
                continue
            schema = (meta or {}).get("inputSchema") or {"type": "object", "properties": {}}
            desc = "Exact scientific/math/unit/ODE/uncertainty tool." if name.startswith("sci_") else f"Helper tool: {name}"
            defs.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": desc,
                        "parameters": schema,
                    },
                }
            )

    return defs


class PLEAgent:
    """Autonomous engineering agent executing one task session."""

    def __init__(
        self,
        tool_registry: Any = None,
        call_tool: Optional[CallToolFn] = None,
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        max_tool_result_chars: int = DEFAULT_MAX_TOOL_RESULT_CHARS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        max_verify_nudges: int = DEFAULT_MAX_VERIFY_NUDGES,
        model_client: Optional[ModelClient] = None,
        enable_verify_gate: bool = True,
        enable_domain_stubs: Optional[bool] = None,
        enable_workspace_survey: Optional[bool] = None,
        enable_critic_pass: Optional[bool] = None,
    ) -> None:
        self.tool_registry = tool_registry
        self._external_call_tool = call_tool
        self.max_rounds = max_rounds
        self.max_tool_result_chars = max_tool_result_chars
        self.max_context_chars = max_context_chars
        self.max_verify_nudges = max_verify_nudges
        self._model_client = model_client
        self.enable_verify_gate = enable_verify_gate
        self.enable_domain_stubs = (
            _env_flag("PLE_ENABLE_DOMAIN_STUBS", default=True)
            if enable_domain_stubs is None
            else enable_domain_stubs
        )
        self.enable_workspace_survey = (
            _env_flag("PLE_WORKSPACE_SURVEY", default=False)
            if enable_workspace_survey is None
            else enable_workspace_survey
        )
        self.enable_critic_pass = (
            _env_flag("PLE_ENABLE_CRITIC", default=False)
            if enable_critic_pass is None
            else enable_critic_pass
        )

    async def run(
        self,
        send: SendFn,
        session: str,
        instruction: str,
        workdir: str,
        limits: Optional[Dict[str, Any]] = None,
        mcp_servers: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Backwards-compatible entry point wrapping a frame-send callable."""
        async def _send_raw(encoded: str) -> None:
            await send(json.loads(encoded))

        task_session = TaskSession(
            send_raw=_send_raw,
            session_id=session,
            instruction=instruction,
            workdir=workdir,
            limits=limits,
            mcp_servers=mcp_servers,
        )
        return await self.run_session(task_session)

    async def _discover_mcp(
        self,
        session: TaskSession,
    ) -> Tuple[Dict[str, MCPHttpClient], str]:
        clients: Dict[str, MCPHttpClient] = {}
        summary_lines: List[str] = []

        for spec in session.mcp_servers:
            if not isinstance(spec, dict):
                continue
            name = str(spec.get("name") or f"mcp_{len(clients) + 1}")
            url = str(spec.get("url") or "").strip()
            if not url:
                continue
            client = MCPHttpClient(session, name=name, url=url)
            clients[name] = client
            res = await client.list_tools()
            if res.get("ok"):
                tools = res.get("tools") or []
                tool_names = [str(t.get("name")) for t in tools if isinstance(t, dict) and t.get("name")]
                summary_lines.append(
                    f"- {name} ({url}): {len(tool_names)} tools [{', '.join(tool_names[:30])}]"
                )
                await session.send_log(f"MCP server {name} discovered {len(tool_names)} tools")
            else:
                summary_lines.append(f"- {name} ({url}): discovery failed ({res.get('error')})")
                await session.send_log(f"MCP server {name} discovery warning: {res.get('error')}")

        return clients, "\n".join(summary_lines)

    async def _query_model(
        self,
        model_client: ModelClient,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        # Prefer external dispatcher only when explicitly injected without a ModelClient
        if self._external_call_tool is not None and self._model_client is None:
            res = await self._external_call_tool(
                "model_query",
                {"messages": messages, "tools": tools, "temperature": 0.2},
            )
            return res
        return await model_client.chat(
            messages=messages,
            tools=tools if tools else None,
            temperature=0.2,
        )

    async def _execute_tool(
        self,
        session: TaskSession,
        mcp_clients: Dict[str, MCPHttpClient],
        tool_name: str,
        args: Dict[str, Any],
        files_read: List[str],
        files_written: Dict[str, Optional[str]],
        ledger: Optional[EngineeringTwinLedger] = None,
        round_idx: int = 0,
        specs_cache: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if tool_name == "exec":
            res = await session.exec(
                command=str(args.get("command", "")),
                timeout_sec=args.get("timeout_sec"),
            )
            if ledger is not None:
                ledger.record_checkpoint(round_idx, "exec", f"exit={res.get('exit_code')} cmd={str(args.get('command', ''))[:80]}")
            return res

        if tool_name == "read_file":
            path = str(args.get("path", ""))
            res = await session.read_file(path)
            if res.get("ok"):
                resolved = res.get("path", path)
                if resolved not in files_read:
                    files_read.append(resolved)
                if specs_cache is not None and resolved.lower().endswith(".json") and "spec" in resolved.lower():
                    try:
                        parsed_spec = json.loads(str(res.get("content") or ""))
                        if isinstance(parsed_spec, dict):
                            specs_cache.update(parsed_spec)
                    except json.JSONDecodeError:
                        pass
                if ledger is not None:
                    ledger.record_read(resolved, content=res.get("content"), size=res.get("size"))
                    ledger.record_checkpoint(round_idx, "read_file", f"read {resolved} ({res.get('size')} B)")
            return res

        if tool_name == "write_file":
            path = str(args.get("path", ""))
            content = args.get("content", "")
            append = bool(args.get("append", False))
            res = await session.write_file(path, content, append=append)
            if res.get("ok"):
                resolved = res.get("path", resolve_task_path(session.workdir, path))
                tracked_content: Optional[str] = None
                if append:
                    prev = files_written.get(resolved)
                    if isinstance(prev, str) and isinstance(content, str):
                        tracked_content = prev + content
                elif isinstance(content, str) and len(content) <= 500_000:
                    tracked_content = content
                files_written[resolved] = tracked_content
                if ledger is not None:
                    ledger.record_write(resolved, tracked_content, int(res.get("size") or 0))
                    ledger.record_checkpoint(round_idx, "write_file", f"wrote {resolved} ({res.get('size')} B)")
            return res

        if tool_name == "http":
            return await session.http(
                method=str(args.get("method", "GET")),
                url=str(args.get("url", "")),
                headers=args.get("headers"),
                body=args.get("body"),
                body_b64=args.get("body_b64"),
                timeout_sec=float(args.get("timeout_sec", 60.0)),
            )

        if tool_name == "mcp_list_tools":
            target = args.get("server")
            if target:
                client = mcp_clients.get(str(target))
                if client is None:
                    return {"ok": False, "error": f"unknown MCP server: {target}"}
                return await client.list_tools()
            out: Dict[str, Any] = {}
            for sname, client in mcp_clients.items():
                out[sname] = await client.list_tools()
            return {"ok": True, "servers": out}

        if tool_name == "mcp_call_tool":
            sname = str(args.get("server", ""))
            tname = str(args.get("tool", ""))
            targs = args.get("arguments") or {}
            client = mcp_clients.get(sname)
            if client is None:
                return {"ok": False, "error": f"unknown MCP server: {sname}"}
            return await client.call_tool(tname, targs if isinstance(targs, dict) else {})

        if self.tool_registry is not None and self.tool_registry.has(tool_name):
            return await self.tool_registry.call(tool_name, args)

        return {"ok": False, "error": f"unknown tool: {tool_name}"}

    def _run_artifact_verification(
        self,
        files_written: Dict[str, Optional[str]],
        ledger: Optional[EngineeringTwinLedger] = None,
        specs: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Validate written text/IFC/JSON/CSV/URDF/Python deliverables (including specs cross-check)."""
        failures: List[Dict[str, Any]] = []
        for path, content in files_written.items():
            if not isinstance(content, str):
                continue
            res = validate_artifact_content(path, content, specs=specs or None)
            if res is None:
                if ledger is not None:
                    ledger.record_verification(path, "PASS")
                continue
            status = str(res.get("status", "PASS"))
            if ledger is not None:
                ledger.record_verification(path, status, res.get("errors"))
            if status == "FAIL":
                failures.append(res)
        return failures

    def _compose_final_message(
        self,
        raw_message: str,
        files_written: Dict[str, Optional[str]],
        rounds: int,
        reason: str,
    ) -> str:
        parts: List[str] = []
        cleaned = (raw_message or "").strip()
        if cleaned:
            parts.append(cleaned)
        else:
            parts.append(f"Task stopped ({reason}) after {rounds} rounds.")
        if files_written:
            artifact_list = "\n".join(f"- {p}" for p in files_written.keys())
            if not any(p in cleaned for p in files_written.keys()):
                parts.append(f"\nFiles written during session:\n{artifact_list}")
        return "\n\n".join(parts)

    async def _run_workspace_survey(self, session: TaskSession) -> str:
        """Run one compact exec survey to map files and installed engineering packages."""
        cmd = (
            "ls -la && echo '---FILES---' && find . -maxdepth 3 -not -path '*/.*' -printf '%p (%s B)\\n' 2>/dev/null | head -n 60 "
            "&& echo '---LIBS---' && python3 -c \""
            "import importlib.util as u; "
            "libs=['numpy','scipy','sympy','pandas','pypdf','pdfplumber','openpyxl','ifcopenshell','ezdxf','matplotlib']; "
            "print(','.join(x for x in libs if u.find_spec(x)) or 'stdlib-only')\" 2>/dev/null || true"
        )
        res = await session.exec(cmd, timeout_sec=20.0)
        if not res.get("ok"):
            return ""
        out = str(res.get("output") or "").strip()
        if not out:
            return ""
        await session.send_log(f"Workspace survey captured ({len(out)} chars)")
        return truncate_head_tail(out, 4000, label="workspace_survey")

    async def _run_critic_pass(
        self,
        model_client: ModelClient,
        session: TaskSession,
        instruction: str,
        files_written: Dict[str, Optional[str]],
        ledger: EngineeringTwinLedger,
    ) -> Optional[List[str]]:
        """Fresh-context independent critic auditing deliverables against the verbatim prompt."""
        if not files_written:
            return None
        previews: List[str] = []
        total_chars = 0
        for path, content in files_written.items():
            if not isinstance(content, str):
                previews.append(f"### {path} (binary/large, not inlined)")
                continue
            chunk = truncate_head_tail(content, 6000, label=path)
            if total_chars + len(chunk) > 24000:
                previews.append(f"### {path} (omitted from critic preview: budget reached)")
                continue
            previews.append(f"### {path}\n```\n{chunk}\n```")
            total_chars += len(chunk)

        critic_messages = [
            {
                "role": "system",
                "content": (
                    "You are an independent strict engineering reviewer auditing deliverables "
                    "against a task specification. Respond ONLY with JSON: "
                    '{"verdict": "PASS" | "REVISE", "issues": ["specific actionable defect"]}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"TASK INSTRUCTION:\n{instruction}\n\n"
                    f"DELIVERABLE LEDGER:\n{ledger.render_compact_summary()}\n\n"
                    "WRITTEN ARTIFACTS:\n" + "\n\n".join(previews) + "\n\n"
                    "Check ALL 5 strict criteria: "
                    "(1) Aspect ratio / notation conventions (ACI 318-19 defines shear wall aspect ratio as h_w/l_w, NOT l_w/h_w or L/H); "
                    "(2) Formula correctness & governing-code clause citations (e.g., Vu = C * W must include thickness & unit weight if self-weight); "
                    "(3) Structural completeness (given parameters, formula, substitution, result, PASS/FAIL vs constraint, zero placeholders); "
                    "(4) Strict SI unit consistency (m, kN, MPa) with no missing unit labels or mixed imperial units; "
                    "(5) Exact self-consistency against input spec files (e.g., specs.json)."
                ),
            },
        ]
        try:
            res = await model_client.chat(messages=critic_messages, temperature=0.0, max_tokens=1024)
            if not isinstance(res, dict) or not res.get("ok"):
                return None
            usage = res.get("usage") or {}
            await session.send_usage(
                model=str(res.get("model") or os.environ.get("MODEL_NAME", "unknown")),
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
                cache_read_tokens=int(usage.get("cache_read_tokens") or 0),
            )
            txt = str(res.get("completion") or "").strip()
            s_idx = txt.find("{")
            e_idx = txt.rfind("}")
            if s_idx == -1 or e_idx <= s_idx:
                return None
            parsed = json.loads(txt[s_idx : e_idx + 1])
            if str(parsed.get("verdict", "")).upper() == "REVISE":
                issues = [str(i) for i in (parsed.get("issues") or []) if str(i).strip()]
                if issues:
                    await session.send_log(f"Fresh-context critic flagged {len(issues)} issue(s)")
                    return issues[:8]
            return None
        except Exception as exc:  # noqa: BLE001
            logger.debug("Critic pass skipped due to error: %s", exc)
            return None

    async def _run_deliverable_gate(
        self,
        session: TaskSession,
        expected_paths: List[str],
        files_written: Dict[str, Optional[str]],
    ) -> List[str]:
        """Verify existence, non-empty, and format validity of expected & written deliverables."""
        targets: List[str] = []
        for p in list(expected_paths) + list(files_written.keys()):
            if p not in targets:
                targets.append(p)
        if not targets:
            return []

        py_check = (
            "import json, os, py_compile, sys, zipfile\n"
            "issues = []\n"
            "for p in json.loads(sys.argv[1]):\n"
            "    if not os.path.isfile(p):\n"
            "        issues.append(f'MISSING: {p}')\n"
            "        continue\n"
            "    sz = os.path.getsize(p)\n"
            "    if sz == 0:\n"
            "        issues.append(f'EMPTY: {p}')\n"
            "        continue\n"
            "    ext = os.path.splitext(p)[1].lower()\n"
            "    try:\n"
            "        if ext in ('.zip', '.docx', '.xlsx'):\n"
            "            with zipfile.ZipFile(p, 'r') as zf:\n"
            "                bad = zf.testzip()\n"
            "                if bad: issues.append(f'CORRUPT_ZIP({bad}): {p}')\n"
            "        elif ext == '.json':\n"
            "            with open(p, 'r', encoding='utf-8') as f: json.load(f)\n"
            "        elif ext == '.py':\n"
            "            py_compile.compile(p, doraise=True)\n"
            "        elif ext in ('.ifc', '.ifc4'):\n"
            "            head = open(p, 'r', encoding='utf-8', errors='replace').read(4096).upper()\n"
            "            if 'ISO-10303-21' not in head or 'IFC4' not in head:\n"
            "                issues.append(f'INVALID_IFC4_HEADER: {p}')\n"
            "        elif ext == '.pdf':\n"
            "            data = open(p, 'rb').read()\n"
            "            if not data.startswith(b'%PDF-') or b'%%EOF' not in data[-1024:]:\n"
            "                issues.append(f'INVALID_PDF: {p}')\n"
            "    except Exception as exc:\n"
            "        issues.append(f'FORMAT_ERROR({type(exc).__name__}: {exc}): {p}')\n"
            "print(json.dumps(issues))\n"
        )
        cmd = f"python3 -c {shlex.quote(py_check)} {shlex.quote(json.dumps(targets))}"
        res = await session.exec(cmd, timeout_sec=30.0)
        if not res.get("ok"):
            return []
        raw_out = str(res.get("output") or "").strip()
        try:
            parsed = json.loads(raw_out.splitlines()[-1]) if raw_out else []
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except Exception:  # noqa: BLE001
            return []

    async def _write_checkpoint_file(
        self,
        session: TaskSession,
        expected_paths: List[str],
        ledger: EngineeringTwinLedger,
        gate_issues: List[str],
    ) -> None:
        """Write /tmp/ple_checkpoint.md inside the task container."""
        lines = [
            f"# PLE Checkpoint — {session.session_id}",
            f"- Workdir: `{session.workdir}`",
            f"- Expected deliverables: {', '.join(expected_paths) or 'none detected'}",
            f"- Gate status: {'PASS' if not gate_issues else 'REPAIR_NEEDED'}",
        ]
        if gate_issues:
            lines.append("- Gate issues:")
            lines.extend(f"  - {iss}" for iss in gate_issues)
        lines.append("\n## Twin Ledger\n```text\n" + ledger.render_compact_summary() + "\n```")
        await session.write_file("/tmp/ple_checkpoint.md", "\n".join(lines) + "\n")

    async def run_session(self, session: TaskSession) -> str:
        """Execute a complete PLE task over a validated TaskSession."""
        start = time.monotonic()
        # Reserve 2700s (45 min) on 6h runs (or 15% on shorter test limits) for deliverable gate + repair
        reserve_sec = 2700.0 if session.agent_timeout_sec >= 10800.0 else min(120.0, max(15.0, session.agent_timeout_sec * 0.15))
        deadline = start + max(30.0, session.agent_timeout_sec - reserve_sec)

        await session.send_log(f"Starting session {session.session_id} (workdir={session.workdir}, max_rounds={self.max_rounds})")

        owns_client = self._model_client is None
        model_client = self._model_client or ModelClient()

        mcp_clients: Dict[str, MCPHttpClient] = {}
        mcp_summary = ""
        if session.mcp_servers:
            mcp_clients, mcp_summary = await self._discover_mcp(session)

        survey_block = ""
        if self.enable_workspace_survey:
            survey_text = await self._run_workspace_survey(session)
            if survey_text:
                survey_block = f"\n\nINITIAL WORKSPACE SURVEY:\n{survey_text}"

        system_prompt = self._build_system_prompt(session.workdir, mcp_summary, session.limits)
        tool_defs = _build_openai_tool_defs(
            self.tool_registry,
            has_mcp=bool(mcp_clients),
            include_domain_stubs=self.enable_domain_stubs,
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"TASK INSTRUCTION:\n{session.instruction}\n\n"
                    f"WORK DIRECTORY: {session.workdir}{survey_block}\n\n"
                    "Start by reading relevant input files/specs before calculating. "
                    "Compute and verify all engineering values rigorously. "
                    "When every required deliverable is written and verified, call `finish` with a thorough engineering summary."
                ),
            },
        ]

        files_read: List[str] = []
        files_written: Dict[str, Optional[str]] = {}
        specs_cache: Dict[str, Any] = {}
        expected_deliverables = extract_expected_deliverables(session.instruction, session.workdir)
        ledger = EngineeringTwinLedger(session.session_id, session.workdir)
        verify_nudges = 0
        gate_nudges = 0
        critic_done = False
        no_tool_nudges = 0
        wrapup_sent = False
        round_idx = 0
        final_message = ""
        finish_reason = "max_rounds_reached"

        try:
            while round_idx < self.max_rounds and not session.is_closed:
                round_idx += 1
                now = time.monotonic()

                if now >= deadline and not wrapup_sent:
                    wrapup_sent = True
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "TIME BUDGET ALERT: Approaching task timeout. Immediately ensure all deliverable files "
                                "are saved cleanly, perform one quick check if needed, and call `finish` with your summary."
                            ),
                        }
                    )
                    await session.send_log("Time budget alert injected; requesting wrap-up")

                if now >= start + session.agent_timeout_sec:
                    finish_reason = "timeout"
                    break

                messages = compact_messages(
                    messages,
                    max_chars=self.max_context_chars,
                    files_read=files_read,
                    files_written=list(files_written.keys()),
                    ledger=ledger,
                )

                logger.info("Session %s round %d/%d", session.session_id, round_idx, self.max_rounds)
                completion = await self._query_model(model_client, messages, tool_defs)

                if not isinstance(completion, dict) or completion.get("ok") is False:
                    err = completion.get("error", "model query failed") if isinstance(completion, dict) else "invalid model response"
                    logger.error("Model query failed: %s", err)
                    await session.send_log(f"Model error on round {round_idx}: {err}")
                    if files_written:
                        finish_reason = f"model_error: {err}"
                        break
                    await session.send_error(f"Model query failed: {err}")
                    return f"error: {err}"

                usage = completion.get("usage") or {}
                if isinstance(usage, dict):
                    await session.send_usage(
                        model=str(completion.get("model") or os.environ.get("MODEL_NAME", "unknown")),
                        input_tokens=int(usage.get("input_tokens") or 0),
                        output_tokens=int(usage.get("output_tokens") or 0),
                        cache_read_tokens=int(usage.get("cache_read_tokens") or 0),
                    )

                assistant_text = str(completion.get("completion") or "")
                native_calls = completion.get("tool_calls") or []
                xml_calls = [] if native_calls else parse_xml_tool_calls(assistant_text)
                used_native = bool(native_calls)
                calls = native_calls if used_native else xml_calls

                if not calls:
                    messages.append({"role": "assistant", "content": assistant_text})
                    if is_unambiguous_done(assistant_text) or no_tool_nudges >= 2:
                        if self.enable_verify_gate and verify_nudges < self.max_verify_nudges:
                            failures = self._run_artifact_verification(files_written, ledger=ledger, specs=specs_cache)
                            if failures:
                                verify_nudges += 1
                                report = json.dumps(failures, indent=2)[:6000]
                                await session.send_log(
                                    f"Pre-done verification caught {len(failures)} failing artifact(s); nudging correction ({verify_nudges}/{self.max_verify_nudges})"
                                )
                                messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "AUTOMATIC VERIFICATION FOUND ISSUES IN WRITTEN ARTIFACTS:\n"
                                            f"{report}\n\n"
                                            "Fix every issue above, rewrite the updated file(s) with write_file, "
                                            "verify them, and then call `finish`."
                                        ),
                                    }
                                )
                                continue
                        final_message = self._compose_final_message(assistant_text, files_written, round_idx, "completed")
                        finish_reason = "completed"
                        break

                    no_tool_nudges += 1
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "No tool call was executed. Continue solving with tool calls, or if all deliverables "
                                "are written and verified, call `finish` with your engineering summary."
                            ),
                        }
                    )
                    continue

                no_tool_nudges = 0
                if used_native:
                    assistant_msg: Dict[str, Any] = {
                        "role": "assistant",
                        "content": assistant_text or None,
                        "tool_calls": [
                            {
                                "id": c.get("id") or uuid.uuid4().hex[:16],
                                "type": "function",
                                "function": {
                                    "name": c.get("tool", ""),
                                    "arguments": c.get("raw_arguments")
                                    if isinstance(c.get("raw_arguments"), str)
                                    else json.dumps(c.get("args", {})),
                                },
                            }
                            for c in calls
                        ],
                    }
                    messages.append(assistant_msg)
                else:
                    messages.append({"role": "assistant", "content": assistant_text})

                finish_requested: Optional[str] = None
                xml_results: List[Dict[str, Any]] = []

                # Partition non-finish calls (run in parallel, bounded by TaskSession's semaphore <= 8)
                # from finish calls (evaluated strictly after writes in this turn complete).
                work_calls = [c for c in calls if str(c.get("tool") or "") != "finish"]
                finish_calls = [c for c in calls if str(c.get("tool") or "") == "finish"]

                async def _dispatch_one(call: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
                    if call.get("parse_error"):
                        return call, {"ok": False, "error": call["parse_error"]}
                    res = await self._execute_tool(
                        session=session,
                        mcp_clients=mcp_clients,
                        tool_name=str(call.get("tool") or ""),
                        args=call.get("args") or {},
                        files_read=files_read,
                        files_written=files_written,
                        ledger=ledger,
                        round_idx=round_idx,
                        specs_cache=specs_cache,
                    )
                    return call, res

                work_outcomes: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                if len(work_calls) > 1:
                    work_outcomes = list(await asyncio.gather(*(_dispatch_one(c) for c in work_calls)))
                elif len(work_calls) == 1:
                    work_outcomes = [await _dispatch_one(work_calls[0])]

                finish_outcomes: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                for call in finish_calls:
                    targs = call.get("args") or {}
                    finish_requested = str(targs.get("final_message") or assistant_text or "Task completed.")
                    if self.enable_verify_gate and verify_nudges < self.max_verify_nudges:
                        failures = self._run_artifact_verification(files_written, ledger=ledger, specs=specs_cache)
                        if failures:
                            finish_requested = None
                            verify_nudges += 1
                            finish_outcomes.append((call, {
                                "ok": False,
                                "verification_failed": True,
                                "issues": failures,
                                "instruction": "Fix all issues above, rewrite the artifact(s), and call finish again.",
                            }))
                            await session.send_log(
                                f"finish blocked by verification ({len(failures)} issue(s), nudge {verify_nudges}/{self.max_verify_nudges})"
                            )
                            continue
                    if self.enable_verify_gate and gate_nudges < 2 and finish_requested is not None:
                        gate_issues = await self._run_deliverable_gate(session, expected_deliverables, files_written)
                        await self._write_checkpoint_file(session, expected_deliverables, ledger, gate_issues)
                        if gate_issues:
                            gate_nudges += 1
                            finish_requested = None
                            finish_outcomes.append((call, {
                                "ok": False,
                                "deliverable_gate_failed": True,
                                "issues": gate_issues,
                                "instruction": "Repair the missing/empty/corrupt deliverables above and call finish again.",
                            }))
                            await session.send_log(f"Deliverable gate flagged {len(gate_issues)} issue(s) (round {gate_nudges}/2)")
                            continue
                    if self.enable_critic_pass and not critic_done and finish_requested is not None:
                        critic_done = True
                        critic_issues = await self._run_critic_pass(
                            model_client=model_client,
                            session=session,
                            instruction=session.instruction,
                            files_written=files_written,
                            ledger=ledger,
                        )
                        if critic_issues:
                            finish_requested = None
                            finish_outcomes.append((call, {
                                "ok": False,
                                "critic_revision_required": True,
                                "issues": critic_issues,
                                "instruction": "Address every issue flagged by the independent reviewer, update the deliverables, and call finish again.",
                            }))
                            continue
                    finish_outcomes.append((call, {"ok": True, "status": "finishing"}))

                for call, result in work_outcomes + finish_outcomes:
                    cid = str(call.get("id") or uuid.uuid4().hex[:16])
                    tname = str(call.get("tool") or "")
                    raw_serialized = json.dumps(result, ensure_ascii=False, indent=2)
                    was_truncated = len(raw_serialized) > self.max_tool_result_chars
                    serialized = truncate_head_tail(raw_serialized, self.max_tool_result_chars, label=f"{tname} result")

                    if used_native:
                        messages.append({"role": "tool", "tool_call_id": cid, "content": serialized})
                    else:
                        xml_results.append({"id": cid, "tool": tname, "result": serialized if was_truncated else result})

                if not used_native:
                    results_block = truncate_head_tail(
                        json.dumps(xml_results, ensure_ascii=False, indent=2),
                        self.max_tool_result_chars,
                        label="tool_results",
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"TOOL RESULTS:\n{results_block}\n\n"
                                "Review the results. Issue the next tool calls to inspect, compute, fix issues, "
                                "or write missing artifacts. When all deliverables are verified, call `finish` or state 'Task complete.'"
                            ),
                        }
                    )

                await session.send_log(f"Round {round_idx} complete ({len(calls)} tool call(s))")

                if finish_requested is not None:
                    final_message = self._compose_final_message(
                        finish_requested, files_written, round_idx, "completed"
                    )
                    finish_reason = "completed"
                    break

            if not final_message:
                final_message = self._compose_final_message(
                    f"Session ended ({finish_reason}) after {round_idx} rounds ({time.monotonic() - start:.1f}s).",
                    files_written,
                    round_idx,
                    finish_reason,
                )

            await session.send_done(final_message)
            return final_message
        finally:
            if owns_client:
                await model_client.aclose()

    def _build_system_prompt(
        self,
        workdir: str,
        mcp_summary: str,
        limits: Dict[str, Any],
    ) -> str:
        exec_t = limits.get("exec_timeout_sec", 120)
        agent_t = limits.get("agent_timeout_sec", 21600)

        mcp_section = (
            f"\nLOCAL TASK MCP SERVERS (discovered automatically; use mcp_list_tools / mcp_call_tool):\n{mcp_summary}\n"
            if mcp_summary
            else ""
        )

        local_tools = []
        if self.tool_registry is not None and hasattr(self.tool_registry, "list_tools"):
            local_tools = [
                n for n in self.tool_registry.list_tools()
                if n not in HIDDEN_LOCAL_TOOLS
                and n not in PROTOCOL_TOOLS
                and (self.enable_domain_stubs or n not in DOMAIN_STUB_TOOLS)
            ]
        local_list = ", ".join(local_tools) if local_tools else "none"

        return f"""You are an autonomous principal engineer competing in Physical-Engineering's Last Exam (PLE).

You solve complex, long-horizon real-world tasks across Civil, Structural, Electrical, and Mechanical engineering.
Task workdir (Linux container): {workdir}
Limits: agent_timeout_sec={agent_t}, default exec_timeout_sec={exec_t}.

DISCIPLINE & WORKFLOW:
1. INSPECT FIRST: List `{workdir}` and read all input specs, drawings, schedules, PDFs, spreadsheets, CAD/IFC files, and instructions before computing anything.
2. PLAN EXPLICITLY: Identify every required deliverable path, format, unit system, governing code/standard, safety constraint, and economic/optimization objective.
3. COMPUTE RIGOROUSLY (LOW TOKEN OVERHEAD): For math expressions, derivatives/integrals/roots, linear systems (Ax=b), ODEs, compound unit conversions/dimensional checks, CODATA constants, and uncertainty propagation, call the in-process `sci_*` tools directly in 1 step instead of writing boilerplate Python scripts via `exec`. Use `exec` (Python/NumPy/SciPy/ifcopenshell/pypdf/openpyxl) for file parsing, heavy CAD/FEA, or multi-step simulations. NEVER estimate numbers mentally or hard-code outputs.
4. SAFETY GATES BEFORE OPTIMIZATION: Satisfy all hard code compliance, statutory limits, load factors, clearances, and conservation laws first; then optimize cost/efficiency if applicable.
5. VERIFY DELIVERABLES: Read back or run checks on every output file you create (schema validity, dangling references, unit consistency, cross-totals, completeness, formatting).
6. FINISH CLEANLY: Call `finish` with a concise, factual engineering summary covering deliverable paths, key computed values, governing codes/assumptions, and verification performed.

AVAILABLE PROTOCOL TOOLS:
- exec: run bash commands in `{workdir}`
- read_file: read files from `{workdir}` (relative paths resolved against `{workdir}`)
- write_file: write UTF-8 files to `{workdir}` (supports `append: true`; large files auto-chunked)
- http: HTTP requests inside the task container (local MCP servers only; no external internet)
- finish: submit final_message and end the task
{mcp_section}
LOCAL ENGINEERING HELPER TOOLS (preliminary checks — verify against task-specific codes via Python when needed):
- {local_list}

If native function calling is unavailable, invoke tools with:
<tool_call>{{"tool": "tool_name", "args": {{...}}}}</tool_call>
"""


class AgentOrchestra:
    """Verifier-enabled wrapper around PLEAgent."""

    def __init__(self, agent: PLEAgent) -> None:
        self.agent = agent

    async def verify_and_correct(
        self,
        send: SendFn,
        session: str,
        instruction: str,
        workdir: str,
        rubric_criteria: Optional[List[str]] = None,
    ) -> str:
        augmented = instruction
        if rubric_criteria:
            checklist = "\n".join(f"- {c}" for c in rubric_criteria)
            augmented = f"{instruction}\n\nSELF-VERIFICATION CHECKLIST:\n{checklist}"
        prev = self.agent.enable_verify_gate
        self.agent.enable_verify_gate = True
        try:
            return await self.agent.run(send, session, augmented, workdir)
        finally:
            self.agent.enable_verify_gate = prev
