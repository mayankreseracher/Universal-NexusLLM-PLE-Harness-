"""Dual-API foundation model client for the PLE agent harness.

Supports both:
  1. Native Anthropic Messages API (`ANTHROPIC_BASE_URL` + `ANTHROPIC_API_KEY`)
     with `cache_control: {"type": "ephemeral"}` prompt caching on system prompt
     and tool schemas, plus optional thinking/effort configuration and automatic
     HTTP 400 compatibility fallback.
  2. OpenAI-Compatible Chat Completions (`MODEL_BASE_URL` / `OPENAI_BASE_URL` /
     `MODEL_ENDPOINT`) — works with Vertex/LiteLLM proxies, Ollama, vLLM,
     SGLang, llama.cpp, or custom fine-tuned models.

Also features exponential backoff retries with jitter on HTTP 429/5xx,
transient network recovery, and normalized token-usage reporting (including
cache read tokens) for official PLE `usage` frames.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
from typing import Any, Dict, List, Optional, Tuple

import httpx

try:
    from ple_harness.mcp_tools import MCPToolRegistry
except ImportError:
    from mcp_tools import MCPToolRegistry  # type: ignore[no-redef]

logger = logging.getLogger("ple_harness.model")

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_TOKENS = int(os.environ.get("PLE_MAX_TOKENS", "16384"))
DEFAULT_TIMEOUT_SEC = float(os.environ.get("PLE_MODEL_TIMEOUT_SEC", "300.0"))
DEFAULT_MAX_RETRIES = int(os.environ.get("PLE_MODEL_MAX_RETRIES", "5"))


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def resolve_backend() -> Tuple[str, Optional[str], str]:
    """Return (backend_kind, endpoint_url, api_key).

    backend_kind is one of: 'anthropic', 'openai', 'stub'.
    """
    prefer_anthropic = _env_flag("PLE_PREFER_ANTHROPIC", default=True)
    anth_base = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip().rstrip("/")
    anth_key = (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("MODEL_API_KEY") or "").strip()
    if prefer_anthropic and anth_base and anth_key:
        if anth_base.endswith("/v1/messages"):
            return "anthropic", anth_base, anth_key
        if anth_base.endswith("/v1"):
            return "anthropic", f"{anth_base}/messages", anth_key
        return "anthropic", f"{anth_base}/v1/messages", anth_key

    openai_url, configured = resolve_chat_endpoint()
    if configured and openai_url:
        api_key = (
            os.environ.get("MODEL_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        return "openai", openai_url, api_key

    return "stub", None, ""


def resolve_chat_endpoint() -> Tuple[Optional[str], bool]:
    """Return (chat_completions_url, is_configured) from environment variables."""
    explicit = (os.environ.get("MODEL_ENDPOINT") or "").strip()
    if explicit:
        stripped = explicit.rstrip("/")
        if stripped.endswith("/chat/completions"):
            return stripped, True
        if stripped.endswith("/v1"):
            return f"{stripped}/chat/completions", True
        return explicit, True

    base = (
        os.environ.get("MODEL_BASE_URL")
        or os.environ.get("OPENAI_BASE_URL")
        or ""
    ).strip().rstrip("/")
    if not base:
        return None, False

    if base.endswith("/chat/completions"):
        return base, True
    if base.endswith("/v1") or base.endswith("/openai") or base.endswith("/v1beta"):
        return f"{base}/chat/completions", True
    return f"{base}/v1/chat/completions", True


def _extract_text_content(content: Any) -> str:
    """Normalize string or block-list assistant content into plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _extract_usage(data: Dict[str, Any]) -> Dict[str, int]:
    """Normalize OpenAI / Anthropic usage fields."""
    usage = data.get("usage")
    if not isinstance(usage, dict):
        return {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0}

    input_tokens = int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0)
    output_tokens = int(usage.get("completion_tokens") or usage.get("output_tokens") or 0)
    cache_read = int(usage.get("cache_read_input_tokens") or usage.get("cache_read_tokens") or 0)

    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict) and cache_read == 0:
        cache_read = int(prompt_details.get("cached_tokens") or 0)

    return {
        "input_tokens": max(0, input_tokens),
        "output_tokens": max(0, output_tokens),
        "cache_read_tokens": max(0, cache_read),
    }


def _extract_openai_tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract normalized tool calls from an OpenAI-style assistant message."""
    raw_calls = message.get("tool_calls")
    if not isinstance(raw_calls, list):
        return []
    parsed: List[Dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = fn.get("name") or item.get("name") or ""
        raw_args = fn.get("arguments", "{}")
        args: Dict[str, Any] = {}
        parse_error: Optional[str] = None
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            stripped = raw_args.strip()
            if stripped:
                try:
                    loaded = json.loads(stripped)
                    if isinstance(loaded, dict):
                        args = loaded
                    else:
                        parse_error = f"expected JSON object for arguments, got {type(loaded).__name__}"
                except json.JSONDecodeError as exc:
                    parse_error = f"invalid JSON tool arguments: {exc}"
        entry: Dict[str, Any] = {
            "id": str(item.get("id") or ""),
            "tool": str(name),
            "args": args,
            "raw_arguments": raw_args if isinstance(raw_args, str) else json.dumps(args),
        }
        if parse_error:
            entry["parse_error"] = parse_error
        parsed.append(entry)
    return parsed


def _convert_to_anthropic_payload(
    model_name: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    token_limit: int,
    temperature: Optional[float],
    enable_cache: bool,
    thinking_budget: int,
) -> Dict[str, Any]:
    """Convert OpenAI-style messages/tools to native Anthropic Messages format."""
    system_parts: List[str] = []
    anth_msgs: List[Dict[str, Any]] = []

    def _push_msg(role: str, blocks: List[Dict[str, Any]]) -> None:
        if not blocks:
            return
        if anth_msgs and anth_msgs[-1]["role"] == role:
            anth_msgs[-1]["content"].extend(blocks)
        else:
            anth_msgs.append({"role": role, "content": list(blocks)})

    for m in messages:
        role = m.get("role", "user")
        content = m.get("content")
        if role == "system":
            txt = _extract_text_content(content)
            if txt:
                system_parts.append(txt)
            continue

        if role == "assistant":
            blocks: List[Dict[str, Any]] = []
            txt = _extract_text_content(content)
            if txt:
                blocks.append({"type": "text", "text": txt})
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_a = fn.get("arguments", "{}")
                try:
                    parsed_a = raw_a if isinstance(raw_a, dict) else json.loads(raw_a or "{}")
                except json.JSONDecodeError:
                    parsed_a = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id") or "call_0"),
                        "name": str(fn.get("name") or ""),
                        "input": parsed_a if isinstance(parsed_a, dict) else {},
                    }
                )
            _push_msg("assistant", blocks)
            continue

        if role == "tool":
            _push_msg(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(m.get("tool_call_id") or "call_0"),
                        "content": str(content or ""),
                    }
                ],
            )
            continue

        txt = _extract_text_content(content)
        if txt:
            _push_msg("user", [{"type": "text", "text": txt}])

    # Mark last user message block with cache_control when prompt caching enabled
    if enable_cache and len(anth_msgs) >= 2:
        for prev in reversed(anth_msgs[:-1]):
            if prev["role"] == "user" and prev["content"]:
                last_blk = prev["content"][-1]
                if isinstance(last_blk, dict) and last_blk.get("type") in ("text", "tool_result"):
                    last_blk["cache_control"] = {"type": "ephemeral"}
                break

    payload: Dict[str, Any] = {
        "model": model_name,
        "max_tokens": token_limit,
        "messages": anth_msgs or [{"role": "user", "content": [{"type": "text", "text": "Begin."}]}],
    }

    if system_parts:
        sys_text = "\n\n".join(system_parts)
        if enable_cache:
            payload["system"] = [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]
        else:
            payload["system"] = sys_text

    if tools:
        anth_tools: List[Dict[str, Any]] = []
        for t in tools:
            fn = t.get("function") or {}
            anth_tools.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
                }
            )
        if enable_cache and anth_tools:
            anth_tools[-1]["cache_control"] = {"type": "ephemeral"}
        payload["tools"] = anth_tools

    if thinking_budget > 0 and token_limit > thinking_budget + 1024:
        payload["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
    elif temperature is not None:
        payload["temperature"] = temperature

    return payload


def _parse_anthropic_response(data: Dict[str, Any], default_model: str) -> Dict[str, Any]:
    blocks = data.get("content") or []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "text" and isinstance(blk.get("text"), str):
            text_parts.append(blk["text"])
        elif btype == "tool_use":
            inp = blk.get("input")
            args = inp if isinstance(inp, dict) else {}
            tool_calls.append(
                {
                    "id": str(blk.get("id") or ""),
                    "tool": str(blk.get("name") or ""),
                    "args": args,
                    "raw_arguments": json.dumps(args),
                }
            )
    return {
        "ok": True,
        "model": data.get("model") or default_model,
        "stub": False,
        "backend": "anthropic",
        "completion": "\n".join(text_parts),
        "tool_calls": tool_calls,
        "finish_reason": data.get("stop_reason"),
        "usage": _extract_usage(data),
    }


def _retry_after_seconds(resp: httpx.Response, attempt: int) -> float:
    hdr = resp.headers.get("retry-after")
    if hdr:
        try:
            return max(0.25, min(float(hdr), 60.0))
        except ValueError:
            pass
    base = min(1.5 * (2 ** attempt), 30.0)
    return base + random.uniform(0.0, 0.5)


class ModelClient:
    """Reusable async dual-API (Anthropic Messages / OpenAI Chat Completions) client."""

    def __init__(
        self,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None
        self.omit_temperature = False
        self.use_max_completion_tokens = False
        self.tools_unsupported = False
        self.disable_thinking = False
        self.disable_cache = not _env_flag("PLE_PROMPT_CACHE", default=True)

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(connect=30.0, read=self.timeout_sec, write=60.0, pool=30.0)
            self._client = httpx.AsyncClient(timeout=timeout, trust_env=True)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None

    async def chat(
        self,
        messages: Optional[List[Dict[str, Any]]] = None,
        prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Dict[str, Any]:
        backend, endpoint, api_key = resolve_backend()
        model_name = model or os.environ.get("MODEL_NAME", "ple-sponsored-model")

        if backend == "stub" or not endpoint:
            snippet = prompt or (json.dumps(messages[-1]) if messages else "")
            return {
                "ok": True,
                "model": model_name,
                "stub": True,
                "backend": "stub",
                "completion": (
                    f"[Local stub] Plan for: {snippet[:120]}...\n"
                    "Configure MODEL_BASE_URL (or ANTHROPIC_BASE_URL) to query a live model."
                ),
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0},
            }

        msg_list = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
        token_limit = int(max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS)
        thinking_budget = int(os.environ.get("PLE_THINKING_BUDGET", "0") or 0)
        reasoning_effort = (os.environ.get("PLE_REASONING_EFFORT") or "").strip()

        if backend == "anthropic":
            headers = {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
            }
        else:
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"

        def _build_payload() -> Dict[str, Any]:
            if backend == "anthropic":
                return _convert_to_anthropic_payload(
                    model_name=model_name,
                    messages=msg_list,
                    tools=None if self.tools_unsupported else tools,
                    token_limit=token_limit,
                    temperature=None if self.omit_temperature else temperature,
                    enable_cache=not self.disable_cache,
                    thinking_budget=0 if self.disable_thinking else thinking_budget,
                )
            body: Dict[str, Any] = {"model": model_name, "messages": msg_list}
            if self.use_max_completion_tokens:
                body["max_completion_tokens"] = token_limit
            else:
                body["max_tokens"] = token_limit
            if temperature is not None and not self.omit_temperature:
                body["temperature"] = temperature
            if reasoning_effort:
                body["reasoning_effort"] = reasoning_effort
            if tools and not self.tools_unsupported:
                body["tools"] = tools
                if tool_choice is not None:
                    body["tool_choice"] = tool_choice
            return body

        client = await self._ensure_client()
        transient_attempts = 0
        compat_adjustments = 0

        while True:
            payload = _build_payload()
            try:
                resp = await client.post(endpoint, json=payload, headers=headers)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if transient_attempts < self.max_retries:
                    delay = min(1.5 * (2 ** transient_attempts), 30.0) + random.uniform(0.0, 0.5)
                    transient_attempts += 1
                    logger.warning("Transient model error (%s), retrying in %.1fs", last_error, delay)
                    await asyncio.sleep(delay)
                    continue
                return {"ok": False, "model": model_name, "stub": False, "error": last_error}

            if resp.status_code in RETRYABLE_STATUS_CODES:
                last_error = f"HTTP {resp.status_code}: {resp.text[:400]}"
                if transient_attempts < self.max_retries:
                    delay = _retry_after_seconds(resp, transient_attempts)
                    transient_attempts += 1
                    logger.warning("Model returned %d, retrying in %.1fs", resp.status_code, delay)
                    await asyncio.sleep(delay)
                    continue
                return {"ok": False, "model": model_name, "stub": False, "error": last_error}

            if resp.status_code == 400 and compat_adjustments < 6:
                err_text = resp.text.lower()
                adjusted = False
                if "thinking" in err_text and not self.disable_thinking:
                    self.disable_thinking = True
                    adjusted = True
                if "cache_control" in err_text and not self.disable_cache:
                    self.disable_cache = True
                    adjusted = True
                if "temperature" in err_text and not self.omit_temperature:
                    self.omit_temperature = True
                    adjusted = True
                if backend == "openai" and "max_completion_tokens" in err_text and not self.use_max_completion_tokens:
                    self.use_max_completion_tokens = True
                    adjusted = True
                elif "max_tokens" in err_text and token_limit > 4096:
                    token_limit = 8192 if token_limit > 8192 else 4096
                    adjusted = True
                if tools and ("tool" in err_text or "function" in err_text) and not self.tools_unsupported:
                    self.tools_unsupported = True
                    adjusted = True
                if adjusted:
                    compat_adjustments += 1
                    continue

            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "model": model_name,
                    "stub": False,
                    "error": f"HTTP {resp.status_code}: {resp.text[:800]}",
                    "status_code": resp.status_code,
                }

            try:
                data = resp.json()
            except ValueError as exc:
                return {"ok": False, "model": model_name, "stub": False, "error": f"invalid JSON from model endpoint: {exc}"}

            if backend == "anthropic":
                out = _parse_anthropic_response(data, model_name)
                out["tools_unsupported"] = self.tools_unsupported
                return out

            choices = data.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            return {
                "ok": True,
                "model": data.get("model") or model_name,
                "stub": False,
                "backend": "openai",
                "completion": _extract_text_content(message.get("content")),
                "tool_calls": _extract_openai_tool_calls(message),
                "finish_reason": choice.get("finish_reason"),
                "usage": _extract_usage(data),
                "tools_unsupported": self.tools_unsupported,
            }


def register_model_tools(registry: MCPToolRegistry) -> None:
    """Register `model_query` on the local registry for direct/external callers."""
    client = ModelClient()

    async def model_query(
        prompt: Optional[str] = None,
        messages: Optional[List[Dict[str, Any]]] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = 0.2,
        max_tokens: Optional[int] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[Any] = None,
    ) -> Dict[str, Any]:
        return await client.chat(
            messages=messages,
            prompt=prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
        )

    registry.register(
        "model_query",
        model_query,
        {
            "type": "object",
            "properties": {
                "prompt": {"type": "string"},
                "messages": {"type": "array"},
                "model": {"type": "string", "default": None},
                "temperature": {"type": "number", "default": 0.2},
                "max_tokens": {"type": "integer", "default": DEFAULT_MAX_TOKENS},
                "tools": {"type": "array"},
                "tool_choice": {},
            },
        },
    )
