"""Foundation model query client & MCP tool for the PLE agent harness.

Supports:
  - Official PLE gateway env vars: MODEL_BASE_URL / OPENAI_BASE_URL (ending in /v1),
    MODEL_API_KEY / OPENAI_API_KEY, MODEL_NAME
  - Explicit full endpoint override via MODEL_ENDPOINT
  - Multi-turn `messages` arrays + native OpenAI `tools`/`tool_calls`
  - Automatic URL normalization (appends /chat/completions when given a /v1 base URL)
  - Exponential backoff retries with jitter on HTTP 429/5xx and transient network errors
  - Graceful HTTP 400 recovery for models that reject `temperature`, `max_tokens`, or `tools`
  - Token usage extraction (including prompt-cache read tokens) for `usage` protocol frames
  - Local stub fallback when no endpoint is configured (development only)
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
    if base.endswith("/v1"):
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
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    return ""


def _extract_usage(data: Dict[str, Any]) -> Dict[str, int]:
    """Normalize OpenAI/Anthropic-via-proxy usage fields."""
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


def _extract_tool_calls(message: Dict[str, Any]) -> List[Dict[str, Any]]:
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
    """Reusable async OpenAI-compatible chat completions client with retries."""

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

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(
                connect=30.0,
                read=self.timeout_sec,
                write=60.0,
                pool=30.0,
            )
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
        endpoint, configured = resolve_chat_endpoint()
        api_key = (
            os.environ.get("MODEL_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        model_name = model or os.environ.get("MODEL_NAME", "ple-sponsored-model")

        if not configured or not endpoint:
            snippet = prompt or (json.dumps(messages[-1]) if messages else "")
            return {
                "ok": True,
                "model": model_name,
                "stub": True,
                "completion": (
                    f"[Local stub] Plan for: {snippet[:120]}...\n"
                    "Configure MODEL_BASE_URL (or MODEL_ENDPOINT) to query a sponsored "
                    "foundation model (the evaluator supplies the key at runtime)."
                ),
                "tool_calls": [],
                "finish_reason": "stop",
                "usage": {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0},
            }

        if messages is None:
            messages = [{"role": "user", "content": prompt or ""}]

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        token_limit = int(max_tokens if max_tokens is not None else DEFAULT_MAX_TOKENS)
        reasoning_effort = (os.environ.get("PLE_REASONING_EFFORT") or "").strip()

        def _build_payload() -> Dict[str, Any]:
            body: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
            }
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
        last_error = "unknown model error"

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

            if resp.status_code == 400 and compat_adjustments < 4:
                err_text = resp.text.lower()
                adjusted = False
                if "temperature" in err_text and not self.omit_temperature:
                    self.omit_temperature = True
                    adjusted = True
                    logger.info("Model rejected temperature; omitting for subsequent calls")
                if "max_completion_tokens" in err_text and not self.use_max_completion_tokens:
                    self.use_max_completion_tokens = True
                    adjusted = True
                    logger.info("Model prefers max_completion_tokens; switching parameter name")
                elif "max_tokens" in err_text and token_limit > 4096:
                    token_limit = 8192 if token_limit > 8192 else 4096
                    adjusted = True
                    logger.info("Model rejected max_tokens; clamping to %d", token_limit)
                if tools and ("tool" in err_text or "function" in err_text) and not self.tools_unsupported:
                    self.tools_unsupported = True
                    adjusted = True
                    logger.info("Model rejected native tools param; falling back to text tool calling")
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
                return {
                    "ok": False,
                    "model": model_name,
                    "stub": False,
                    "error": f"invalid JSON from model endpoint: {exc}",
                }

            choices = data.get("choices") or []
            choice = choices[0] if choices and isinstance(choices[0], dict) else {}
            message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
            completion_text = _extract_text_content(message.get("content"))
            tool_calls = _extract_tool_calls(message)
            usage = _extract_usage(data)

            return {
                "ok": True,
                "model": data.get("model") or model_name,
                "stub": False,
                "completion": completion_text,
                "tool_calls": tool_calls,
                "finish_reason": choice.get("finish_reason"),
                "usage": usage,
                "tools_unsupported": self.tools_unsupported,
            }

        return {"ok": False, "model": model_name, "stub": False, "error": last_error}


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
