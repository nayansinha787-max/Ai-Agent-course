"""Compatibility helpers for running openai-agents with Gemini's OpenAI endpoint."""

from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Iterable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import dotenv
from agents import (
    OpenAIChatCompletionsModel,
    RunConfig,
    set_default_openai_api,
    set_default_openai_client,
    set_tracing_disabled,
)
from agents.models.chatcmpl_converter import Converter
from agents.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from openai import AsyncOpenAI
from openai.types.responses import ResponseFunctionToolCall

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GEMINI_AQ_MODEL = "gemini-3.5-flash-lite"

_EMPTY_ENV_PLACEHOLDERS = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_MODEL",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_DEFAULT_MODEL",
    "EXA_API_KEY",
)

_SENSITIVE_QUERY_KEYS = {"key", "apikey", "api_key", "exaapikey", "token", "secret"}

_EXTRA_CONTENT_CACHE: dict[str, Any] = {}
_PATCHED = False


def _clean_secret(value: str | None) -> str:
    """Strip quotes, Bearer prefix, whitespace, and trailing labels from an API key."""
    if not value:
        return ""
    cleaned = value.strip().strip("\"'").strip()
    if cleaned.lower().startswith("bearer "):
        cleaned = cleaned[7:].strip()
    if cleaned.startswith(("AIza", "AQ.", "sk-")) and any(ch.isspace() for ch in cleaned):
        cleaned = cleaned.split()[0]
    return cleaned


def load_project_env() -> None:
    """Load .env files from repo root and CWD, stripping empty placeholder vars."""
    repo_env = Path(__file__).resolve().parent / ".env"
    cwd_env = Path.cwd() / ".env"

    if repo_env.is_file():
        dotenv.load_dotenv(repo_env, override=False)
    if cwd_env.is_file() and cwd_env.resolve() != repo_env.resolve():
        dotenv.load_dotenv(cwd_env, override=False)

    for key in _EMPTY_ENV_PLACEHOLDERS:
        value = os.environ.get(key)
        if value is not None:
            cleaned = _clean_secret(value) if key.endswith("_KEY") else value.strip()
            if cleaned == "":
                os.environ.pop(key, None)
            elif cleaned != value:
                os.environ[key] = cleaned

    gemini_key = _clean_secret(
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )
    if gemini_key:
        os.environ["OPENAI_API_KEY"] = gemini_key
    if gemini_key and not (os.environ.get("OPENAI_BASE_URL") or "").strip():
        os.environ["OPENAI_BASE_URL"] = GEMINI_OPENAI_BASE_URL

    gemini_model = (os.environ.get("GEMINI_MODEL") or "").strip()
    if gemini_model and not (os.environ.get("OPENAI_DEFAULT_MODEL") or "").strip():
        os.environ["OPENAI_DEFAULT_MODEL"] = gemini_model


def has_llm_api_key() -> bool:
    """Return True if a Gemini or OpenAI API key is configured."""
    return any(
        (os.environ.get(k) or "").strip()
        for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY")
    )


def _normalize_base_url(
    base_url: str, api_key: str, *, is_gemini_env: bool = False
) -> str:
    """Resolve and normalize the OpenAI/Gemini base URL."""
    normalized = base_url.strip()
    if not normalized and (is_gemini_env or api_key.startswith(("AIza", "AQ."))):
        return GEMINI_OPENAI_BASE_URL

    if normalized and "generativelanguage.googleapis.com" in normalized:
        parsed = urlparse(normalized)
        path = parsed.path.rstrip("/")
        if not path.endswith("/openai"):
            path = f"{path}/openai/"
        else:
            path = f"{path}/"
        normalized = urlunparse(parsed._replace(path=path))

    return normalized


def _extract_extra_content(obj: Any) -> Any:
    """Extract Gemini `extra_content` from a dict or Pydantic OpenAI model."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        return obj.get("extra_content")
    extra = getattr(obj, "extra_content", None)
    if extra is not None:
        return extra
    model_extra = getattr(obj, "model_extra", None)
    if isinstance(model_extra, dict):
        return model_extra.get("extra_content")
    return None


def _attach_extra_content(item: ResponseFunctionToolCall, extra_content: Any) -> None:
    """Attach `extra_content` to a ResponseFunctionToolCall so model_dump preserves it."""
    if extra_content is not None:
        setattr(item, "extra_content", extra_content)


def enable_gemini_thought_signatures() -> None:
    """Patch openai-agents for Gemini parallel tool_calls and thought_signature round-trips."""
    global _PATCHED
    if _PATCHED:
        return

    orig_handle_stream = ChatCmplStreamHandler.handle_stream.__func__
    orig_message_to_output_items = Converter.message_to_output_items.__func__
    orig_items_to_messages = Converter.items_to_messages.__func__

    async def patched_handle_stream(
        cls: type[ChatCmplStreamHandler],
        response: Any,
        stream: AsyncIterator[Any],
    ) -> AsyncIterator[Any]:
        synthetic_by_call_id: dict[str, int] = {}
        active_synthetic_by_raw_idx: dict[int, int] = {}
        call_id_by_synthetic: dict[int, str] = {}
        pending_extra_by_synthetic: dict[int, Any] = {}
        next_synthetic_index = 0

        async def remapped_stream() -> AsyncIterator[Any]:
            nonlocal next_synthetic_index
            async for chunk in stream:
                choices = getattr(chunk, "choices", None)
                if choices:
                    choice0 = choices[0]
                    delta = getattr(choice0, "delta", None)
                    tool_calls = getattr(delta, "tool_calls", None) if delta else None
                    if tool_calls:
                        new_tool_calls = []
                        changed = False
                        for tc_delta in tool_calls:
                            raw_idx = getattr(tc_delta, "index", None)
                            if raw_idx is None:
                                raw_idx = 0
                            tc_id = getattr(tc_delta, "id", None) or ""

                            if tc_id:
                                if tc_id in synthetic_by_call_id:
                                    mapped_idx = synthetic_by_call_id[tc_id]
                                elif (
                                    raw_idx in active_synthetic_by_raw_idx
                                    and active_synthetic_by_raw_idx[raw_idx]
                                    not in call_id_by_synthetic
                                ):
                                    mapped_idx = active_synthetic_by_raw_idx[raw_idx]
                                else:
                                    mapped_idx = next_synthetic_index
                                    next_synthetic_index += 1
                                synthetic_by_call_id[tc_id] = mapped_idx
                                active_synthetic_by_raw_idx[raw_idx] = mapped_idx
                                call_id_by_synthetic[mapped_idx] = tc_id
                                if mapped_idx in pending_extra_by_synthetic:
                                    _EXTRA_CONTENT_CACHE[tc_id] = (
                                        pending_extra_by_synthetic.pop(mapped_idx)
                                    )
                            else:
                                if raw_idx in active_synthetic_by_raw_idx:
                                    mapped_idx = active_synthetic_by_raw_idx[raw_idx]
                                else:
                                    mapped_idx = next_synthetic_index
                                    next_synthetic_index += 1
                                    active_synthetic_by_raw_idx[raw_idx] = mapped_idx

                            extra_content = _extract_extra_content(tc_delta)
                            if extra_content is not None:
                                resolved_id = tc_id or call_id_by_synthetic.get(mapped_idx)
                                if resolved_id:
                                    _EXTRA_CONTENT_CACHE[resolved_id] = extra_content
                                else:
                                    pending_extra_by_synthetic[mapped_idx] = extra_content

                            if mapped_idx != tc_delta.index:
                                tc_delta = tc_delta.model_copy(update={"index": mapped_idx})
                                changed = True
                            new_tool_calls.append(tc_delta)

                        if changed:
                            new_delta = delta.model_copy(update={"tool_calls": new_tool_calls})
                            new_choice0 = choice0.model_copy(update={"delta": new_delta})
                            chunk = chunk.model_copy(
                                update={"choices": [new_choice0, *choices[1:]]}
                            )

                yield chunk

        async for event in orig_handle_stream(cls, response, remapped_stream()):
            event_type = getattr(event, "type", None)
            if event_type in ("response.output_item.added", "response.output_item.done"):
                item = getattr(event, "item", None)
                if isinstance(item, ResponseFunctionToolCall):
                    extra = _EXTRA_CONTENT_CACHE.get(item.call_id)
                    if extra is not None:
                        _attach_extra_content(item, extra)
            elif event_type == "response.completed":
                completed_resp = getattr(event, "response", None)
                outputs = getattr(completed_resp, "output", None) or []
                for item in outputs:
                    if isinstance(item, ResponseFunctionToolCall):
                        extra = _EXTRA_CONTENT_CACHE.get(item.call_id)
                        if extra is not None:
                            _attach_extra_content(item, extra)
            yield event

    def patched_message_to_output_items(
        cls: type[Converter], message: Any
    ) -> list[Any]:
        items = orig_message_to_output_items(cls, message)
        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            extra_by_id: dict[str, Any] = {}
            for tc in tool_calls:
                tc_id = getattr(tc, "id", None)
                extra = _extract_extra_content(tc)
                if tc_id and extra is not None:
                    extra_by_id[tc_id] = extra
                    _EXTRA_CONTENT_CACHE[tc_id] = extra

            if extra_by_id:
                for item in items:
                    if (
                        isinstance(item, ResponseFunctionToolCall)
                        and item.call_id in extra_by_id
                    ):
                        _attach_extra_content(item, extra_by_id[item.call_id])
        return items

    def patched_items_to_messages(
        cls: type[Converter], items: str | Iterable[Any]
    ) -> list[Any]:
        if isinstance(items, str):
            return orig_items_to_messages(cls, items)

        items_list = list(items)
        extra_by_call_id: dict[str, Any] = {}
        for item in items_list:
            if isinstance(item, dict) and item.get("type") == "function_call":
                call_id = item.get("call_id")
                extra = item.get("extra_content")
                if call_id and extra is not None:
                    extra_by_call_id[call_id] = extra
                    _EXTRA_CONTENT_CACHE[call_id] = extra
                elif call_id and call_id in _EXTRA_CONTENT_CACHE:
                    extra_by_call_id[call_id] = _EXTRA_CONTENT_CACHE[call_id]

        messages = orig_items_to_messages(cls, items_list)
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "assistant":
                tool_calls = msg.get("tool_calls")
                if isinstance(tool_calls, list):
                    for tc in tool_calls:
                        if isinstance(tc, dict):
                            tc_id = tc.get("id")
                            extra = extra_by_call_id.get(tc_id) or (
                                _EXTRA_CONTENT_CACHE.get(tc_id) if tc_id else None
                            )
                            if extra is not None and "extra_content" not in tc:
                                tc["extra_content"] = extra
        return messages

    ChatCmplStreamHandler.handle_stream = classmethod(patched_handle_stream)
    Converter.message_to_output_items = classmethod(patched_message_to_output_items)
    Converter.items_to_messages = classmethod(patched_items_to_messages)
    _PATCHED = True


def build_run_config() -> RunConfig:
    """Build a RunConfig configured for OpenAI or Gemini's OpenAI-compatible endpoint."""
    load_project_env()

    gemini_key = _clean_secret(
        os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    )
    openai_key = _clean_secret(os.environ.get("OPENAI_API_KEY"))
    api_key = gemini_key or openai_key
    raw_base_url = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    base_url = _normalize_base_url(
        raw_base_url, api_key, is_gemini_env=bool(gemini_key)
    )
    model_name = (
        os.environ.get("GEMINI_MODEL")
        or os.environ.get("OPENAI_DEFAULT_MODEL")
        or ""
    ).strip()

    if base_url and api_key:
        enable_gemini_thought_signatures()
        set_tracing_disabled(True)
        if not model_name:
            model_name = (
                DEFAULT_GEMINI_AQ_MODEL
                if api_key.startswith("AQ.")
                else DEFAULT_GEMINI_MODEL
            )
            os.environ["OPENAI_DEFAULT_MODEL"] = model_name

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        set_default_openai_client(client, use_for_tracing=False)
        set_default_openai_api("chat_completions")

        return RunConfig(
            model=OpenAIChatCompletionsModel(
                model=model_name,
                openai_client=client,
            ),
            tracing_disabled=True,
        )

    if model_name:
        return RunConfig(model=model_name)
    return RunConfig()


def _sanitize_url(url: str) -> str:
    """Redact sensitive query parameters from a URL."""
    if not url:
        return ""
    parsed = urlparse(url)
    if not parsed.query:
        return url
    sanitized_params = [
        (k, "REDACTED" if k.lower() in _SENSITIVE_QUERY_KEYS else v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=True)
    ]
    return urlunparse(parsed._replace(query=urlencode(sanitized_params)))


def _redact_secrets(text: str) -> str:
    """Redact API keys and bearer tokens from error text."""
    if not text:
        return ""
    text = re.sub(r"AIza[0-9A-Za-z\-_]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"AQ\.[0-9A-Za-z\-_.]{20,}", "[REDACTED_KEY]", text)
    text = re.sub(r"sk-[0-9A-Za-z\-_]{16,}", "[REDACTED_KEY]", text)
    text = re.sub(r"(?i)(Bearer\s+)[0-9A-Za-z\-_.=]+", r"\1[REDACTED]", text)
    text = re.sub(
        r"(?i)(exaApiKey=|api_key=|apikey=|key=)[^&\s\"']+",
        r"\1[REDACTED]",
        text,
    )
    return text


def _extract_model_from_request(request: Any) -> str | None:
    """Extract the model name from an httpx.Request JSON payload if present."""
    if request is None:
        return None
    content = getattr(request, "content", None)
    if not content:
        return None
    try:
        if isinstance(content, bytes):
            payload = json.loads(content.decode("utf-8", errors="ignore"))
        elif isinstance(content, str):
            payload = json.loads(content)
        else:
            return None
        if isinstance(payload, dict) and payload.get("model"):
            return str(payload["model"])
    except Exception:
        return None
    return None


def format_agent_error(exc: BaseException) -> str:
    """Format agent/API errors with HTTP status, request URL, model, and response text."""
    response = getattr(exc, "response", None)
    request = getattr(exc, "request", None) or (
        getattr(response, "request", None) if response is not None else None
    )

    status_code = getattr(exc, "status_code", None)
    if status_code is None and response is not None:
        status_code = getattr(response, "status_code", None)

    raw_url = ""
    if request is not None and getattr(request, "url", None) is not None:
        raw_url = str(request.url)
    elif response is not None and getattr(response, "url", None) is not None:
        raw_url = str(response.url)
    safe_url = _sanitize_url(raw_url)

    model_name = (
        _extract_model_from_request(request)
        or (os.environ.get("OPENAI_DEFAULT_MODEL") or "").strip()
        or None
    )

    body = getattr(exc, "body", None)
    response_text = ""
    if body is not None:
        try:
            response_text = (
                json.dumps(body, ensure_ascii=False)
                if isinstance(body, (dict, list))
                else str(body)
            )
        except Exception:
            response_text = str(body)
    elif response is not None:
        try:
            response_text = getattr(response, "text", "") or ""
        except Exception:
            response_text = ""

    if not response_text:
        response_text = str(exc)

    response_text = _redact_secrets(response_text).strip()
    if len(response_text) > 800:
        response_text = response_text[:800] + "..."

    parts: list[str] = []
    if status_code is not None:
        parts.append(f"HTTP {status_code}")
    if model_name:
        parts.append(f"model={model_name}")
    if safe_url:
        parts.append(f"url={safe_url}")

    header = f"{type(exc).__name__}"
    if parts:
        header = f"{header} ({', '.join(parts)})"

    if response_text:
        if "invalid auth key" in response_text.lower() or "valid api key" in response_text.lower():
            active_src = (
                "GEMINI_API_KEY"
                if (os.environ.get("GEMINI_API_KEY") or "").strip()
                else "GOOGLE_API_KEY"
                if (os.environ.get("GOOGLE_API_KEY") or "").strip()
                else "OPENAI_API_KEY"
            )
            active_key = _clean_secret(os.environ.get(active_src))
            prefix = active_key[:3] if len(active_key) >= 3 else "unset"
            return (
                f"{header}: {response_text} "
                f"[hint: check {active_src} (prefix={prefix!r}, len={len(active_key)}) "
                f"for extra characters, quotes, or a revoked key]"
            )
        return f"{header}: {response_text}"
    return header
