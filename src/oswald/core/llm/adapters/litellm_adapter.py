"""LiteLLM adapter — production LLMClient implementation.

Implements LLMClient Protocol using LiteLLM raw completion

Vendor coupling boundary: this is the ONLY file that imports litellm.
"""

import asyncio
import json
import math
import os
import random
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import structlog

from oswald.config import DEFAULT_GATEWAY_PROVIDER
from oswald.core.llm.adapters.providers import resolve_provider_profile
from oswald.core.llm.exceptions import (
    LLMProviderError,
    LLMRateLimitError,
)
from oswald.core.llm.protocol import LLMClient
from oswald.core.llm.types import (
    LLMRequest,
    LLMResponse,
    Message,
    StopReason,
    TokenUsage,
    ToolCall,
    ToolDefinition,
)

logger = structlog.get_logger()

_STOP_REASON_MAP: dict[str, StopReason] = {
    "stop": StopReason.END_TURN,
    "end_turn": StopReason.END_TURN,
    "tool_calls": StopReason.TOOL_USE,
    "function_call": StopReason.TOOL_USE,
    "length": StopReason.MAX_TOKENS,
    "content_filter": StopReason.CONTENT_FILTER,
}


_DEFAULT_PLACEHOLDER_KEY = "your-llm-provider-key-here"
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({408, 500, 502, 503, 504, 529})


def _extract_retry_after(exc: Any) -> float | None:
    """Extract a finite, non-negative Retry-After delay (in seconds) case-insensitively."""
    for source in (exc, getattr(exc, "original_exception", None)):
        if source is None:
            continue
        for headers in (
            getattr(source, "headers", None),
            getattr(source, "litellm_response_headers", None),
            getattr(getattr(source, "response", None), "headers", None),
        ):
            if not isinstance(headers, Mapping):
                continue
            for key, value in headers.items():
                if isinstance(key, str) and key.lower() == "retry-after":
                    try:
                        parsed = float(value)
                    except (ValueError, TypeError):
                        return None
                    return parsed if math.isfinite(parsed) and parsed >= 0 else None
    return None


@dataclass(frozen=True, slots=True)
class ModelEndpoint:
    """Optional API key and provider base URL override for a model or agent binding."""

    api_key: str | None = None
    api_base: str | None = None


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Scrub any non-empty secret tokens from error or log messages."""
    redacted = text
    for secret in sorted(
        {s for s in secrets if s and s != _DEFAULT_PLACEHOLDER_KEY}, key=len, reverse=True
    ):
        if secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


class _ScopedLLMClient:
    """Thin LLMClient wrapper binding an explicit ModelEndpoint to a shared LiteLLMAdapter."""

    def __init__(self, adapter: "LiteLLMAdapter", endpoint: ModelEndpoint) -> None:
        self._adapter = adapter
        self._endpoint = endpoint

    async def complete(self, request: LLMRequest) -> LLMResponse:
        return await self._adapter._complete(request, endpoint_override=self._endpoint)


@dataclass(frozen=True)
class RetryConfig:
    """Retry policy configuration for transient provider failures."""

    max_retries: int = 3
    base_delay_seconds: float = 1.0
    max_delay_seconds: float = 60.0
    jitter_factor: float = 0.5


def _compute_delay(attempt: int, config: RetryConfig) -> float:
    capped = min(config.base_delay_seconds * (2**attempt), config.max_delay_seconds)
    jitter = random.uniform(0.0, config.jitter_factor * capped)  # noqa: S311
    return float(capped + jitter)


async def retry_with_backoff[T](
    fn: Callable[[], Awaitable[T]],
    config: RetryConfig,
    *,
    run_id: str = "",
) -> T:
    last_exception: Exception | None = None

    for attempt in range(config.max_retries + 1):
        try:
            return await fn()
        except LLMRateLimitError as exc:
            last_exception = exc
            delay = (
                exc.retry_after_seconds
                if exc.retry_after_seconds is not None
                else _compute_delay(attempt, config)
            )
            logger.warning(
                "llm.rate_limited",
                run_id=run_id,
                attempt=attempt + 1,
                retry_after=delay,
            )
        except LLMProviderError as exc:
            last_exception = exc
            if not exc.is_retryable:
                raise
            delay = _compute_delay(attempt, config)
            logger.warning(
                "llm.provider_error_retryable",
                run_id=run_id,
                attempt=attempt + 1,
                status_code=exc.status_code,
                delay=delay,
            )

        if attempt < config.max_retries:
            await asyncio.sleep(delay)

    raise (
        last_exception
        if last_exception is not None
        else RuntimeError("Retry loop exhausted without result")
    )


class LiteLLMAdapter:
    """Production LLMClient backed by LiteLLM."""

    def __init__(
        self,
        *,
        api_key: str,
        api_base: str | None = None,
        retry_config: RetryConfig | None = None,
        run_id: str = "",
        timeout_seconds: float = 90,
        min_request_interval_seconds: float = 0,
        default_stream: bool | None = None,
        enable_prompt_caching: bool | None = None,
        enable_thinking: bool | None = None,
        default_max_tokens: int | None = None,
        provider_api_keys: dict[str, str] | None = None,
        gateway_urls: dict[str, str] | None = None,
        gateway_provider: str = DEFAULT_GATEWAY_PROVIDER,
        model_endpoints: dict[str, ModelEndpoint] | None = None,
        use_profile_timeout: bool = False,
        use_profile_interval: bool = False,
    ) -> None:
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be finite and positive")
        if not math.isfinite(min_request_interval_seconds) or min_request_interval_seconds < 0:
            raise ValueError("min_request_interval_seconds must be finite and nonnegative")
        self._timeout_seconds = timeout_seconds
        self._min_request_interval_seconds = min_request_interval_seconds
        self._use_profile_timeout = use_profile_timeout
        self._use_profile_interval = use_profile_interval
        self._explicit_stream = default_stream
        env_stream = os.getenv("OSWALD_LLM_STREAM", "").lower()
        self._default_stream = (
            default_stream
            if default_stream is not None
            else (env_stream in {"1", "true", "yes"} if env_stream else None)
        )
        self._enable_prompt_caching = (
            enable_prompt_caching
            if enable_prompt_caching is not None
            else os.getenv("OSWALD_LLM_PROMPT_CACHING", "").lower() in {"1", "true", "yes"}
        )
        self._enable_thinking = (
            enable_thinking
            if enable_thinking is not None
            else os.getenv("OSWALD_LLM_ENABLE_THINKING", "").lower() in {"1", "true", "yes"}
        )
        self._default_max_tokens = default_max_tokens
        self._provider_api_keys = dict(provider_api_keys or {})
        self._model_endpoints = dict(model_endpoints or {})
        self._request_lock = asyncio.Lock()
        self._last_request_started: float | None = None
        self._provider_locks: dict[str, asyncio.Lock] = {}
        self._last_request_started_by_provider: dict[str, float] = {}
        self._api_key = api_key
        self._api_base = api_base
        self._gateway_provider = gateway_provider
        self._gateway_urls = dict(gateway_urls or {})
        if api_base:
            self._gateway_urls["LLM_BASE_URL"] = api_base
        self._retry_config = retry_config or RetryConfig()
        self._run_id = run_id
        self._fixed_temp_models: dict[str, float] = {}

        # Suppress LiteLLM's verbose stdout logging in favor of structlog
        import litellm

        litellm.suppress_debug_info = True

    def for_endpoint(self, endpoint: ModelEndpoint) -> LLMClient:
        """Return an LLMClient bound to a specific endpoint while sharing rate limits."""
        return _ScopedLLMClient(self, endpoint)

    def _active_secrets(self, endpoint_override: ModelEndpoint | None = None) -> tuple[str, ...]:
        secrets: list[str] = [self._api_key, *self._provider_api_keys.values()]
        for ep in self._model_endpoints.values():
            if ep.api_key:
                secrets.append(ep.api_key)
        if endpoint_override and endpoint_override.api_key:
            secrets.append(endpoint_override.api_key)
        return tuple(secrets)

    async def _wait_for_request_slot(
        self,
        *,
        profile_name: str | None = None,
        min_interval_seconds: float | None = None,
    ) -> None:
        interval = (
            self._min_request_interval_seconds
            if min_interval_seconds is None
            else min_interval_seconds
        )
        if interval == 0:
            return
        if profile_name is not None and self._use_profile_interval:
            lock = self._provider_locks.setdefault(profile_name, asyncio.Lock())
            async with lock:
                last_started = self._last_request_started_by_provider.get(profile_name)
                if last_started is not None:
                    remaining = last_started + interval - time.monotonic()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                self._last_request_started_by_provider[profile_name] = time.monotonic()
            return
        async with self._request_lock:
            if self._last_request_started is not None:
                remaining = self._last_request_started + interval - time.monotonic()
                if remaining > 0:
                    await asyncio.sleep(remaining)
            self._last_request_started = time.monotonic()

    async def complete(self, request: LLMRequest) -> LLMResponse:
        return await self._complete(request)

    async def _complete(
        self,
        request: LLMRequest,
        *,
        endpoint_override: ModelEndpoint | None = None,
    ) -> LLMResponse:
        profile = resolve_provider_profile(request.model)
        effective_timeout = (
            profile.default_timeout_seconds if self._use_profile_timeout else self._timeout_seconds
        )
        effective_interval = (
            profile.default_min_request_interval_seconds
            if self._use_profile_interval
            else self._min_request_interval_seconds
        )
        kwargs = self._build_litellm_kwargs(
            request,
            timeout_seconds=effective_timeout,
            endpoint_override=endpoint_override,
        )
        secrets = self._active_secrets(endpoint_override)

        async def _attempt_once() -> LLMResponse:
            await self._wait_for_request_slot(
                profile_name=profile.name,
                min_interval_seconds=effective_interval,
            )
            import litellm
            from litellm.exceptions import (
                APIConnectionError,
                APIError,
                RateLimitError,
                ServiceUnavailableError,
            )
            from litellm.exceptions import Timeout as LiteLLMTimeout

            start = time.monotonic()
            try:
                logger.debug(
                    "llm.completion.started",
                    run_id=self._run_id,
                    model=request.model,
                    timeout_seconds=effective_timeout,
                )
                async with asyncio.timeout(effective_timeout):
                    raw = await litellm.acompletion(**kwargs)
                    if kwargs.get("stream"):
                        response = await self._consume_stream(raw, request.model, start)
                        elapsed = response.provider_metadata.get(
                            "elapsed_seconds", time.monotonic() - start
                        )
                    else:
                        elapsed = time.monotonic() - start
                        response = self._translate_response(raw, request.model, elapsed)

                logger.debug(
                    "llm.completion.success",
                    run_id=self._run_id,
                    model=request.model,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    elapsed_seconds=round(elapsed, 3),
                    stop_reason=response.stop_reason,
                )
                return response
            except (TimeoutError, LiteLLMTimeout) as exc:
                raise LLMProviderError(
                    f"Model request timed out after {effective_timeout:g} seconds",
                    model=request.model,
                    is_retryable=True,
                ) from exc
            except RateLimitError as exc:
                raise LLMRateLimitError(
                    redact_secrets(str(exc), secrets),
                    model=request.model,
                    retry_after_seconds=_extract_retry_after(exc),
                ) from exc
            except (APIConnectionError, ServiceUnavailableError, APIError) as exc:
                raw_status = getattr(exc, "status_code", None)
                status = (
                    raw_status
                    if isinstance(raw_status, int) and not isinstance(raw_status, bool)
                    else None
                )
                if status == 429:
                    raise LLMRateLimitError(
                        redact_secrets(str(exc), secrets),
                        model=request.model,
                        retry_after_seconds=_extract_retry_after(exc),
                    ) from exc
                is_transient_transport = isinstance(
                    exc, (APIConnectionError, ServiceUnavailableError)
                )
                is_retryable = (
                    status in _RETRYABLE_STATUS_CODES
                    if status is not None
                    else is_transient_transport
                )
                raise LLMProviderError(
                    redact_secrets(str(exc), secrets),
                    model=request.model,
                    status_code=status,
                    is_retryable=is_retryable,
                ) from exc

        async def _call() -> LLMResponse:
            try:
                return await _attempt_once()
            except LLMProviderError as exc:
                if (
                    exc.status_code == 400
                    and "temperature" in str(exc).lower()
                    and kwargs.get("temperature") != 1.0
                ):
                    logger.warning(
                        "llm.temperature_fallback",
                        run_id=self._run_id,
                        model=request.model,
                        from_temperature=kwargs.get("temperature"),
                        to_temperature=1.0,
                    )
                    self._fixed_temp_models[request.model] = 1.0
                    kwargs["temperature"] = 1.0
                    return await _attempt_once()
                raise

        return await retry_with_backoff(
            _call,
            config=self._retry_config,
            run_id=self._run_id,
        )

    def _build_litellm_kwargs(
        self,
        request: LLMRequest,
        *,
        timeout_seconds: float | None = None,
        endpoint_override: ModelEndpoint | None = None,
    ) -> dict[str, Any]:
        profile = resolve_provider_profile(request.model)
        endpoint = endpoint_override or self._model_endpoints.get(request.model)
        effective_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else (
                profile.default_timeout_seconds
                if self._use_profile_timeout
                else self._timeout_seconds
            )
        )
        messages = [
            self._translate_message(m, auto_cache=bool(self._enable_prompt_caching))
            for m in request.messages
        ]

        max_tokens = (
            self._default_max_tokens
            if self._default_max_tokens is not None
            else min(request.max_tokens, profile.default_max_tokens)
        )

        endpoint_key = endpoint.api_key.strip() if endpoint and endpoint.api_key else None
        endpoint_base = endpoint.api_base.strip() if endpoint and endpoint.api_base else None
        provider_key = (
            (self._provider_api_keys.get(profile.api_key_env) or os.getenv(profile.api_key_env))
            if profile.api_key_env
            else None
        )
        effective_base = endpoint_base or self._api_base
        api_key: str | None
        if profile.gateway_url_env:
            effective_base, api_key = profile.gateway_endpoint(
                self._gateway_urls,
                provider_key if profile.api_key_env else self._api_key,
                endpoint_base,
                endpoint_key,
            )
            if not effective_base or not api_key or api_key == _DEFAULT_PLACEHOLDER_KEY:
                raise LLMProviderError("Gateway URL and API key are required", model=request.model)
        elif endpoint_key:
            api_key = endpoint_key
        elif provider_key:
            api_key = provider_key
        elif effective_base and self._api_key == _DEFAULT_PLACEHOLDER_KEY:
            api_key = None
        else:
            api_key = self._api_key

        temperature = self._fixed_temp_models.get(
            request.model,
            profile.resolve_temperature(request.model, request.temperature),
        )

        kwargs: dict[str, Any] = {
            "model": request.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "timeout": effective_timeout,
            "num_retries": 0,
            "drop_params": True,
        }
        if profile.gateway_url_env:
            # Strip only the routing namespace. Gateway model IDs can contain slashes.
            model_id = request.model.partition("/")[2].strip()
            if not model_id:
                raise LLMProviderError("Missing gateway model ID", model=request.model)
            # LiteLLM consumes one protocol prefix. Always prepend it, even when
            # the gateway ID itself begins with the same namespace.
            kwargs["model"] = f"{self._gateway_provider}/{model_id}"
        if api_key is not None:
            kwargs["api_key"] = api_key

        if request.stream or self._default_stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

        extra_body = profile.extra_body(request.model, enable_thinking=self._enable_thinking)
        if extra_body is not None:
            kwargs["extra_body"] = extra_body

        if effective_base:
            kwargs["api_base"] = effective_base

        if request.tools:
            kwargs["tools"] = [self._translate_tool_def(t) for t in request.tools]

        if request.stop_sequences:
            kwargs["stop"] = request.stop_sequences

        return kwargs

    @staticmethod
    def _translate_message(msg: Message, *, auto_cache: bool = False) -> dict[str, Any]:
        cache_type = msg.cache_control
        if cache_type is None and auto_cache and msg.role.value == "system":
            cache_type = "ephemeral"

        if cache_type and msg.content:
            content_payload: Any = [
                {
                    "type": "text",
                    "text": msg.content,
                    "cache_control": {"type": cache_type},
                }
            ]
        else:
            content_payload = msg.content

        result: dict[str, Any] = {"role": msg.role.value, "content": content_payload}

        if msg.tool_calls:
            result["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in msg.tool_calls
            ]

        if msg.tool_call_id is not None:
            result["tool_call_id"] = msg.tool_call_id

        return result

    @staticmethod
    def _translate_tool_def(tool: ToolDefinition) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.parameters,
            },
        }

    @staticmethod
    def _translate_response(raw: Any, model: str, elapsed: float) -> LLMResponse:
        choice = raw.choices[0]
        message = choice.message

        content = message.content or ""

        tool_calls: list[ToolCall] = []
        raw_tool_calls = getattr(message, "tool_calls", None)
        if raw_tool_calls:
            for tc in raw_tool_calls:
                tc_id = getattr(tc, "id", None)
                tc_func = getattr(tc, "function", None)
                tc_name = getattr(tc_func, "name", None) if tc_func is not None else None
                if not isinstance(tc_id, str) or not tc_id.strip():
                    raise LLMProviderError(
                        "Malformed tool call from model: missing tool call id",
                        model=model,
                        is_retryable=True,
                    )
                if not isinstance(tc_name, str) or not tc_name.strip():
                    raise LLMProviderError(
                        f"Malformed tool call '{tc_id}' from model: missing function name",
                        model=model,
                        is_retryable=True,
                    )
                args = getattr(tc_func, "arguments", None)
                if isinstance(args, str):
                    stripped_args = args.strip()
                    if not stripped_args:
                        parsed_args: Any = {}
                    else:
                        try:
                            parsed_args = json.loads(stripped_args)
                        except json.JSONDecodeError as exc:
                            raise LLMProviderError(
                                f"Malformed JSON arguments in tool call '{tc_name}' ({tc_id}): {exc}",
                                model=model,
                                is_retryable=True,
                            ) from exc
                else:
                    parsed_args = args

                if not isinstance(parsed_args, dict):
                    raise LLMProviderError(
                        f"Invalid arguments type in tool call '{tc_name}' ({tc_id}): "
                        f"expected JSON object, got {type(parsed_args).__name__}",
                        model=model,
                        is_retryable=True,
                    )

                tool_calls.append(
                    ToolCall(
                        id=tc_id,
                        name=tc_name,
                        arguments=parsed_args,
                    )
                )

        finish = choice.finish_reason or ""
        stop_reason = _STOP_REASON_MAP.get(finish, StopReason.UNKNOWN)

        usage_data = getattr(raw, "usage", None)
        usage = LiteLLMAdapter._extract_usage(usage_data)

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=model,
            provider_metadata={
                "elapsed_seconds": round(elapsed, 3),
                "raw_finish_reason": finish,
                "usage_available": (
                    getattr(usage_data, "prompt_tokens", None) is not None
                    and getattr(usage_data, "completion_tokens", None) is not None
                ),
            },
        )

    @staticmethod
    def _extract_usage(usage_data: Any) -> TokenUsage:
        cached = getattr(usage_data, "cache_read_input_tokens", None)
        if cached is None:
            details = getattr(usage_data, "prompt_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) if details is not None else 0
        return TokenUsage(
            prompt_tokens=getattr(usage_data, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage_data, "completion_tokens", 0) or 0,
            total_tokens=getattr(usage_data, "total_tokens", 0) or 0,
            cached_tokens=cached or 0,
        )

    @staticmethod
    async def _consume_stream(raw_stream: Any, model: str, start: float) -> LLMResponse:
        content_parts: list[str] = []
        tool_buffers: dict[int, dict[str, str]] = {}
        finish = ""
        usage_data: Any = None

        first_token: float | None = None
        async for chunk in raw_stream:
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage is not None:
                usage_data = chunk_usage
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            choice = choices[0]
            if getattr(choice, "finish_reason", None):
                finish = choice.finish_reason
            delta = getattr(choice, "delta", None)
            if delta is None:
                continue
            delta_content = getattr(delta, "content", None)
            if isinstance(delta_content, str) and delta_content:
                content_parts.append(delta_content)
            raw_tcs = getattr(delta, "tool_calls", None)
            if first_token is None and (delta_content or raw_tcs):
                first_token = round(time.monotonic() - start, 4)
            if raw_tcs:
                for tc in raw_tcs:
                    idx = getattr(tc, "index", 0) or 0
                    buf = tool_buffers.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                    if getattr(tc, "id", None):
                        buf["id"] = tc.id
                    fn = getattr(tc, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            buf["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            buf["arguments"] += fn.arguments

        tool_calls: list[ToolCall] = []
        for idx in sorted(tool_buffers):
            buf = tool_buffers[idx]
            tc_id = buf["id"]
            tc_name = buf["name"]
            if not tc_id.strip():
                raise LLMProviderError(
                    "Malformed streamed tool call from model: missing tool call id",
                    model=model,
                    is_retryable=True,
                )
            if not tc_name.strip():
                raise LLMProviderError(
                    f"Malformed streamed tool call '{tc_id}' from model: missing function name",
                    model=model,
                    is_retryable=True,
                )
            stripped_args = buf["arguments"].strip()
            if not stripped_args:
                parsed_args: Any = {}
            else:
                try:
                    parsed_args = json.loads(stripped_args)
                except json.JSONDecodeError as exc:
                    raise LLMProviderError(
                        f"Malformed JSON arguments in streamed tool call '{tc_name}' ({tc_id}): {exc}",
                        model=model,
                        is_retryable=True,
                    ) from exc
            if not isinstance(parsed_args, dict):
                raise LLMProviderError(
                    f"Invalid arguments type in streamed tool call '{tc_name}' ({tc_id})",
                    model=model,
                    is_retryable=True,
                )
            tool_calls.append(ToolCall(id=tc_id, name=tc_name, arguments=parsed_args))

        elapsed = time.monotonic() - start
        stop_reason = _STOP_REASON_MAP.get(finish, StopReason.UNKNOWN)
        usage = LiteLLMAdapter._extract_usage(usage_data)
        return LLMResponse(
            content="".join(content_parts),
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            usage=usage,
            model=model,
            provider_metadata={
                "elapsed_seconds": round(elapsed, 3),
                "raw_finish_reason": finish,
                "streamed": True,
                "first_token_seconds": first_token,
                "usage_available": (
                    getattr(usage_data, "prompt_tokens", None) is not None
                    and getattr(usage_data, "completion_tokens", None) is not None
                ),
            },
        )
