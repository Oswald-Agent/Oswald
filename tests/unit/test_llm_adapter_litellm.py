"""Unit tests for LiteLLMAdapter translation, execution, and error handling."""

from types import MappingProxyType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import litellm
import pytest
from litellm.exceptions import (
    APIConnectionError,
    APIError,
    MidStreamFallbackError,
    RateLimitError,
    ServiceUnavailableError,
)

from oswald.core.llm.adapters.litellm_adapter import (
    LiteLLMAdapter,
    ModelEndpoint,
    RetryConfig,
    redact_secrets,
)
from oswald.core.llm.exceptions import LLMProviderError, LLMRateLimitError
from oswald.core.llm.types import (
    LLMRequest,
    Message,
    Role,
    StopReason,
    ToolCall,
    ToolDefinition,
)


def _make_dummy_response(
    content: str = "Test response",
    finish_reason: str = "stop",
    tool_calls: list[Any] | None = None,
    prompt_tokens: int = 15,
    completion_tokens: int = 25,
) -> SimpleNamespace:
    """Helper creating a LiteLLM-like response namespace."""
    message = SimpleNamespace(
        content=content,
        tool_calls=tool_calls,
    )
    choice = SimpleNamespace(
        message=message,
        finish_reason=finish_reason,
    )
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    return SimpleNamespace(
        choices=[choice],
        usage=usage,
    )


async def test_litellm_adapter_builds_complete_kwargs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LiteLLMAdapter correctly builds kwargs for litellm.acompletion."""
    mock_acompletion = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(
        api_key="sk-test-key",
        api_base="https://custom.api.base/v1",
        run_id="run-kwarg-test",
    )

    tool = ToolDefinition(
        name="web_search",
        description="Search web",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
    )
    req = LLMRequest(
        model="claude-3-5-sonnet-20241022",
        messages=[
            Message(role=Role.SYSTEM, content="System prompt"),
            Message(role=Role.USER, content="User question"),
            Message(
                role=Role.ASSISTANT,
                content="",
                tool_calls=[ToolCall(id="call_99", name="web_search", arguments={"query": "AI"})],
            ),
            Message(role=Role.TOOL, content="Results here", tool_call_id="call_99"),
        ],
        tools=[tool],
        max_tokens=2048,
        temperature=0.5,
        stop_sequences=["STOP_NOW"],
    )

    resp = await adapter.complete(req)
    assert resp.content == "Test response"
    assert mock_acompletion.await_count == 1

    called_kwargs = mock_acompletion.call_args.kwargs
    assert called_kwargs["model"] == "claude-3-5-sonnet-20241022"
    assert called_kwargs["api_key"] == "sk-test-key"
    assert called_kwargs["api_base"] == "https://custom.api.base/v1"
    assert called_kwargs["max_tokens"] == 2048
    assert called_kwargs["temperature"] == 0.5
    assert called_kwargs["stop"] == ["STOP_NOW"]

    # Verify message serialization
    messages = called_kwargs["messages"]
    assert len(messages) == 4
    assert messages[0] == {"role": "system", "content": "System prompt"}
    assert messages[1] == {"role": "user", "content": "User question"}
    assert messages[2]["role"] == "assistant"
    assert messages[2]["tool_calls"] == [
        {
            "id": "call_99",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": '{"query": "AI"}',
            },
        }
    ]
    assert messages[3] == {
        "role": "tool",
        "content": "Results here",
        "tool_call_id": "call_99",
    }

    # Verify tool serialization
    tools = called_kwargs["tools"]
    assert len(tools) == 1
    assert tools[0] == {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search web",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }


async def test_litellm_adapter_omits_optional_kwargs_when_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify optional fields like api_base, tools, and stop are omitted when empty."""
    mock_acompletion = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-test-key", api_base=None)
    req = LLMRequest(
        model="gpt-4o",
        messages=[Message(role=Role.USER, content="Hello")],
    )

    await adapter.complete(req)
    called_kwargs = mock_acompletion.call_args.kwargs

    assert "api_base" not in called_kwargs
    assert "tools" not in called_kwargs
    assert "stop" not in called_kwargs


async def test_litellm_adapter_parses_response_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify tool call parsing with both stringified JSON and dict arguments."""
    tool_call_mock1 = SimpleNamespace(
        id="call_1",
        function=SimpleNamespace(name="read_file", arguments='{"path": "foo.py"}'),
    )
    tool_call_mock2 = SimpleNamespace(
        id="call_2",
        function=SimpleNamespace(name="list_dir", arguments={"path": "."}),
    )

    raw_response = _make_dummy_response(
        content=None,  # type: ignore[arg-type]
        finish_reason="tool_calls",
        tool_calls=[tool_call_mock1, tool_call_mock2],
    )
    mock_acompletion = AsyncMock(return_value=raw_response)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key")
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Run tools")])

    res = await adapter.complete(req)

    assert res.content == ""
    assert res.stop_reason == StopReason.TOOL_USE
    assert len(res.tool_calls) == 2
    assert res.tool_calls[0].id == "call_1"
    assert res.tool_calls[0].name == "read_file"
    assert res.tool_calls[0].arguments == {"path": "foo.py"}
    assert res.tool_calls[1].id == "call_2"
    assert res.tool_calls[1].arguments == {"path": "."}


@pytest.mark.parametrize(
    ("finish_reason", "expected_stop_reason"),
    [
        ("stop", StopReason.END_TURN),
        ("end_turn", StopReason.END_TURN),
        ("tool_calls", StopReason.TOOL_USE),
        ("function_call", StopReason.TOOL_USE),
        ("length", StopReason.MAX_TOKENS),
        ("content_filter", StopReason.CONTENT_FILTER),
        ("unrecognized_reason", StopReason.UNKNOWN),
        (None, StopReason.UNKNOWN),
    ],
)
async def test_litellm_adapter_finish_reason_mapping(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str | None,
    expected_stop_reason: StopReason,
) -> None:
    """Verify mapping from LiteLLM finish_reason string to StopReason enum."""
    raw = _make_dummy_response(finish_reason=finish_reason or "")
    mock_acompletion = AsyncMock(return_value=raw)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key")
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Test")])

    res = await adapter.complete(req)
    assert res.stop_reason == expected_stop_reason


async def test_litellm_adapter_maps_rate_limit_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RateLimitError is mapped to LLMRateLimitError with retry_after."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
    )
    exc.headers = {"retry-after": "12.5"}

    mock_acompletion = AsyncMock(side_effect=exc)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.model == "gpt-4o"
    assert exc_info.value.retry_after_seconds == 12.5
    assert "Rate limit reached" in str(exc_info.value)


async def test_litellm_adapter_maps_rate_limit_error_invalid_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify non-numeric retry-after headers safely default to None."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
    )
    exc.headers = {"retry-after": "not-a-number"}

    mock_acompletion = AsyncMock(side_effect=exc)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.retry_after_seconds is None


async def test_litellm_adapter_maps_rate_limit_error_missing_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify headers without retry-after key safely default to None."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
    )
    exc.headers = {"content-type": "application/json"}

    mock_acompletion = AsyncMock(side_effect=exc)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.retry_after_seconds is None


async def test_litellm_adapter_maps_rate_limit_error_no_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing headers attribute safely defaults to None."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
    )
    exc.headers = None

    mock_acompletion = AsyncMock(side_effect=exc)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.retry_after_seconds is None


@pytest.mark.parametrize(
    ("status_code", "expected_retryable"),
    [
        (408, True),
        (500, True),
        (502, True),
        (503, True),
        (504, True),
        (529, True),
        (400, False),
        (401, False),
        (403, False),
        (404, False),
        (422, False),
        (None, False),
        ("invalid_status", False),
    ],
)
async def test_litellm_adapter_maps_api_error(
    monkeypatch: pytest.MonkeyPatch,
    status_code: Any,
    expected_retryable: bool,
) -> None:
    """Verify APIError is mapped to LLMProviderError with status and retryability."""
    exc = APIError(
        status_code=status_code,
        message="API error occurred",
        llm_provider="openai",
        model="gpt-4o",
    )

    mock_acompletion = AsyncMock(side_effect=exc)
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMProviderError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.model == "gpt-4o"
    assert exc_info.value.is_retryable == expected_retryable
    if isinstance(status_code, int):
        assert exc_info.value.status_code == status_code
    else:
        assert exc_info.value.status_code is None


async def test_request_timeout_is_bounded_and_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    calls = 0

    async def complete(**kwargs: Any) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        assert kwargs["timeout"] == 0.01 and kwargs["num_retries"] == 0
        if calls == 1:
            await asyncio.Event().wait()
        return _make_dummy_response()

    monkeypatch.setattr(litellm, "acompletion", complete)
    adapter = LiteLLMAdapter(
        api_key="test",
        timeout_seconds=0.01,
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    result = await adapter.complete(
        LLMRequest(model="fake/test", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert result.content == "Test response" and calls == 2


async def test_request_timeout_exhausts_retry_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    async def hang(**kwargs: Any) -> None:
        await asyncio.Event().wait()

    complete = AsyncMock(side_effect=hang)
    monkeypatch.setattr(litellm, "acompletion", complete)
    adapter = LiteLLMAdapter(
        api_key="test",
        timeout_seconds=0.01,
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    with pytest.raises(LLMProviderError, match=r"timed out after 0\.01 seconds"):
        await adapter.complete(
            LLMRequest(model="fake/test", messages=[Message(role=Role.USER, content="Hi")])
        )
    assert complete.await_count == 2


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_invalid_request_timeout_is_rejected(timeout: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        LiteLLMAdapter(api_key="test", timeout_seconds=timeout)


@pytest.mark.parametrize("model", ["deepseek/deepseek-v4-flash", "deepseek/deepseek-flash"])
@pytest.mark.parametrize("enable_thinking", [False, True])
async def test_deepseek_flash_uses_content_mode(
    monkeypatch: pytest.MonkeyPatch, model: str, enable_thinking: bool
) -> None:
    complete = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", complete)
    await LiteLLMAdapter(api_key="test", enable_thinking=enable_thinking).complete(
        LLMRequest(model=model, messages=[Message(role=Role.USER, content="Hi")]),
    )
    assert complete.call_args.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}


async def test_nemotron_3_disables_thinking_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OSWALD_LLM_ENABLE_THINKING", raising=False)
    complete = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", complete)
    await LiteLLMAdapter(api_key="test").complete(
        LLMRequest(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            messages=[Message(role=Role.USER, content="Hi")],
        ),
    )
    assert complete.call_args.kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


@pytest.mark.parametrize("missing", ["usage", "prompt_tokens", "completion_tokens", "none"])
def test_usage_availability_distinguishes_missing_fields_from_reported_zero(missing: str) -> None:
    raw = _make_dummy_response(prompt_tokens=0, completion_tokens=0)
    if missing == "usage":
        del raw.usage
    elif missing != "none":
        delattr(raw.usage, missing)
    translated = LiteLLMAdapter._translate_response(raw, "fake", 0.1)
    assert translated.provider_metadata["usage_available"] is (missing == "none")
    assert translated.usage.prompt_tokens == 0 and translated.usage.completion_tokens == 0


async def test_request_pacing_includes_retries_and_concurrent_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from oswald.core.llm.adapters import litellm_adapter as adapter_module

    now = [0.0]
    starts: list[float] = []

    async def sleep(delay: float) -> None:
        now[0] += delay

    async def completion(**kwargs: Any) -> SimpleNamespace:
        starts.append(now[0])
        if len(starts) == 1:
            raise RateLimitError(message="Slow down", llm_provider="gemini", model="test")
        return _make_dummy_response()

    monkeypatch.setattr(adapter_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(
        adapter_module,
        "asyncio",
        SimpleNamespace(
            Lock=asyncio.Lock,
            timeout=asyncio.timeout,
            sleep=sleep,
        ),
    )
    monkeypatch.setattr(litellm, "acompletion", completion)
    adapter = LiteLLMAdapter(
        api_key="test",
        min_request_interval_seconds=13,
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    request = LLMRequest(model="fake/test", messages=[Message(role=Role.USER, content="Hi")])
    results = await asyncio.gather(adapter.complete(request), adapter.complete(request))
    assert all(result.content == "Test response" for result in results)
    assert starts == [0, 13, 26]


async def test_service_unavailable_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.exceptions import ServiceUnavailableError

    completion = AsyncMock(
        side_effect=[
            ServiceUnavailableError(message="High demand", llm_provider="gemini", model="test"),
            _make_dummy_response(),
        ]
    )
    monkeypatch.setattr(litellm, "acompletion", completion)
    adapter = LiteLLMAdapter(
        api_key="test",
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    result = await adapter.complete(
        LLMRequest(model="fake/test", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert result.content == "Test response"
    assert completion.await_count == 2


@pytest.mark.parametrize("interval", [-1, float("inf"), float("nan")])
def test_invalid_request_interval_is_rejected(interval: float) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        LiteLLMAdapter(api_key="test", min_request_interval_seconds=interval)


def test_default_timeout_is_90_seconds() -> None:
    adapter = LiteLLMAdapter(api_key="test")
    assert adapter._timeout_seconds == 90


@pytest.mark.parametrize(
    ("raw_args", "tc_id", "tc_name", "match"),
    [
        ('{"file_path": "app.py"', "call_1", "read_file_range", "Malformed JSON arguments"),
        ("[1, 2, 3]", "call_2", "read_file_range", "expected JSON object"),
        ("{}", "", "read_file_range", "missing tool call id"),
        ("{}", "call_3", "", "missing function name"),
    ],
)
def test_translate_response_guards_malformed_tool_calls(
    raw_args: str, tc_id: str, tc_name: str, match: str
) -> None:
    tc = SimpleNamespace(
        id=tc_id,
        function=SimpleNamespace(name=tc_name, arguments=raw_args),
    )
    raw = _make_dummy_response(finish_reason="tool_calls", tool_calls=[tc])
    with pytest.raises(LLMProviderError, match=match) as exc_info:
        LiteLLMAdapter._translate_response(raw, "fake/model", 0.1)
    assert exc_info.value.is_retryable is True


def test_translate_response_treats_empty_string_args_as_empty_dict() -> None:
    tc = SimpleNamespace(
        id="call_empty",
        function=SimpleNamespace(name="check_declared_imports", arguments="   "),
    )
    raw = _make_dummy_response(finish_reason="tool_calls", tool_calls=[tc])
    resp = LiteLLMAdapter._translate_response(raw, "fake/model", 0.1)
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].arguments == {}


async def test_malformed_tool_call_json_is_retried_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_tc = SimpleNamespace(
        id="call_bad",
        function=SimpleNamespace(name="read_file_range", arguments='{"file_path": '),
    )
    good_tc = SimpleNamespace(
        id="call_good",
        function=SimpleNamespace(name="read_file_range", arguments='{"file_path": "app.py"}'),
    )
    complete = AsyncMock(
        side_effect=[
            _make_dummy_response(finish_reason="tool_calls", tool_calls=[bad_tc]),
            _make_dummy_response(finish_reason="tool_calls", tool_calls=[good_tc]),
        ]
    )
    monkeypatch.setattr(litellm, "acompletion", complete)
    adapter = LiteLLMAdapter(
        api_key="test",
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    resp = await adapter.complete(
        LLMRequest(model="fake/test", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert complete.await_count == 2
    assert resp.tool_calls[0].arguments == {"file_path": "app.py"}


def test_build_kwargs_applies_prompt_caching_blocks() -> None:
    adapter = LiteLLMAdapter(api_key="test", enable_prompt_caching=True)
    req = LLMRequest(
        model="anthropic/claude-3-5-sonnet",
        messages=[
            Message(role=Role.SYSTEM, content="You are an agent."),
            Message(role=Role.USER, content="Do work.", cache_control="ephemeral"),
        ],
    )
    kwargs = adapter._build_litellm_kwargs(req)
    assert kwargs["messages"][0]["content"] == [
        {"type": "text", "text": "You are an agent.", "cache_control": {"type": "ephemeral"}}
    ]
    assert kwargs["messages"][1]["content"] == [
        {"type": "text", "text": "Do work.", "cache_control": {"type": "ephemeral"}}
    ]


async def test_litellm_adapter_streams_text_and_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_stream() -> Any:
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(content="Hello ", tool_calls=None), finish_reason=None
                )
            ],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content="world",
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id="call_1",
                                function=SimpleNamespace(name="list_files", arguments='{"dir'),
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ],
            usage=None,
        )
        yield SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(
                        content=None,
                        tool_calls=[
                            SimpleNamespace(
                                index=0,
                                id=None,
                                function=SimpleNamespace(name=None, arguments='ectory": "."}'),
                            )
                        ],
                    ),
                    finish_reason="tool_calls",
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=20,
                completion_tokens=10,
                total_tokens=30,
                cache_read_input_tokens=12,
            ),
        )

    mock_acompletion = AsyncMock(return_value=fake_stream())
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="test", retry_config=RetryConfig(max_retries=0))
    resp = await adapter.complete(
        LLMRequest(
            model="gpt-4o",
            messages=[Message(role=Role.USER, content="Hi")],
            stream=True,
        )
    )
    assert isinstance(resp.provider_metadata["first_token_seconds"], float)
    assert resp.content == "Hello world"
    assert resp.stop_reason == StopReason.TOOL_USE
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_1"
    assert resp.tool_calls[0].name == "list_files"
    assert resp.tool_calls[0].arguments == {"directory": "."}
    assert resp.usage.cached_tokens == 12
    assert resp.provider_metadata["streamed"] is True


async def test_per_profile_transport_defaults_apply_per_request_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from oswald.core.llm.adapters import litellm_adapter as adapter_module

    now = [0.0]
    recorded: list[tuple[str, float, float]] = []

    async def sleep(delay: float) -> None:
        now[0] += delay

    async def completion(**kwargs: Any) -> SimpleNamespace:
        recorded.append((kwargs["model"], kwargs["timeout"], now[0]))
        return _make_dummy_response()

    monkeypatch.setattr(adapter_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(
        adapter_module,
        "asyncio",
        SimpleNamespace(Lock=asyncio.Lock, timeout=asyncio.timeout, sleep=sleep),
    )
    monkeypatch.setattr(litellm, "acompletion", completion)

    adapter = LiteLLMAdapter(
        api_key="test",
        timeout_seconds=120.0,
        min_request_interval_seconds=0.0,
        use_profile_timeout=True,
        use_profile_interval=True,
        retry_config=RetryConfig(max_retries=0),
    )

    await adapter.complete(
        LLMRequest(model="gemini/gemini-2.0-flash", messages=[Message(role=Role.USER, content="1")])
    )
    await adapter.complete(
        LLMRequest(model="nvidia/nemotron-3-ultra", messages=[Message(role=Role.USER, content="2")])
    )
    await adapter.complete(
        LLMRequest(model="nvidia/nemotron-3-ultra", messages=[Message(role=Role.USER, content="3")])
    )
    await adapter.complete(
        LLMRequest(model="groq/llama-3.3-70b", messages=[Message(role=Role.USER, content="4")])
    )
    await adapter.complete(
        LLMRequest(model="groq/llama-3.3-70b", messages=[Message(role=Role.USER, content="5")])
    )

    assert recorded == [
        ("gemini/gemini-2.0-flash", 120.0, 0.0),
        ("nvidia/nemotron-3-ultra", 180.0, 0.0),
        ("nvidia/nemotron-3-ultra", 180.0, 2.0),
        ("groq/llama-3.3-70b", 120.0, 2.0),
        ("groq/llama-3.3-70b", 120.0, 5.0),
    ]


async def test_litellm_adapter_clamps_fixed_temperature_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SubQ Savant and OpenAI reasoning prefixes force temperature=1.0 while standard models keep requested."""
    mock_acompletion = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(api_key="test", retry_config=RetryConfig(max_retries=0))

    for model, requested, expected in [
        ("openai/subq-savant-latest", 0.0, 1.0),
        ("openai/subq-savant-1.4", 0.2, 1.0),
        ("o3-mini", 0.0, 1.0),
        ("gpt-4o", 0.2, 0.2),
    ]:
        await adapter.complete(
            LLMRequest(
                model=model,
                messages=[Message(role=Role.USER, content="Hi")],
                temperature=requested,
            )
        )
        assert mock_acompletion.call_args.kwargs["temperature"] == expected


async def test_litellm_adapter_retries_on_400_temperature_error_and_caches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 400 BadRequestError rejecting temperature triggers a 1.0 retry and caches per model."""
    calls: list[float] = []

    async def fake_acompletion(**kwargs: Any) -> SimpleNamespace:
        calls.append(kwargs["temperature"])
        if kwargs["temperature"] != 1.0:
            raise APIError(
                message="Unsupported value: 'temperature' must be 1.",
                llm_provider="openai",
                model=kwargs["model"],
                status_code=400,
            )
        return _make_dummy_response("recovered")

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)

    adapter = LiteLLMAdapter(api_key="test", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(
        model="openai/custom-reasoning-model",
        messages=[Message(role=Role.USER, content="Hi")],
        temperature=0.2,
    )

    resp1 = await adapter.complete(req)
    assert resp1.content == "recovered"
    assert calls == [0.2, 1.0]

    resp2 = await adapter.complete(req)
    assert resp2.content == "recovered"
    assert calls == [0.2, 1.0, 1.0]


async def test_litellm_adapter_per_model_and_scoped_endpoints_and_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify per-model endpoints, scoped clients, and secret redaction on errors."""
    mock_acompletion = AsyncMock(return_value=_make_dummy_response())
    monkeypatch.setattr(litellm, "acompletion", mock_acompletion)

    adapter = LiteLLMAdapter(
        api_key="your-llm-provider-key-here",
        api_base=None,
        model_endpoints={
            "openai/gpt-4o": ModelEndpoint(
                api_key="sk-gpt4o-secret",
                api_base="https://openai-proxy.local/v1",
            ),
            "ollama/qwen3.5:9b": ModelEndpoint(
                api_key=None,
                api_base="http://localhost:11434",
            ),
        },
        retry_config=RetryConfig(max_retries=0),
    )

    await adapter.complete(
        LLMRequest(model="openai/gpt-4o", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert mock_acompletion.call_args.kwargs["api_key"] == "sk-gpt4o-secret"
    assert mock_acompletion.call_args.kwargs["api_base"] == "https://openai-proxy.local/v1"

    await adapter.complete(
        LLMRequest(model="ollama/qwen3.5:9b", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert "api_key" not in mock_acompletion.call_args.kwargs
    assert mock_acompletion.call_args.kwargs["api_base"] == "http://localhost:11434"

    scoped = adapter.for_endpoint(
        ModelEndpoint(api_key="sk-scoped-secret", api_base="https://scoped.local/v1")
    )
    await scoped.complete(
        LLMRequest(model="openai/gpt-4o", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert mock_acompletion.call_args.kwargs["api_key"] == "sk-scoped-secret"
    assert mock_acompletion.call_args.kwargs["api_base"] == "https://scoped.local/v1"

    async def failing_acompletion(**kwargs: Any) -> SimpleNamespace:
        raise APIError(
            message="Auth failed for key sk-scoped-secret",
            llm_provider="openai",
            model=kwargs["model"],
            status_code=401,
        )

    monkeypatch.setattr(litellm, "acompletion", failing_acompletion)
    with pytest.raises(LLMProviderError) as exc_info:
        await scoped.complete(
            LLMRequest(model="openai/gpt-4o", messages=[Message(role=Role.USER, content="Hi")])
        )
    assert "sk-scoped-secret" not in str(exc_info.value)
    assert "[REDACTED]" in str(exc_info.value)
    assert (
        redact_secrets("leak sk-a and sk-b", ["sk-a", "sk-b"]) == "leak [REDACTED] and [REDACTED]"
    )


@pytest.mark.parametrize(
    ("header_name", "header_value", "expected"),
    [
        ("Retry-After", "7.5", 7.5),
        ("RETRY-AFTER", "3", 3.0),
        ("retry-after", "0", 0.0),
        ("Retry-After", "-1", None),
        ("Retry-After", "nan", None),
        ("Retry-After", "inf", None),
    ],
)
async def test_litellm_adapter_parses_retry_after_case_insensitively(
    monkeypatch: pytest.MonkeyPatch,
    header_name: str,
    header_value: str,
    expected: float | None,
) -> None:
    """Verify RateLimitError extracts Retry-After case-insensitively and ignores invalid numbers."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
        headers={header_name: header_value},
    )
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(side_effect=exc))

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.retry_after_seconds == expected


async def test_litellm_adapter_parses_retry_after_from_response_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify RateLimitError falls back to case-insensitive non-dict response.headers."""
    exc = RateLimitError(
        message="Rate limit reached",
        llm_provider="openai",
        model="gpt-4o",
    )
    exc.headers = None
    exc.response = SimpleNamespace(headers=MappingProxyType({"Retry-After": "4.25"}))  # type: ignore[assignment]
    monkeypatch.setattr(litellm, "acompletion", AsyncMock(side_effect=exc))

    adapter = LiteLLMAdapter(api_key="sk-key", retry_config=RetryConfig(max_retries=0))
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hello")])

    with pytest.raises(LLMRateLimitError) as exc_info:
        await adapter.complete(req)

    assert exc_info.value.retry_after_seconds == 4.25


def _make_transient_error(exc_cls: Any) -> Exception:
    exc = exc_cls(message="Connection reset", llm_provider="openai", model="gpt-4o")
    exc.status_code = None
    assert isinstance(exc, Exception)
    return exc


@pytest.mark.parametrize(
    "exc_cls",
    [APIConnectionError, ServiceUnavailableError],
)
async def test_transient_transport_error_with_none_status_is_retried_and_exhausted(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: Any,
) -> None:
    """APIConnectionError and ServiceUnavailableError with status_code=None retry up to max_retries."""
    recovering = AsyncMock(
        side_effect=[
            _make_transient_error(exc_cls),
            _make_transient_error(exc_cls),
            _make_dummy_response("recovered"),
        ]
    )
    monkeypatch.setattr(litellm, "acompletion", recovering)
    adapter = LiteLLMAdapter(
        api_key="sk-key",
        retry_config=RetryConfig(max_retries=2, base_delay_seconds=0, jitter_factor=0),
    )
    req = LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hi")])

    resp = await adapter.complete(req)
    assert resp.content == "recovered"
    assert recovering.await_count == 3

    exhausting = AsyncMock(side_effect=[_make_transient_error(exc_cls) for _ in range(3)])
    monkeypatch.setattr(litellm, "acompletion", exhausting)
    with pytest.raises(LLMProviderError) as exc_info:
        await adapter.complete(req)
    assert exc_info.value.is_retryable is True
    assert exc_info.value.status_code is None
    assert exhausting.await_count == 3


@pytest.mark.parametrize(
    "exc_cls",
    [APIConnectionError, ServiceUnavailableError],
)
async def test_transient_stream_drop_with_none_status_is_retried(
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: Any,
) -> None:
    """Mid-stream APIConnectionError/ServiceUnavailableError with status_code=None retries cleanly."""
    attempts = 0

    async def broken_stream() -> Any:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="part"), finish_reason=None)],
            usage=None,
        )
        raise _make_transient_error(exc_cls)

    async def ok_stream() -> Any:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="done"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=5, completion_tokens=2, total_tokens=7),
        )

    async def fake_acompletion(**_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        return broken_stream() if attempts == 1 else ok_stream()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    adapter = LiteLLMAdapter(
        api_key="sk-key",
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    resp = await adapter.complete(
        LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hi")], stream=True)
    )
    assert resp.content == "done"
    assert attempts == 2


@pytest.mark.parametrize("status_code", [408, 504])
async def test_timeout_status_codes_are_retried(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """APIError with status 408 or 504 is retried up to RetryConfig.max_retries."""
    err = APIError(
        status_code=status_code,
        message="Timeout",
        llm_provider="openai",
        model="gpt-4o",
    )
    completion = AsyncMock(side_effect=[err, _make_dummy_response("after-timeout")])
    monkeypatch.setattr(litellm, "acompletion", completion)
    adapter = LiteLLMAdapter(
        api_key="sk-key",
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    resp = await adapter.complete(
        LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hi")])
    )
    assert resp.content == "after-timeout"
    assert completion.await_count == 2


@pytest.mark.parametrize("status_code", [400, 401, 403, 404])
async def test_permanent_4xx_errors_do_not_retry(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    """Non-transient 4xx errors fail immediately without consuming retry attempts."""
    err = APIError(
        status_code=status_code,
        message="Client error",
        llm_provider="openai",
        model="gpt-4o",
    )
    completion = AsyncMock(side_effect=err)
    monkeypatch.setattr(litellm, "acompletion", completion)
    adapter = LiteLLMAdapter(
        api_key="sk-key",
        retry_config=RetryConfig(max_retries=3, base_delay_seconds=0, jitter_factor=0),
    )
    with pytest.raises(LLMProviderError) as exc_info:
        await adapter.complete(
            LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hi")])
        )
    assert exc_info.value.is_retryable is False
    assert exc_info.value.status_code == status_code
    assert completion.await_count == 1


async def test_midstream_429_fallback_maps_to_rate_limit_and_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MidStreamFallbackError wrapping a 429 extracts Retry-After and retries via LLMRateLimitError."""
    sleep_calls: list[float] = []

    async def fake_sleep(duration: float) -> None:
        sleep_calls.append(duration)

    monkeypatch.setattr("asyncio.sleep", fake_sleep)

    orig = RateLimitError(
        message="Mid-stream 429",
        llm_provider="openai",
        model="gpt-4o",
        headers={"Retry-After": "1.5"},
    )
    fallback = MidStreamFallbackError(
        message="Mid-stream 429",
        model="gpt-4o",
        llm_provider="openai",
        original_exception=orig,
    )
    attempts = 0

    async def broken_stream() -> Any:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="part"), finish_reason=None)],
            usage=None,
        )
        raise fallback

    async def ok_stream() -> Any:
        yield SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=3, completion_tokens=1, total_tokens=4),
        )

    async def fake_acompletion(**_kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        return broken_stream() if attempts == 1 else ok_stream()

    monkeypatch.setattr(litellm, "acompletion", fake_acompletion)
    adapter = LiteLLMAdapter(
        api_key="sk-key",
        retry_config=RetryConfig(max_retries=1, base_delay_seconds=0, jitter_factor=0),
    )
    resp = await adapter.complete(
        LLMRequest(model="gpt-4o", messages=[Message(role=Role.USER, content="Hi")], stream=True)
    )
    assert resp.content == "ok"
    assert attempts == 2
    assert sleep_calls == [1.5]


@pytest.mark.parametrize(
    "model_id", ["Vendor/Mixed:free", "anthropic/example", "openai/example", "plain"]
)
async def test_gateway_preserves_wire_model_id(
    model_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import httpx

    sent = []

    async def capture(
        self: httpx.AsyncClient, request: httpx.Request, **kwargs: Any
    ) -> httpx.Response:
        sent.append(
            (
                str(request.url),
                request.headers["authorization"],
                json.loads(request.content)["model"],
            )
        )
        return httpx.Response(
            200,
            request=request,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 1,
                "model": model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", capture)
    client = LiteLLMAdapter(
        api_base="https://gateway.invalid/v1",
        api_key="gateway-key",
        provider_api_keys={"OPENAI_API_KEY": "direct-key"},
        retry_config=RetryConfig(max_retries=0),
    )
    request = LLMRequest(
        model=f"gateway/{model_id}", messages=[Message(role=Role.USER, content="ping")]
    )
    await client.complete(request)
    assert sent == [("https://gateway.invalid/v1/chat/completions", "Bearer gateway-key", model_id)]


def test_gateway_endpoint_requires_its_own_credentials() -> None:
    client = LiteLLMAdapter(
        api_base="https://gateway.invalid/v1", api_key="gateway-key", gateway_provider="custom"
    )
    request = LLMRequest(
        model="gateway/Org/Model", messages=[Message(role=Role.USER, content="ping")]
    )
    with pytest.raises(LLMProviderError, match="Gateway URL and API key"):
        client._build_litellm_kwargs(
            request, endpoint_override=ModelEndpoint(api_base="https://other.invalid")
        )
    kwargs = client._build_litellm_kwargs(
        request,
        endpoint_override=ModelEndpoint(api_base="https://other.invalid", api_key="other-key"),
    )
    assert kwargs["model"] == "custom/Org/Model"
    assert kwargs["api_base"] == "https://other.invalid"
    assert kwargs["api_key"] == "other-key"
