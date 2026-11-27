from types import SimpleNamespace
from typing import Any, cast

from openai import OpenAI

from karasu_scout.adapters.openai_client import OpenAILLMClient


class _FakeCompletions:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.last_kwargs: dict[str, Any] = {}

    def create(self, **kwargs: Any) -> Any:
        self.last_kwargs = kwargs
        return self._response


class _FakeOpenAIClient:
    def __init__(self, response: Any) -> None:
        self.completions = _FakeCompletions(response)
        self.chat = SimpleNamespace(completions=self.completions)


def test_openai_client_parses_text_reply() -> None:
    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Talhão T-01 verificado.",
                    tool_calls=[],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=120, completion_tokens=18),
    )
    fake_sdk = _FakeOpenAIClient(fake_response)
    client = OpenAILLMClient(model="gpt-4o-mini", client=cast(OpenAI, fake_sdk))

    result = client.complete(
        messages=[{"role": "user", "content": "Status T-01?"}],
        tools=[],
    )

    assert result.content == "Talhão T-01 verificado."
    assert result.tool_calls == []
    assert result.prompt_tokens == 120
    assert result.completion_tokens == 18
    assert "tools" not in fake_sdk.completions.last_kwargs


def test_openai_client_parses_tool_calls() -> None:
    fake_tc = SimpleNamespace(
        id="call_abc",
        type="function",
        function=SimpleNamespace(
            name="get_plot_scouting_history",
            arguments='{"plot_id": "T-01"}',
        ),
    )
    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[fake_tc]))
        ],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=25),
    )
    fake_sdk = _FakeOpenAIClient(fake_response)
    client = OpenAILLMClient(model="gpt-4o-mini", client=cast(OpenAI, fake_sdk))

    tools = [{"type": "function", "function": {"name": "get_plot_scouting_history"}}]
    result = client.complete(
        messages=[{"role": "user", "content": "Check T-01"}],
        tools=tools,
    )

    assert result.content is None
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc"
    assert result.tool_calls[0].name == "get_plot_scouting_history"
    assert result.tool_calls[0].arguments == {"plot_id": "T-01"}
    assert fake_sdk.completions.last_kwargs["tools"] == tools


def test_openai_client_handles_argument_edge_cases_and_non_function_calls() -> None:
    non_fn_tc = SimpleNamespace(id="custom_1", type="custom")
    empty_args_tc = SimpleNamespace(
        id="tc_empty",
        type="function",
        function=SimpleNamespace(name="ping", arguments="   "),
    )
    bad_json_tc = SimpleNamespace(
        id="tc_bad",
        type="function",
        function=SimpleNamespace(name="ping", arguments="{not-json"),
    )
    list_json_tc = SimpleNamespace(
        id="tc_list",
        type="function",
        function=SimpleNamespace(name="ping", arguments="[1, 2]"),
    )
    fake_response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[non_fn_tc, empty_args_tc, bad_json_tc, list_json_tc],
                )
            )
        ],
        usage=None,
    )
    client = OpenAILLMClient(
        model="gpt-4o-mini",
        client=cast(OpenAI, _FakeOpenAIClient(fake_response)),
    )

    result = client.complete(messages=[{"role": "user", "content": "hi"}], tools=[])

    assert [tc.id for tc in result.tool_calls] == ["tc_empty", "tc_bad", "tc_list"]
    assert result.tool_calls[0].arguments == {}
    assert result.tool_calls[1].arguments == {"_raw": "{not-json"}
    assert result.tool_calls[2].arguments == {"_value": [1, 2]}
    assert result.prompt_tokens == 0
    assert result.completion_tokens == 0


def test_openai_client_default_sdk_initialization() -> None:
    client = OpenAILLMClient(
        model="gpt-4o-mini",
        api_key="test-key",
        base_url="https://example.invalid/v1",
    )
    assert client.model == "gpt-4o-mini"
