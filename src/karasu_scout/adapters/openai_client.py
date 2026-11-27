import json
import os
from typing import Any, cast

from dotenv import load_dotenv
from openai import OpenAI

from karasu_scout.domain.models import ModelTurnResponse, ToolCallRequest


def _parse_arguments(raw_arguments: str) -> dict[str, Any]:
    if not raw_arguments.strip():
        return {}
    try:
        parsed = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return {"_raw": raw_arguments}
    if isinstance(parsed, dict):
        return cast(dict[str, Any], parsed)
    return {"_value": parsed}


class OpenAILLMClient:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        client: OpenAI | None = None,
    ) -> None:
        load_dotenv()
        self.model = model or os.getenv("KARASU_MODEL", "gpt-4o-mini")
        if client is not None:
            self._client = client
        else:
            resolved_key = api_key or os.getenv("OPENAI_API_KEY")
            resolved_base_url = base_url or os.getenv("OPENAI_BASE_URL")
            self._client = OpenAI(
                api_key=resolved_key,
                base_url=resolved_base_url,
            )

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurnResponse:
        if tools:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=cast(Any, messages),
                tools=cast(Any, tools),
            )
        else:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=cast(Any, messages),
            )
        message = response.choices[0].message

        tool_calls: list[ToolCallRequest] = []
        for tc in message.tool_calls or []:
            if tc.type != "function":
                continue
            tool_calls.append(
                ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=_parse_arguments(tc.function.arguments),
                )
            )

        usage = response.usage
        return ModelTurnResponse(
            content=message.content,
            tool_calls=tool_calls,
            prompt_tokens=usage.prompt_tokens if usage is not None else 0,
            completion_tokens=usage.completion_tokens if usage is not None else 0,
        )
