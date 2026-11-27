import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from karasu_scout.domain.models import ToolExecutionResult

TArgs = TypeVar("TArgs", bound=BaseModel)


@dataclass(frozen=True, slots=True)
class _RegisteredTool:
    name: str
    description: str
    args_schema: type[BaseModel]
    handler: Callable[[Any], Any]
    requires_approval: bool = False


def _serialize_output(result: Any) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, BaseModel):
        return result.model_dump_json()
    return json.dumps(result, default=str)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, _RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        args_schema: type[TArgs],
        handler: Callable[[TArgs], Any],
        requires_approval: bool = False,
    ) -> None:
        self._tools[name] = _RegisteredTool(
            name=name,
            description=description,
            args_schema=args_schema,
            handler=handler,
            requires_approval=requires_approval,
        )

    def requires_approval(self, name: str) -> bool:
        tool = self._tools.get(name)
        return tool.requires_approval if tool is not None else False

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.args_schema.model_json_schema(),
                },
            }
            for tool in self._tools.values()
        ]

    def dispatch(
        self,
        name: str,
        raw_arguments: dict[str, Any],
        tool_call_id: str = "",
    ) -> ToolExecutionResult:
        tool = self._tools.get(name)
        if tool is None:
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=name,
                output=f"Unknown tool: '{name}'.",
                is_error=True,
            )

        try:
            validated_args = tool.args_schema.model_validate(raw_arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=name,
                output=f"Invalid arguments for '{name}': {exc}",
                is_error=True,
            )

        try:
            result = tool.handler(validated_args)
        except Exception as exc:
            return ToolExecutionResult(
                tool_call_id=tool_call_id,
                name=name,
                output=f"Tool '{name}' failed: {exc}",
                is_error=True,
            )

        return ToolExecutionResult(
            tool_call_id=tool_call_id,
            name=name,
            output=_serialize_output(result),
            is_error=False,
        )
