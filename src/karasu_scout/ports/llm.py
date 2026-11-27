from typing import Any, Protocol

from karasu_scout.domain.models import ModelTurnResponse


class LLMClient(Protocol):
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurnResponse: ...
