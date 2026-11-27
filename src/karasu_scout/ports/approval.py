from typing import Any, Protocol


class ApprovalHandler(Protocol):
    def request_approval(
        self,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> bool: ...
