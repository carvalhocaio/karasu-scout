import json
from collections.abc import Callable
from typing import Any

from karasu_scout.domain.models import TraceEvent, TraceEventKind
from karasu_scout.engine.registry import ToolRegistry
from karasu_scout.ports.approval import ApprovalHandler
from karasu_scout.ports.llm import LLMClient


class AgentHarness:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        system_prompt: str = "",
        max_steps: int = 8,
        on_trace: Callable[[TraceEvent], None] | None = None,
        approval_handler: ApprovalHandler | None = None,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.on_trace = on_trace
        self.approval_handler = approval_handler
        self.messages: list[dict[str, Any]] = (
            [{"role": "system", "content": system_prompt}] if system_prompt else []
        )

    def _emit(
        self,
        step: int,
        kind: TraceEventKind,
        summary: str,
        payload: dict[str, Any] | None = None,
    ) -> None:
        if self.on_trace is not None:
            self.on_trace(
                TraceEvent(
                    step=step,
                    kind=kind,
                    summary=summary,
                    payload=payload or {},
                )
            )

    def run_turn(self, user_message: str) -> str:
        self.messages.append({"role": "user", "content": user_message})
        self._emit(
            step=0,
            kind=TraceEventKind.USER_INPUT,
            summary="Received user message",
            payload={"content": user_message},
        )

        tools = self.registry.schemas()

        for step in range(1, self.max_steps + 1):
            self._emit(
                step=step,
                kind=TraceEventKind.LLM_REQUEST,
                summary=f"Requesting model completion (step {step})",
                payload={"message_count": len(self.messages)},
            )
            response = self.llm.complete(self.messages, tools)

            if response.tool_calls:
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments),
                                },
                            }
                            for tc in response.tool_calls
                        ],
                    }
                )

                for tc in response.tool_calls:
                    self._emit(
                        step=step,
                        kind=TraceEventKind.LLM_TOOL_CALL,
                        summary=f"Model requested tool '{tc.name}'",
                        payload={"tool_call_id": tc.id, "arguments": tc.arguments},
                    )
                    if self.registry.requires_approval(tc.name):
                        self._emit(
                            step=step,
                            kind=TraceEventKind.TOOL_APPROVAL_REQUESTED,
                            summary=f"Approval requested for '{tc.name}'",
                            payload={
                                "tool_call_id": tc.id,
                                "tool_name": tc.name,
                                "arguments": tc.arguments,
                            },
                        )
                        approved = (
                            self.approval_handler is not None
                            and self.approval_handler.request_approval(
                                tc.name,
                                tc.arguments,
                            )
                        )
                        if not approved:
                            self._emit(
                                step=step,
                                kind=TraceEventKind.TOOL_APPROVAL_DENIED,
                                summary=f"Operator denied '{tc.name}'",
                                payload={
                                    "tool_call_id": tc.id,
                                    "tool_name": tc.name,
                                },
                            )
                            rejection = json.dumps(
                                {
                                    "status": "REJECTED_BY_OPERATOR",
                                    "reason": (
                                        "Field operator declined execution "
                                        "of this action."
                                    ),
                                }
                            )
                            self.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": rejection,
                                }
                            )
                            continue

                    result = self.registry.dispatch(
                        tc.name,
                        tc.arguments,
                        tool_call_id=tc.id,
                    )
                    status_label = "errored" if result.is_error else "executed"
                    self._emit(
                        step=step,
                        kind=(
                            TraceEventKind.TOOL_ERROR
                            if result.is_error
                            else TraceEventKind.TOOL_EXECUTED
                        ),
                        summary=f"Tool '{tc.name}' {status_label}",
                        payload={
                            "tool_call_id": tc.id,
                            "output": result.output,
                            "is_error": result.is_error,
                        },
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result.output,
                        }
                    )
                continue

            reply = response.content or ""
            self.messages.append({"role": "assistant", "content": reply})
            self._emit(
                step=step,
                kind=TraceEventKind.LLM_TEXT_REPLY,
                summary="Model returned final text reply",
                payload={
                    "prompt_tokens": response.prompt_tokens,
                    "completion_tokens": response.completion_tokens,
                },
            )
            return reply

        self._emit(
            step=self.max_steps,
            kind=TraceEventKind.MAX_STEPS_EXCEEDED,
            summary=f"Exceeded max_steps ({self.max_steps})",
        )
        return (
            f"Agent stopped: exceeded max_steps ({self.max_steps}) "
            "without a final response."
        )
