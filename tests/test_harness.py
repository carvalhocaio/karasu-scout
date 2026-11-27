import copy
from typing import Any

from pydantic import BaseModel

from karasu_scout.domain.models import (
    ModelTurnResponse,
    ToolCallRequest,
    TraceEvent,
    TraceEventKind,
)
from karasu_scout.engine.harness import AgentHarness
from karasu_scout.engine.registry import ToolRegistry


class FakeLLMClient:
    def __init__(self, responses: list[ModelTurnResponse]) -> None:
        self._responses = list(responses)
        self.recorded_messages: list[list[dict[str, Any]]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurnResponse:
        del tools
        self.recorded_messages.append(copy.deepcopy(messages))
        return self._responses.pop(0)


class _PlotArgs(BaseModel):
    plot_id: str


class _ThresholdArgs(BaseModel):
    incidence_pct: float


def test_direct_answer_and_short_term_memory_retention() -> None:
    llm = FakeLLMClient(
        [
            ModelTurnResponse(content="Plot T-04 is currently at B1_SQUARING."),
            ModelTurnResponse(content="Yes, T-04 needs scouting for boll weevil."),
        ]
    )
    harness = AgentHarness(
        llm=llm,
        registry=ToolRegistry(),
        system_prompt="You are an agronomic scout.",
    )

    first = harness.run_turn("What stage is Plot T-04?")
    second = harness.run_turn("Should we scout it?")

    assert first == "Plot T-04 is currently at B1_SQUARING."
    assert second == "Yes, T-04 needs scouting for boll weevil."
    assert [m["role"] for m in llm.recorded_messages[1]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


def test_multi_step_tool_chaining_and_trace_sequence() -> None:
    registry = ToolRegistry()
    registry.register(
        name="get_plot_pest_report",
        description="Get latest pest report for a plot.",
        args_schema=_PlotArgs,
        handler=lambda args: f'{{"plot_id": "{args.plot_id}", "incidence_pct": 6.2}}',
    )
    registry.register(
        name="check_threshold",
        description="Check if incidence triggers control.",
        args_schema=_ThresholdArgs,
        handler=lambda args: (
            "ACTION_REQUIRED" if args.incidence_pct >= 5.0 else "MONITOR"
        ),
    )

    llm = FakeLLMClient(
        [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_1",
                        name="get_plot_pest_report",
                        arguments={"plot_id": "T-04"},
                    )
                ]
            ),
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_2",
                        name="check_threshold",
                        arguments={"incidence_pct": 6.2},
                    )
                ]
            ),
            ModelTurnResponse(
                content="Plot T-04 is at 6.2% incidence: ACTION_REQUIRED."
            ),
        ]
    )

    traces: list[TraceEvent] = []
    harness = AgentHarness(llm=llm, registry=registry, on_trace=traces.append)

    reply = harness.run_turn("Evaluate Plot T-04.")

    assert reply == "Plot T-04 is at 6.2% incidence: ACTION_REQUIRED."
    assert [event.kind for event in traces] == [
        TraceEventKind.USER_INPUT,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TOOL_CALL,
        TraceEventKind.TOOL_EXECUTED,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TOOL_CALL,
        TraceEventKind.TOOL_EXECUTED,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TEXT_REPLY,
    ]


def test_tool_failure_recovery() -> None:
    registry = ToolRegistry()
    registry.register(
        name="get_plot_pest_report",
        description="Get latest pest report for a plot.",
        args_schema=_PlotArgs,
        handler=lambda args: f"Report for {args.plot_id}: 2.0%",
    )

    llm = FakeLLMClient(
        [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_bad",
                        name="nonexistent_tool",
                        arguments={},
                    )
                ]
            ),
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_good",
                        name="get_plot_pest_report",
                        arguments={"plot_id": "T-01"},
                    )
                ]
            ),
            ModelTurnResponse(content="Recovered: T-01 is at 2.0%."),
        ]
    )

    traces: list[TraceEvent] = []
    harness = AgentHarness(llm=llm, registry=registry, on_trace=traces.append)

    reply = harness.run_turn("Check T-01.")

    assert reply == "Recovered: T-01 is at 2.0%."
    assert any(event.kind is TraceEventKind.TOOL_ERROR for event in traces)
    second_call_messages = llm.recorded_messages[1]
    assert second_call_messages[-1]["role"] == "tool"
    assert "Unknown tool" in second_call_messages[-1]["content"]


def test_max_steps_circuit_breaker() -> None:
    registry = ToolRegistry()
    registry.register(
        name="ping",
        description="Ping.",
        args_schema=_PlotArgs,
        handler=lambda args: f"pong {args.plot_id}",
    )

    infinite_tool_turn = ModelTurnResponse(
        tool_calls=[
            ToolCallRequest(id="tc_loop", name="ping", arguments={"plot_id": "T-01"})
        ]
    )
    llm = FakeLLMClient([infinite_tool_turn, infinite_tool_turn])
    traces: list[TraceEvent] = []
    harness = AgentHarness(
        llm=llm,
        registry=registry,
        max_steps=2,
        on_trace=traces.append,
    )

    reply = harness.run_turn("Loop forever.")

    assert "max_steps" in reply
    assert traces[-1].kind is TraceEventKind.MAX_STEPS_EXCEEDED


class _StubApprovalHandler:
    def __init__(self, approved: bool) -> None:
        self.approved = approved
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def request_approval(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        self.calls.append((tool_name, arguments))
        return self.approved


def test_hitl_approval_granted_executes_mutating_tool() -> None:
    executed: list[str] = []
    registry = ToolRegistry()
    registry.register(
        name="issue_order",
        description="Issue a spray work order.",
        args_schema=_PlotArgs,
        handler=lambda args: executed.append(args.plot_id) or f"ISSUED:{args.plot_id}",
        requires_approval=True,
    )

    llm = FakeLLMClient(
        [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_order",
                        name="issue_order",
                        arguments={"plot_id": "T-01"},
                    )
                ]
            ),
            ModelTurnResponse(content="Order issued for T-01."),
        ]
    )
    approval = _StubApprovalHandler(approved=True)
    traces: list[TraceEvent] = []
    harness = AgentHarness(
        llm=llm,
        registry=registry,
        on_trace=traces.append,
        approval_handler=approval,
    )

    reply = harness.run_turn("Issue order for T-01.")

    assert reply == "Order issued for T-01."
    assert executed == ["T-01"]
    assert len(approval.calls) == 1
    assert [e.kind for e in traces] == [
        TraceEventKind.USER_INPUT,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TOOL_CALL,
        TraceEventKind.TOOL_APPROVAL_REQUESTED,
        TraceEventKind.TOOL_EXECUTED,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TEXT_REPLY,
    ]


def test_hitl_approval_denied_blocks_execution_and_recovers() -> None:
    executed: list[str] = []
    registry = ToolRegistry()
    registry.register(
        name="issue_order",
        description="Issue a spray work order.",
        args_schema=_PlotArgs,
        handler=lambda args: executed.append(args.plot_id) or f"ISSUED:{args.plot_id}",
        requires_approval=True,
    )

    llm = FakeLLMClient(
        [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="tc_order",
                        name="issue_order",
                        arguments={"plot_id": "T-01"},
                    )
                ]
            ),
            ModelTurnResponse(content="Understood, order cancelled by operator."),
        ]
    )
    approval = _StubApprovalHandler(approved=False)
    traces: list[TraceEvent] = []
    harness = AgentHarness(
        llm=llm,
        registry=registry,
        on_trace=traces.append,
        approval_handler=approval,
    )

    reply = harness.run_turn("Issue order for T-01.")

    assert reply == "Understood, order cancelled by operator."
    assert executed == []
    assert [e.kind for e in traces] == [
        TraceEventKind.USER_INPUT,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TOOL_CALL,
        TraceEventKind.TOOL_APPROVAL_REQUESTED,
        TraceEventKind.TOOL_APPROVAL_DENIED,
        TraceEventKind.LLM_REQUEST,
        TraceEventKind.LLM_TEXT_REPLY,
    ]
    tool_msg = llm.recorded_messages[1][-1]
    assert tool_msg["role"] == "tool"
    assert "REJECTED_BY_OPERATOR" in tool_msg["content"]
