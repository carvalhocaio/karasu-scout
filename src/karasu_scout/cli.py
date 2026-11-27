import argparse
import sys
from typing import Any
from uuid import uuid4

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from karasu_scout.adapters.farm_repository import FarmRepository
from karasu_scout.adapters.openai_client import OpenAILLMClient
from karasu_scout.adapters.sqlite_store import SQLiteAuditStore
from karasu_scout.domain.models import (
    ModelTurnResponse,
    ToolCallRequest,
    TraceEvent,
    TraceEventKind,
)
from karasu_scout.engine.harness import AgentHarness
from karasu_scout.engine.registry import ToolRegistry
from karasu_scout.ports.approval import ApprovalHandler
from karasu_scout.ports.llm import LLMClient
from karasu_scout.tools.agronomy_tools import register_agronomy_tools

SYSTEM_PROMPT = (
    "You are Karasu Scout, a senior agronomic decision-support assistant for "
    "Mato Grosso cotton and soybean operations (Fazenda Karasu — Sorriso/MT). "
    "Always verify plot data, pest scouting history, deterministic control "
    "thresholds, and meteorological spray windows using your tools before "
    "recommending any field operation. Never guess numbers or thresholds. "
    "Respond in clear, objective Brazilian Portuguese."
)

_DIRECTION_BY_KIND: dict[TraceEventKind, tuple[str, str]] = {
    TraceEventKind.USER_INPUT: ("you -> harness", "bold bright_white"),
    TraceEventKind.LLM_REQUEST: ("harness -> model", "bold dark_orange"),
    TraceEventKind.LLM_TOOL_CALL: ("model -> tool", "bold gold1"),
    TraceEventKind.TOOL_APPROVAL_REQUESTED: ("harness -> operator", "bold yellow1"),
    TraceEventKind.TOOL_APPROVAL_DENIED: ("operator -> harness", "bold red3"),
    TraceEventKind.TOOL_EXECUTED: ("tool -> harness", "bold green3"),
    TraceEventKind.TOOL_ERROR: ("tool -> harness", "bold red3"),
    TraceEventKind.LLM_TEXT_REPLY: ("model -> user", "bold dark_orange"),
    TraceEventKind.MAX_STEPS_EXCEEDED: ("harness -> user", "bold red3"),
}


class RichTraceRenderer:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def render(self, event: TraceEvent) -> None:
        direction, style = _DIRECTION_BY_KIND[event.kind]
        line = Text()
        line.append(f"[Step {event.step}] ", style="bold grey70 on grey15")
        line.append(f"[{direction}] ", style=style)
        line.append(event.summary, style="grey93")

        detail = self._format_detail(event)
        if detail:
            line.append(f"\n  {detail}", style="grey62")

        border_color = (
            "red3"
            if event.kind
            in (TraceEventKind.TOOL_ERROR, TraceEventKind.TOOL_APPROVAL_DENIED)
            else "grey27"
        )
        self.console.print(
            Panel(
                line,
                border_style=border_color,
                padding=(0, 1),
            )
        )

    def _format_detail(self, event: TraceEvent) -> str:
        if event.kind in (
            TraceEventKind.LLM_TOOL_CALL,
            TraceEventKind.TOOL_APPROVAL_REQUESTED,
        ):
            args = event.payload.get("arguments", {})
            return f"args={args}"
        if event.kind in (TraceEventKind.TOOL_EXECUTED, TraceEventKind.TOOL_ERROR):
            output = str(event.payload.get("output", ""))
            if len(output) > 160:
                output = f"{output[:157]}..."
            return f"output={output}"
        if event.kind is TraceEventKind.LLM_TEXT_REPLY:
            prompt_tokens = event.payload.get("prompt_tokens", 0)
            completion_tokens = event.payload.get("completion_tokens", 0)
            return f"tokens: prompt={prompt_tokens}, completion={completion_tokens}"
        return ""


class CLIApprovalHandler:
    def __init__(self, console: Console, auto_approve: bool = False) -> None:
        self.console = console
        self.auto_approve = auto_approve

    def request_approval(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        if self.auto_approve:
            return True

        self.console.print(
            Panel(
                f"[bold yellow1]OPERATOR APPROVAL REQUIRED[/bold yellow1]\n"
                f"Tool: [bold]{tool_name}[/bold]\n"
                f"Arguments: {arguments}",
                border_style="yellow1",
                padding=(0, 1),
            )
        )
        try:
            prompt_text = (
                f"[bold yellow1]Approve execution of {tool_name}? "
                "[y/N]: [/bold yellow1]"
            )
            answer = self.console.input(prompt_text)
        except (EOFError, KeyboardInterrupt):
            return False
        return answer.strip().lower() in {"y", "yes"}


class DemoScriptedLLMClient:
    def __init__(self) -> None:
        self._turn_index = 0
        self._script: list[ModelTurnResponse] = [
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="demo_1",
                        name="list_plots",
                        arguments={"crop": "COTTON"},
                    ),
                    ToolCallRequest(
                        id="demo_2",
                        name="get_plot_scouting_history",
                        arguments={"plot_id": "T-01"},
                    ),
                ],
                prompt_tokens=210,
                completion_tokens=45,
            ),
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="demo_3",
                        name="check_pest_control_threshold",
                        arguments={
                            "crop": "COTTON",
                            "pest_name": "Boll Weevil",
                            "incidence_pct": 6.2,
                            "live_insects_per_meter": 0.0,
                        },
                    ),
                    ToolCallRequest(
                        id="demo_4",
                        name="get_weather_forecast",
                        arguments={},
                    ),
                ],
                prompt_tokens=420,
                completion_tokens=68,
            ),
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="demo_5",
                        name="check_spray_weather_window",
                        arguments={"window_label": "TODAY_18H"},
                    ),
                ],
                prompt_tokens=610,
                completion_tokens=32,
            ),
            ModelTurnResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="demo_6",
                        name="issue_spray_work_order",
                        arguments={
                            "plot_id": "T-01",
                            "target_pest": "Boll Weevil",
                            "product_name": "Malathion 1000 EC",
                            "dosage_l_ha": 1.2,
                            "scheduled_window": "TODAY_18H",
                        },
                    ),
                ],
                prompt_tokens=700,
                completion_tokens=48,
            ),
            ModelTurnResponse(
                content=(
                    "Diagnóstico Fazenda Karasu (Talhão Norte 01 / T-01):\n"
                    "- Bicudo-do-algodoeiro (Anthonomus grandis) em 6,2% de botões "
                    "atacados (acima do nível de controle de 5,0%): ACTION_REQUIRED.\n"
                    "- Janela recomendada para pulverização: TODAY_18H "
                    "(27,0°C, UR 62%, vento 7,5 km/h, chuva 10% — condição IDEAL).\n"
                    "- Ordem de serviço processada conforme decisão do operador."
                ),
                prompt_tokens=820,
                completion_tokens=102,
            ),
        ]

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurnResponse:
        del messages, tools
        if self._turn_index >= len(self._script):
            return ModelTurnResponse(
                content="Cenário de demonstração concluído.",
                prompt_tokens=50,
                completion_tokens=15,
            )
        response = self._script[self._turn_index]
        self._turn_index += 1
        return response


def build_harness(
    llm: LLMClient,
    renderer: RichTraceRenderer,
    store: SQLiteAuditStore,
    session_id: str,
    approval_handler: ApprovalHandler,
) -> AgentHarness:
    repo = FarmRepository()
    registry = ToolRegistry()
    register_agronomy_tools(registry, repo, store=store)

    def on_trace(event: TraceEvent) -> None:
        renderer.render(event)
        store.record_trace(session_id, event)

    return AgentHarness(
        llm=llm,
        registry=registry,
        system_prompt=SYSTEM_PROMPT,
        on_trace=on_trace,
        approval_handler=approval_handler,
    )


def _print_banner(console: Console, dry_run: bool) -> None:
    mode_label = "DRY-RUN DEMO" if dry_run else "LIVE OPENAI"
    console.print(
        Panel(
            f"[bold dark_orange]KARASU SCOUT[/bold dark_orange] "
            f"[grey62]| Sorriso/MT Agronomy Agent ({mode_label})[/grey62]\n"
            "[grey70]Commands: /orders (work orders), /reset (clear memory), "
            "/exit (quit)[/grey70]",
            border_style="dark_orange",
        )
    )


def _print_orders_table(console: Console, store: SQLiteAuditStore) -> None:
    orders = store.list_work_orders()
    if not orders:
        console.print("[grey62]No spray work orders persisted yet.[/grey62]")
        return

    table = Table(title="Persisted Spray Work Orders", border_style="dark_orange")
    table.add_column("Order ID", style="bold gold1")
    table.add_column("Plot")
    table.add_column("Target Pest")
    table.add_column("Product")
    table.add_column("Dosage (L/ha)", justify="right")
    table.add_column("Window")
    table.add_column("Status", style="bold green3")

    for order in orders:
        table.add_row(
            order.work_order_id,
            order.plot_id,
            order.target_pest,
            order.product_name,
            f"{order.dosage_l_ha:.2f}",
            order.scheduled_window,
            order.status.value,
        )
    console.print(table)


def run_dry_run(
    console: Console,
    db_path: str,
    auto_approve: bool,
) -> int:
    renderer = RichTraceRenderer(console)
    store = SQLiteAuditStore(db_path)
    session_id = uuid4().hex[:12]
    approval_handler = CLIApprovalHandler(console, auto_approve=auto_approve)
    try:
        harness = build_harness(
            DemoScriptedLLMClient(),
            renderer,
            store,
            session_id,
            approval_handler,
        )
        _print_banner(console, dry_run=True)

        prompt = (
            "Avalie o talhão T-01 para bicudo e emita a ordem de pulverização "
            "na melhor janela."
        )
        console.print(f"[bold white]you -> harness:[/bold white] {prompt}")
        reply = harness.run_turn(prompt)
        console.print(
            Panel(
                reply,
                title="[bold dark_orange]Karasu Scout[/bold dark_orange]",
                border_style="dark_orange",
            )
        )
        return 0
    finally:
        store.close()


def run_repl(
    console: Console,
    db_path: str,
    auto_approve: bool,
) -> int:
    renderer = RichTraceRenderer(console)
    store = SQLiteAuditStore(db_path)
    session_id = uuid4().hex[:12]
    approval_handler = CLIApprovalHandler(console, auto_approve=auto_approve)
    llm = OpenAILLMClient()
    try:
        harness = build_harness(llm, renderer, store, session_id, approval_handler)
        _print_banner(console, dry_run=False)

        while True:
            try:
                prompt_label = "[bold dark_orange]you -> harness:[/bold dark_orange] "
                user_input = console.input(prompt_label).strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[grey62]Session closed.[/grey62]")
                return 0

            if not user_input:
                continue
            if user_input == "/exit":
                console.print("[grey62]Session closed.[/grey62]")
                return 0
            if user_input == "/orders":
                _print_orders_table(console, store)
                continue
            if user_input == "/reset":
                session_id = uuid4().hex[:12]
                harness = build_harness(
                    llm,
                    renderer,
                    store,
                    session_id,
                    approval_handler,
                )
                console.print("[grey62]Short-term memory cleared.[/grey62]")
                continue

            reply = harness.run_turn(user_input)
            console.print(
                Panel(
                    reply,
                    title="[bold dark_orange]Karasu Scout[/bold dark_orange]",
                    border_style="dark_orange",
                )
            )
    finally:
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="karasu-scout",
        description="Karasu Scout agronomic decision-support CLI.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a scripted multi-step trace without calling OpenAI.",
    )
    parser.add_argument(
        "--db-path",
        default="karasu_scout.db",
        help="SQLite database path for trace events and work orders.",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Automatically approve mutating tool executions without prompting.",
    )
    args = parser.parse_args(argv)
    console = Console()

    if args.dry_run:
        return run_dry_run(
            console,
            db_path=args.db_path,
            auto_approve=args.auto_approve,
        )
    return run_repl(
        console,
        db_path=args.db_path,
        auto_approve=args.auto_approve,
    )


if __name__ == "__main__":
    sys.exit(main())
