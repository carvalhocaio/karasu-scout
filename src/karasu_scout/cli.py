import argparse
import sys
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from karasu_scout.adapters.farm_repository import FarmRepository
from karasu_scout.adapters.openai_client import OpenAILLMClient
from karasu_scout.domain.models import (
    ModelTurnResponse,
    ToolCallRequest,
    TraceEvent,
    TraceEventKind,
)
from karasu_scout.engine.harness import AgentHarness
from karasu_scout.engine.registry import ToolRegistry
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

        border_color = "red3" if event.kind is TraceEventKind.TOOL_ERROR else "grey27"
        self.console.print(
            Panel(
                line,
                border_style=border_color,
                padding=(0, 1),
            )
        )

    def _format_detail(self, event: TraceEvent) -> str:
        if event.kind is TraceEventKind.LLM_TOOL_CALL:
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
                content=(
                    "Diagnóstico Fazenda Karasu (Talhão Norte 01 / T-01):\n"
                    "- Bicudo-do-algodoeiro (Anthonomus grandis) em 6,2% de botões "
                    "atacados (acima do nível de controle de 5,0%): ACTION_REQUIRED.\n"
                    "- Janela recomendada para pulverização: TODAY_18H "
                    "(27,0°C, UR 62%, vento 7,5 km/h, chuva 10% — condição IDEAL)."
                ),
                prompt_tokens=740,
                completion_tokens=95,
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
) -> AgentHarness:
    repo = FarmRepository()
    registry = ToolRegistry()
    register_agronomy_tools(registry, repo)
    return AgentHarness(
        llm=llm,
        registry=registry,
        system_prompt=SYSTEM_PROMPT,
        on_trace=renderer.render,
    )


def _print_banner(console: Console, dry_run: bool) -> None:
    mode_label = "DRY-RUN DEMO" if dry_run else "LIVE OPENAI"
    console.print(
        Panel(
            f"[bold dark_orange]KARASU SCOUT[/bold dark_orange] "
            f"[grey62]| Sorriso/MT Agronomy Agent ({mode_label})[/grey62]\n"
            "[grey70]Commands: /reset (clear memory), /exit (quit)[/grey70]",
            border_style="dark_orange",
        )
    )


def run_dry_run(console: Console) -> int:
    renderer = RichTraceRenderer(console)
    harness = build_harness(DemoScriptedLLMClient(), renderer)
    _print_banner(console, dry_run=True)

    prompt = (
        "Avalie o talhão T-01 para bicudo e indique a melhor janela de pulverização."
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


def run_repl(console: Console) -> int:
    renderer = RichTraceRenderer(console)
    llm = OpenAILLMClient()
    harness = build_harness(llm, renderer)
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
        if user_input == "/reset":
            harness = build_harness(llm, renderer)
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
    args = parser.parse_args(argv)
    console = Console()

    if args.dry_run:
        return run_dry_run(console)
    return run_repl(console)


if __name__ == "__main__":
    sys.exit(main())
