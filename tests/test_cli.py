from datetime import UTC, datetime
from typing import Any

from pytest import CaptureFixture, MonkeyPatch
from rich.console import Console

import karasu_scout.cli as cli_module
from karasu_scout.adapters.sqlite_store import SQLiteAuditStore
from karasu_scout.cli import (
    CLIApprovalHandler,
    DemoScriptedLLMClient,
    main,
    print_orders_table,
    run_repl,
)
from karasu_scout.domain.models import (
    ModelTurnResponse,
    SprayWorkOrder,
    WorkOrderStatus,
)


def test_cli_dry_run_executes_end_to_end(capsys: CaptureFixture[str]) -> None:
    exit_code = main(["--dry-run", "--db-path", ":memory:", "--auto-approve"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "KARASU SCOUT" in captured.out
    assert "ACTION_REQUIRED" in captured.out
    assert "TODAY_18H" in captured.out
    assert "issue_spray_work_order" in captured.out


def test_cli_approval_handler_interactive_and_eof(
    monkeypatch: MonkeyPatch,
) -> None:
    console = Console(quiet=True)
    handler = CLIApprovalHandler(console, auto_approve=False)

    def _reply_yes(_: str = "") -> str:
        return "y"

    def _reply_no(_: str = "") -> str:
        return "n"

    def _raise_eof(_: str = "") -> str:
        raise EOFError

    monkeypatch.setattr(console, "input", _reply_yes)
    assert handler.request_approval("issue_spray_work_order", {"plot_id": "T-01"})

    monkeypatch.setattr(console, "input", _reply_no)
    assert not handler.request_approval("issue_spray_work_order", {"plot_id": "T-01"})

    monkeypatch.setattr(console, "input", _raise_eof)
    assert not handler.request_approval("issue_spray_work_order", {"plot_id": "T-01"})


def test_demo_scripted_client_exhausted_fallback() -> None:
    client = DemoScriptedLLMClient()
    for _ in range(5):
        client.complete([], [])
    fallback = client.complete([], [])
    assert fallback.content is not None
    assert "concluído" in fallback.content


def test_print_orders_table_empty_and_populated(capsys: CaptureFixture[str]) -> None:
    console = Console()
    store = SQLiteAuditStore(":memory:")
    try:
        print_orders_table(console, store)
        assert "No spray work orders" in capsys.readouterr().out

        store.save_work_order(
            SprayWorkOrder(
                work_order_id="WO-TEST01",
                plot_id="T-01",
                target_pest="Boll Weevil",
                product_name="Malathion 1000 EC",
                dosage_l_ha=1.2,
                scheduled_window="TODAY_18H",
                status=WorkOrderStatus.APPROVED,
                created_at=datetime(2026, 11, 27, 16, 0, tzinfo=UTC),
            )
        )
        print_orders_table(console, store)
        out = capsys.readouterr().out
        assert "WO-TEST01" in out
        assert "Malathion" in out
    finally:
        store.close()


class _FakeReplLLM:
    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> ModelTurnResponse:
        del messages, tools
        return ModelTurnResponse(content="Resposta simulada.")


def test_cli_repl_commands_and_exit(
    monkeypatch: MonkeyPatch,
    capsys: CaptureFixture[str],
) -> None:
    inputs = iter(["", "/orders", "Status T-01?", "/reset", "/exit"])
    console = Console()

    def _next_input(_: str = "") -> str:
        return next(inputs)

    monkeypatch.setattr(console, "input", _next_input)
    monkeypatch.setattr(cli_module, "OpenAILLMClient", _FakeReplLLM)

    exit_code = run_repl(console, db_path=":memory:", auto_approve=True)
    out = capsys.readouterr().out

    assert exit_code == 0
    assert "Resposta simulada." in out
    assert "Short-term memory cleared." in out
    assert "Session closed." in out


def test_cli_repl_handles_eof_and_main_routes_to_repl(
    monkeypatch: MonkeyPatch,
) -> None:
    def _raise_eof(self: Console, prompt: str = "") -> str:
        del self, prompt
        raise EOFError

    monkeypatch.setattr(Console, "input", _raise_eof)
    monkeypatch.setattr(cli_module, "OpenAILLMClient", _FakeReplLLM)

    assert main(["--db-path", ":memory:"]) == 0
