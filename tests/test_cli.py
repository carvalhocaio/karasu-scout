from pytest import CaptureFixture

from karasu_scout.cli import main


def test_cli_dry_run_executes_end_to_end(capsys: CaptureFixture[str]) -> None:
    exit_code = main(["--dry-run", "--db-path", ":memory:", "--auto-approve"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "KARASU SCOUT" in captured.out
    assert "ACTION_REQUIRED" in captured.out
    assert "TODAY_18H" in captured.out
    assert "issue_spray_work_order" in captured.out
