import json

from karasu_scout.adapters.farm_repository import FarmRepository
from karasu_scout.adapters.sqlite_store import SQLiteAuditStore
from karasu_scout.engine.registry import ToolRegistry
from karasu_scout.tools.agronomy_tools import register_agronomy_tools


def _build_registry(store: SQLiteAuditStore | None = None) -> ToolRegistry:
    registry = ToolRegistry()
    register_agronomy_tools(registry, FarmRepository(), store=store)
    return registry


def test_list_plots_all_and_filtered_by_crop() -> None:
    registry = _build_registry()

    all_res = registry.dispatch("list_plots", {})
    assert not all_res.is_error
    all_plots = json.loads(all_res.output)
    assert len(all_plots) == 4

    cotton_res = registry.dispatch("list_plots", {"crop": "COTTON"})
    assert not cotton_res.is_error
    cotton_plots = json.loads(cotton_res.output)
    assert [p["plot_id"] for p in cotton_plots] == ["T-01", "T-02"]


def test_get_plot_scouting_history_valid_and_invalid() -> None:
    registry = _build_registry()

    ok_res = registry.dispatch("get_plot_scouting_history", {"plot_id": "T-01"})
    assert not ok_res.is_error
    observations = json.loads(ok_res.output)
    assert len(observations) == 2
    assert observations[0]["pest_name"] == "Boll Weevil"
    assert observations[0]["incidence_pct"] == 6.2

    err_res = registry.dispatch("get_plot_scouting_history", {"plot_id": "T-99"})
    assert err_res.is_error
    assert "T-01" in err_res.output


def test_check_pest_control_threshold_tool() -> None:
    registry = _build_registry()

    res = registry.dispatch(
        "check_pest_control_threshold",
        {
            "crop": "SOYBEAN",
            "pest_name": "Brown Stink Bug",
            "incidence_pct": 0.0,
            "live_insects_per_meter": 2.4,
        },
    )
    assert not res.is_error
    verdict = json.loads(res.output)
    assert verdict["status"] == "ACTION_REQUIRED"


def test_get_weather_forecast_and_check_spray_window() -> None:
    registry = _build_registry()

    forecast_res = registry.dispatch("get_weather_forecast", {})
    assert not forecast_res.is_error
    windows = json.loads(forecast_res.output)
    assert len(windows) == 4

    ideal_res = registry.dispatch(
        "check_spray_weather_window",
        {"window_label": "TODAY_18H"},
    )
    assert not ideal_res.is_error
    assert json.loads(ideal_res.output)["status"] == "IDEAL"

    bad_res = registry.dispatch(
        "check_spray_weather_window",
        {"window_label": "INVALID_WINDOW"},
    )
    assert bad_res.is_error
    assert "TODAY_18H" in bad_res.output


def test_simulate_gdd_projection() -> None:
    registry = _build_registry()

    res = registry.dispatch(
        "simulate_gdd_projection",
        {
            "plot_id": "T-01",
            "avg_tmax_c": 32.0,
            "avg_tmin_c": 20.0,
            "days": 10,
        },
    )
    assert not res.is_error
    data = json.loads(res.output)
    assert data["base_temp_c"] == 15.0
    assert data["daily_gdd"] == 11.0
    assert data["current_gdd"] == 680.0
    assert data["projected_gdd"] == 790.0


def test_issue_spray_work_order_requires_approval_and_persists() -> None:
    store = SQLiteAuditStore(":memory:")
    try:
        registry = _build_registry(store=store)
        assert registry.requires_approval("issue_spray_work_order") is True
        assert registry.requires_approval("list_plots") is False

        res = registry.dispatch(
            "issue_spray_work_order",
            {
                "plot_id": "T-01",
                "target_pest": "Boll Weevil",
                "product_name": "Malathion 1000 EC",
                "dosage_l_ha": 1.2,
                "scheduled_window": "TODAY_18H",
            },
        )
        assert not res.is_error
        payload = json.loads(res.output)
        assert payload["status"] == "APPROVED"
        assert len(store.list_work_orders()) == 1

        bad_res = registry.dispatch(
            "issue_spray_work_order",
            {
                "plot_id": "T-99",
                "target_pest": "Boll Weevil",
                "product_name": "Malathion 1000 EC",
                "dosage_l_ha": 1.2,
                "scheduled_window": "TODAY_18H",
            },
        )
        assert bad_res.is_error
    finally:
        store.close()
