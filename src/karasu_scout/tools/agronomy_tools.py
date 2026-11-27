import json
from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from karasu_scout.adapters.farm_repository import FarmRepository
from karasu_scout.adapters.sqlite_store import SQLiteAuditStore
from karasu_scout.domain.agronomy_rules import (
    calculate_gdd,
    evaluate_pest_threshold,
    evaluate_spray_window,
)
from karasu_scout.domain.models import CropType, SprayWorkOrder, WorkOrderStatus
from karasu_scout.engine.registry import ToolRegistry

_BASE_TEMP_BY_CROP: dict[CropType, float] = {
    CropType.COTTON: 15.0,
    CropType.SOYBEAN: 10.0,
}


class ListPlotsArgs(BaseModel):
    crop: CropType | None = None


class GetPlotScoutingHistoryArgs(BaseModel):
    plot_id: str


class CheckPestControlThresholdArgs(BaseModel):
    crop: CropType
    pest_name: str
    incidence_pct: float = Field(ge=0.0, le=100.0)
    live_insects_per_meter: float = Field(ge=0.0)


class GetWeatherForecastArgs(BaseModel):
    pass


class CheckSprayWeatherWindowArgs(BaseModel):
    window_label: str


class SimulateGddProjectionArgs(BaseModel):
    plot_id: str
    avg_tmax_c: float
    avg_tmin_c: float
    days: int = Field(ge=1, le=30)


class IssueSprayWorkOrderArgs(BaseModel):
    plot_id: str
    target_pest: str
    product_name: str
    dosage_l_ha: float = Field(gt=0.0)
    scheduled_window: str


def register_agronomy_tools(
    registry: ToolRegistry,
    repo: FarmRepository,
    store: SQLiteAuditStore | None = None,
) -> None:
    audit_store = store or SQLiteAuditStore(":memory:")

    def list_plots(args: ListPlotsArgs) -> str:
        plots = repo.list_plots(crop=args.crop)
        return json.dumps(
            [plot.model_dump(mode="json") for plot in plots],
            separators=(",", ":"),
        )

    def get_plot_scouting_history(args: GetPlotScoutingHistoryArgs) -> str:
        observations = repo.get_scouting_history(args.plot_id)
        return json.dumps(
            [obs.model_dump(mode="json") for obs in observations],
            separators=(",", ":"),
        )

    def check_pest_control_threshold(args: CheckPestControlThresholdArgs) -> str:
        verdict = evaluate_pest_threshold(
            crop=args.crop,
            pest_name=args.pest_name,
            incidence_pct=args.incidence_pct,
            live_insects_per_meter=args.live_insects_per_meter,
        )
        return json.dumps(verdict, separators=(",", ":"))

    def get_weather_forecast(_: GetWeatherForecastArgs) -> str:
        windows = repo.list_weather_windows()
        return json.dumps(
            [window.model_dump(mode="json") for window in windows],
            separators=(",", ":"),
        )

    def check_spray_weather_window(args: CheckSprayWeatherWindowArgs) -> str:
        window = repo.get_weather_window(args.window_label)
        verdict = evaluate_spray_window(window)
        return json.dumps(
            {
                "window_label": window.window_label,
                **verdict.model_dump(mode="json"),
            },
            separators=(",", ":"),
        )

    def simulate_gdd_projection(args: SimulateGddProjectionArgs) -> str:
        plot = repo.get_plot(args.plot_id)
        base_temp = _BASE_TEMP_BY_CROP[plot.crop]
        daily_gdd = calculate_gdd(
            tmax_c=args.avg_tmax_c,
            tmin_c=args.avg_tmin_c,
            base_temp_c=base_temp,
        )
        projected_gdd = plot.accumulated_gdd + (daily_gdd * args.days)
        return json.dumps(
            {
                "plot_id": plot.plot_id,
                "crop": plot.crop.value,
                "base_temp_c": base_temp,
                "daily_gdd": round(daily_gdd, 2),
                "days": args.days,
                "current_gdd": plot.accumulated_gdd,
                "projected_gdd": round(projected_gdd, 2),
            },
            separators=(",", ":"),
        )

    def issue_spray_work_order(args: IssueSprayWorkOrderArgs) -> str:
        repo.get_plot(args.plot_id)
        repo.get_weather_window(args.scheduled_window)
        order = SprayWorkOrder(
            work_order_id=f"WO-{uuid4().hex[:8].upper()}",
            plot_id=args.plot_id,
            target_pest=args.target_pest,
            product_name=args.product_name,
            dosage_l_ha=args.dosage_l_ha,
            scheduled_window=args.scheduled_window,
            status=WorkOrderStatus.APPROVED,
            created_at=datetime.now(UTC),
        )
        audit_store.save_work_order(order)
        return order.model_dump_json()

    registry.register(
        name="list_plots",
        description="List farm plots with crop, stage, area, and accumulated GDD.",
        args_schema=ListPlotsArgs,
        handler=list_plots,
    )
    registry.register(
        name="get_plot_scouting_history",
        description="Fetch pest scouting observations for a specific plot_id.",
        args_schema=GetPlotScoutingHistoryArgs,
        handler=get_plot_scouting_history,
    )
    registry.register(
        name="check_pest_control_threshold",
        description="Verify whether an observed pest level triggers control action.",
        args_schema=CheckPestControlThresholdArgs,
        handler=check_pest_control_threshold,
    )
    registry.register(
        name="get_weather_forecast",
        description="Get upcoming weather forecast windows for spray planning.",
        args_schema=GetWeatherForecastArgs,
        handler=get_weather_forecast,
    )
    registry.register(
        name="check_spray_weather_window",
        description="Evaluate meteorological spray suitability for a window_label.",
        args_schema=CheckSprayWeatherWindowArgs,
        handler=check_spray_weather_window,
    )
    registry.register(
        name="simulate_gdd_projection",
        description="Project accumulated GDD for a plot over 1 to 30 days.",
        args_schema=SimulateGddProjectionArgs,
        handler=simulate_gdd_projection,
    )
    registry.register(
        name="issue_spray_work_order",
        description="Issue and persist an approved spray work order for a plot.",
        args_schema=IssueSprayWorkOrderArgs,
        handler=issue_spray_work_order,
        requires_approval=True,
    )
