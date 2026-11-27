from datetime import date, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class CropType(StrEnum):
    COTTON = "COTTON"
    SOYBEAN = "SOYBEAN"


class GrowthStage(StrEnum):
    V4 = "V4"
    B1_SQUARING = "B1_SQUARING"
    F1_FLOWERING = "F1_FLOWERING"
    C1_BOLL_OPENING = "C1_BOLL_OPENING"
    R1_FLOWERING = "R1_FLOWERING"
    R3_POD_SET = "R3_POD_SET"
    R5_SEED_FILL = "R5_SEED_FILL"


class Plot(BaseModel):
    plot_id: str
    name: str
    crop: CropType
    variety: str
    area_ha: float = Field(gt=0.0)
    planting_date: date
    current_stage: GrowthStage
    accumulated_gdd: float = Field(default=0.0, ge=0.0)


class PestObservation(BaseModel):
    plot_id: str
    observed_at: datetime
    pest_name: str
    incidence_pct: float = Field(ge=0.0, le=100.0)
    live_insects_per_meter: float = Field(ge=0.0)
    notes: str = ""


class WeatherForecastWindow(BaseModel):
    window_label: str
    temp_c: float
    relative_humidity_pct: float = Field(ge=0.0, le=100.0)
    wind_speed_kmh: float = Field(ge=0.0)
    rain_probability_pct: float = Field(ge=0.0, le=100.0)


class SprayConditionStatus(StrEnum):
    IDEAL = "IDEAL"
    MARGINAL = "MARGINAL"
    UNFAVORABLE = "UNFAVORABLE"


class SprayConditionVerdict(BaseModel):
    status: SprayConditionStatus
    reasons: list[str] = Field(default_factory=list[str])


class WorkOrderStatus(StrEnum):
    APPROVED = "APPROVED"
    REJECTED_BY_OPERATOR = "REJECTED_BY_OPERATOR"


class SprayWorkOrder(BaseModel):
    work_order_id: str
    plot_id: str
    target_pest: str
    product_name: str
    dosage_l_ha: float = Field(gt=0.0)
    scheduled_window: str
    status: WorkOrderStatus
    created_at: datetime


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict[str, Any])


class ToolExecutionResult(BaseModel):
    tool_call_id: str
    name: str
    output: str
    is_error: bool = False


class ModelTurnResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCallRequest] = Field(default_factory=list[ToolCallRequest])
    prompt_tokens: int = 0
    completion_tokens: int = 0


class TraceEventKind(StrEnum):
    USER_INPUT = "USER_INPUT"
    LLM_REQUEST = "LLM_REQUEST"
    LLM_TEXT_REPLY = "LLM_TEXT_REPLY"
    LLM_TOOL_CALL = "LLM_TOOL_CALL"
    TOOL_APPROVAL_REQUESTED = "TOOL_APPROVAL_REQUESTED"
    TOOL_APPROVAL_DENIED = "TOOL_APPROVAL_DENIED"
    TOOL_EXECUTED = "TOOL_EXECUTED"
    TOOL_ERROR = "TOOL_ERROR"
    MAX_STEPS_EXCEEDED = "MAX_STEPS_EXCEEDED"


class TraceEvent(BaseModel):
    step: int
    kind: TraceEventKind
    summary: str
    payload: dict[str, Any] = Field(default_factory=dict[str, Any])
