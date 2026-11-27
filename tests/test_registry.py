from pydantic import BaseModel, Field

from karasu_scout.engine.registry import ToolRegistry


class _GddArgs(BaseModel):
    tmax_c: float
    tmin_c: float
    base_temp_c: float = Field(default=15.0, ge=0.0)


def _compute_gdd(args: _GddArgs) -> dict[str, float]:
    gdd = max(0.0, ((args.tmax_c + args.tmin_c) / 2.0) - args.base_temp_c)
    return {"gdd": gdd}


def _exploding_tool(_: _GddArgs) -> str:
    raise RuntimeError("sensor offline")


def test_registry_generates_openai_compatible_schema() -> None:
    registry = ToolRegistry()
    registry.register(
        name="compute_gdd",
        description="Compute growing degree days.",
        args_schema=_GddArgs,
        handler=_compute_gdd,
    )

    schemas = registry.schemas()
    assert len(schemas) == 1
    schema = schemas[0]
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "compute_gdd"
    assert schema["function"]["description"] == "Compute growing degree days."
    assert "tmax_c" in schema["function"]["parameters"]["properties"]
    assert "tmin_c" in schema["function"]["parameters"]["properties"]


def test_registry_valid_dispatch() -> None:
    registry = ToolRegistry()
    registry.register(
        name="compute_gdd",
        description="Compute growing degree days.",
        args_schema=_GddArgs,
        handler=_compute_gdd,
    )

    result = registry.dispatch(
        "compute_gdd",
        {"tmax_c": 32.0, "tmin_c": 20.0, "base_temp_c": 15.0},
        tool_call_id="call_1",
    )
    assert not result.is_error
    assert result.tool_call_id == "call_1"
    assert result.name == "compute_gdd"
    assert '"gdd": 11.0' in result.output


def test_registry_unknown_tool_returns_error() -> None:
    registry = ToolRegistry()
    result = registry.dispatch("missing_tool", {})
    assert result.is_error
    assert "Unknown tool" in result.output


def test_registry_invalid_arguments_returns_error() -> None:
    registry = ToolRegistry()
    registry.register(
        name="compute_gdd",
        description="Compute growing degree days.",
        args_schema=_GddArgs,
        handler=_compute_gdd,
    )

    result = registry.dispatch("compute_gdd", {"tmax_c": "not-a-float"})
    assert result.is_error
    assert "Invalid arguments" in result.output


def test_registry_handler_exception_returns_error() -> None:
    registry = ToolRegistry()
    registry.register(
        name="exploding_tool",
        description="Raises an error.",
        args_schema=_GddArgs,
        handler=_exploding_tool,
    )

    result = registry.dispatch("exploding_tool", {"tmax_c": 30.0, "tmin_c": 20.0})
    assert result.is_error
    assert "sensor offline" in result.output


class _GddOut(BaseModel):
    gdd: float


def test_registry_serializes_basemodel_output() -> None:
    registry = ToolRegistry()
    registry.register(
        name="model_tool",
        description="Returns a Pydantic model.",
        args_schema=_GddArgs,
        handler=lambda args: _GddOut(gdd=args.tmax_c - args.tmin_c),
    )

    result = registry.dispatch("model_tool", {"tmax_c": 30.0, "tmin_c": 20.0})
    assert not result.is_error
    assert result.output == '{"gdd":10.0}'
