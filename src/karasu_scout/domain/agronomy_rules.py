from typing import Any

from karasu_scout.domain.models import (
    CropType,
    SprayConditionStatus,
    SprayConditionVerdict,
    WeatherForecastWindow,
)

_BOLL_WEEVIL_ALIASES = frozenset({"boll weevil", "anthonomus grandis", "bicudo"})
_STINK_BUG_ALIASES = frozenset(
    {"brown stink bug", "euschistus heros", "percevejo marrom"}
)

_BOLL_WEEVIL_THRESHOLD_PCT = 5.0
_STINK_BUG_THRESHOLD_PER_M = 2.0


def calculate_gdd(tmax_c: float, tmin_c: float, base_temp_c: float) -> float:
    return max(0.0, ((tmax_c + tmin_c) / 2.0) - base_temp_c)


def evaluate_pest_threshold(
    crop: CropType,
    pest_name: str,
    incidence_pct: float,
    live_insects_per_meter: float,
) -> dict[str, Any]:
    normalized = pest_name.strip().lower()

    if crop is CropType.COTTON and normalized in _BOLL_WEEVIL_ALIASES:
        action_required = incidence_pct >= _BOLL_WEEVIL_THRESHOLD_PCT
        return {
            "status": "ACTION_REQUIRED" if action_required else "MONITOR",
            "crop": crop.value,
            "pest_name": pest_name,
            "metric": "incidence_pct",
            "observed": incidence_pct,
            "threshold": _BOLL_WEEVIL_THRESHOLD_PCT,
            "reason": (
                f"Attacked squares at {incidence_pct:.1f}% "
                f"({'exceeds or meets' if action_required else 'below'} "
                f"{_BOLL_WEEVIL_THRESHOLD_PCT:.1f}% control threshold)."
            ),
        }

    if crop is CropType.SOYBEAN and normalized in _STINK_BUG_ALIASES:
        action_required = live_insects_per_meter >= _STINK_BUG_THRESHOLD_PER_M
        return {
            "status": "ACTION_REQUIRED" if action_required else "MONITOR",
            "crop": crop.value,
            "pest_name": pest_name,
            "metric": "live_insects_per_meter",
            "observed": live_insects_per_meter,
            "threshold": _STINK_BUG_THRESHOLD_PER_M,
            "reason": (
                f"Live insects at {live_insects_per_meter:.1f}/m "
                f"({'exceeds or meets' if action_required else 'below'} "
                f"{_STINK_BUG_THRESHOLD_PER_M:.1f}/m reproductive control threshold)."
            ),
        }

    return {
        "status": "UNKNOWN_THRESHOLD",
        "crop": crop.value,
        "pest_name": pest_name,
        "metric": None,
        "observed": None,
        "threshold": None,
        "reason": f"No deterministic threshold rule for {pest_name} in {crop.value}.",
    }


def evaluate_spray_window(window: WeatherForecastWindow) -> SprayConditionVerdict:
    marginal_reasons: list[str] = []
    unfavorable_reasons: list[str] = []

    if window.temp_c > 33.0:
        unfavorable_reasons.append(
            f"Temperature {window.temp_c:.1f}C exceeds 33.0C (severe evaporation risk)."
        )
    elif window.temp_c > 30.0:
        marginal_reasons.append(
            f"Temperature {window.temp_c:.1f}C exceeds ideal 30.0C limit."
        )

    if window.relative_humidity_pct < 45.0:
        unfavorable_reasons.append(
            f"Relative humidity {window.relative_humidity_pct:.1f}% is below 45.0%."
        )
    elif window.relative_humidity_pct < 55.0:
        marginal_reasons.append(
            f"Relative humidity {window.relative_humidity_pct:.1f}% "
            "is below ideal 55.0%."
        )

    if window.wind_speed_kmh > 15.0:
        unfavorable_reasons.append(
            f"Wind speed {window.wind_speed_kmh:.1f} km/h "
            "exceeds 15.0 km/h (drift risk)."
        )
    elif window.wind_speed_kmh > 12.0:
        marginal_reasons.append(
            f"Wind speed {window.wind_speed_kmh:.1f} km/h exceeds ideal 12.0 km/h."
        )
    elif window.wind_speed_kmh < 2.0:
        unfavorable_reasons.append(
            f"Wind speed {window.wind_speed_kmh:.1f} km/h "
            "is below 2.0 km/h (inversion risk)."
        )
    elif window.wind_speed_kmh < 3.0:
        marginal_reasons.append(
            f"Wind speed {window.wind_speed_kmh:.1f} km/h is below ideal 3.0 km/h."
        )

    if window.rain_probability_pct > 50.0:
        unfavorable_reasons.append(
            f"Rain probability {window.rain_probability_pct:.1f}% "
            "exceeds 50.0% (wash-off risk)."
        )
    elif window.rain_probability_pct > 20.0:
        marginal_reasons.append(
            f"Rain probability {window.rain_probability_pct:.1f}% exceeds ideal 20.0%."
        )

    if unfavorable_reasons:
        return SprayConditionVerdict(
            status=SprayConditionStatus.UNFAVORABLE,
            reasons=unfavorable_reasons + marginal_reasons,
        )

    if marginal_reasons:
        return SprayConditionVerdict(
            status=SprayConditionStatus.MARGINAL,
            reasons=marginal_reasons,
        )

    return SprayConditionVerdict(
        status=SprayConditionStatus.IDEAL,
        reasons=["All meteorological parameters are within ideal spraying limits."],
    )
