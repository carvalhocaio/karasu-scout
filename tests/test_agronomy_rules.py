from karasu_scout.domain.agronomy_rules import (
    calculate_gdd,
    evaluate_pest_threshold,
    evaluate_spray_window,
)
from karasu_scout.domain.models import (
    CropType,
    SprayConditionStatus,
    WeatherForecastWindow,
)


def test_calculate_gdd_positive_and_clamped_to_zero() -> None:
    assert calculate_gdd(tmax_c=32.0, tmin_c=20.0, base_temp_c=15.0) == 11.0
    assert calculate_gdd(tmax_c=16.0, tmin_c=10.0, base_temp_c=15.0) == 0.0


def test_evaluate_pest_threshold_cotton_boll_weevil() -> None:
    below = evaluate_pest_threshold(
        crop=CropType.COTTON,
        pest_name="Anthonomus grandis",
        incidence_pct=3.5,
        live_insects_per_meter=0.0,
    )
    assert below["status"] == "MONITOR"

    at_threshold = evaluate_pest_threshold(
        crop=CropType.COTTON,
        pest_name="Boll Weevil",
        incidence_pct=5.0,
        live_insects_per_meter=0.0,
    )
    assert at_threshold["status"] == "ACTION_REQUIRED"


def test_evaluate_pest_threshold_soybean_stink_bug() -> None:
    below = evaluate_pest_threshold(
        crop=CropType.SOYBEAN,
        pest_name="Euschistus heros",
        incidence_pct=0.0,
        live_insects_per_meter=1.5,
    )
    assert below["status"] == "MONITOR"

    above = evaluate_pest_threshold(
        crop=CropType.SOYBEAN,
        pest_name="Brown Stink Bug",
        incidence_pct=0.0,
        live_insects_per_meter=2.4,
    )
    assert above["status"] == "ACTION_REQUIRED"


def test_evaluate_spray_window_ideal_marginal_and_unfavorable() -> None:
    ideal = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="06:00-09:00",
            temp_c=26.0,
            relative_humidity_pct=68.0,
            wind_speed_kmh=7.5,
            rain_probability_pct=10.0,
        )
    )
    assert ideal.status is SprayConditionStatus.IDEAL

    marginal = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="09:00-12:00",
            temp_c=31.0,
            relative_humidity_pct=52.0,
            wind_speed_kmh=8.0,
            rain_probability_pct=15.0,
        )
    )
    assert marginal.status is SprayConditionStatus.MARGINAL
    assert len(marginal.reasons) == 2

    unfavorable = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="13:00-16:00",
            temp_c=35.0,
            relative_humidity_pct=38.0,
            wind_speed_kmh=18.0,
            rain_probability_pct=10.0,
        )
    )
    assert unfavorable.status is SprayConditionStatus.UNFAVORABLE
    assert any("Wind speed" in reason for reason in unfavorable.reasons)
    assert any("Relative humidity" in reason for reason in unfavorable.reasons)


def test_evaluate_pest_threshold_unknown_rule() -> None:
    unknown = evaluate_pest_threshold(
        crop=CropType.SOYBEAN,
        pest_name="Unknown Beetle",
        incidence_pct=1.0,
        live_insects_per_meter=0.5,
    )
    assert unknown["status"] == "UNKNOWN_THRESHOLD"


def test_evaluate_spray_window_remaining_wind_and_rain_branches() -> None:
    marginal_wind_rain = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="EDGE_1",
            temp_c=28.0,
            relative_humidity_pct=60.0,
            wind_speed_kmh=13.5,
            rain_probability_pct=30.0,
        )
    )
    assert marginal_wind_rain.status is SprayConditionStatus.MARGINAL
    assert len(marginal_wind_rain.reasons) == 2

    low_wind_marginal = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="EDGE_2",
            temp_c=25.0,
            relative_humidity_pct=65.0,
            wind_speed_kmh=2.5,
            rain_probability_pct=10.0,
        )
    )
    assert low_wind_marginal.status is SprayConditionStatus.MARGINAL

    inversion_and_rain = evaluate_spray_window(
        WeatherForecastWindow(
            window_label="EDGE_3",
            temp_c=25.0,
            relative_humidity_pct=65.0,
            wind_speed_kmh=1.0,
            rain_probability_pct=65.0,
        )
    )
    assert inversion_and_rain.status is SprayConditionStatus.UNFAVORABLE
    assert len(inversion_and_rain.reasons) == 2
