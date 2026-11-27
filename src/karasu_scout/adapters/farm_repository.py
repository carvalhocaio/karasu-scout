from datetime import date, datetime

from karasu_scout.domain.models import (
    CropType,
    GrowthStage,
    PestObservation,
    Plot,
    WeatherForecastWindow,
)


class FarmRepository:
    def __init__(self) -> None:
        self._plots: dict[str, Plot] = {
            "T-01": Plot(
                plot_id="T-01",
                name="Talhão Norte 01",
                crop=CropType.COTTON,
                variety="FM 985GLTP",
                area_ha=420.0,
                planting_date=date(2026, 1, 10),
                current_stage=GrowthStage.B1_SQUARING,
                accumulated_gdd=680.0,
            ),
            "T-02": Plot(
                plot_id="T-02",
                name="Talhão Cerrado 02",
                crop=CropType.COTTON,
                variety="TMG 81WS3",
                area_ha=380.0,
                planting_date=date(2025, 12, 18),
                current_stage=GrowthStage.F1_FLOWERING,
                accumulated_gdd=1120.0,
            ),
            "T-03": Plot(
                plot_id="T-03",
                name="Talhão Chapadão 03",
                crop=CropType.SOYBEAN,
                variety="M 8349 IPRO",
                area_ha=510.0,
                planting_date=date(2025, 10, 20),
                current_stage=GrowthStage.R3_POD_SET,
                accumulated_gdd=940.0,
            ),
            "T-04": Plot(
                plot_id="T-04",
                name="Talhão Sul 04",
                crop=CropType.SOYBEAN,
                variety="Bônus IPRO",
                area_ha=290.0,
                planting_date=date(2025, 11, 12),
                current_stage=GrowthStage.V4,
                accumulated_gdd=410.0,
            ),
        }

        self._observations: dict[str, list[PestObservation]] = {
            "T-01": [
                PestObservation(
                    plot_id="T-01",
                    observed_at=datetime(2026, 11, 27, 8, 30),
                    pest_name="Boll Weevil",
                    incidence_pct=6.2,
                    live_insects_per_meter=0.0,
                    notes="Anthonomus grandis attacked squares above 5.0% threshold.",
                ),
                PestObservation(
                    plot_id="T-01",
                    observed_at=datetime(2026, 11, 27, 8, 45),
                    pest_name="Spodoptera frugiperda",
                    incidence_pct=3.0,
                    live_insects_per_meter=0.0,
                    notes="Fall Armyworm localized on border rows.",
                ),
            ],
            "T-02": [
                PestObservation(
                    plot_id="T-02",
                    observed_at=datetime(2026, 11, 27, 9, 15),
                    pest_name="Boll Weevil",
                    incidence_pct=2.5,
                    live_insects_per_meter=0.0,
                    notes="Anthonomus grandis below threshold; monitor closely.",
                ),
            ],
            "T-03": [
                PestObservation(
                    plot_id="T-03",
                    observed_at=datetime(2026, 11, 27, 10, 0),
                    pest_name="Brown Stink Bug",
                    incidence_pct=0.0,
                    live_insects_per_meter=2.4,
                    notes="Euschistus heros above 2.0/m reproductive threshold.",
                ),
            ],
            "T-04": [
                PestObservation(
                    plot_id="T-04",
                    observed_at=datetime(2026, 11, 27, 10, 30),
                    pest_name="Anticarsia gemmatalis",
                    incidence_pct=4.0,
                    live_insects_per_meter=0.0,
                    notes="Velvetbean caterpillar defoliation below threshold.",
                ),
            ],
        }

        self._weather_windows: dict[str, WeatherForecastWindow] = {
            "TODAY_14H": WeatherForecastWindow(
                window_label="TODAY_14H",
                temp_c=33.5,
                relative_humidity_pct=38.0,
                wind_speed_kmh=15.0,
                rain_probability_pct=10.0,
            ),
            "TODAY_18H": WeatherForecastWindow(
                window_label="TODAY_18H",
                temp_c=27.0,
                relative_humidity_pct=62.0,
                wind_speed_kmh=7.5,
                rain_probability_pct=10.0,
            ),
            "TOMORROW_06H": WeatherForecastWindow(
                window_label="TOMORROW_06H",
                temp_c=23.5,
                relative_humidity_pct=74.0,
                wind_speed_kmh=5.0,
                rain_probability_pct=15.0,
            ),
            "TOMORROW_13H": WeatherForecastWindow(
                window_label="TOMORROW_13H",
                temp_c=34.0,
                relative_humidity_pct=35.0,
                wind_speed_kmh=18.0,
                rain_probability_pct=45.0,
            ),
        }

    def list_plots(self, crop: CropType | None = None) -> list[Plot]:
        plots = list(self._plots.values())
        if crop is not None:
            return [plot for plot in plots if plot.crop is crop]
        return plots

    def get_plot(self, plot_id: str) -> Plot:
        plot = self._plots.get(plot_id)
        if plot is None:
            available = ", ".join(sorted(self._plots))
            raise ValueError(f"Unknown plot_id '{plot_id}'. Available: {available}.")
        return plot

    def get_scouting_history(self, plot_id: str) -> list[PestObservation]:
        self.get_plot(plot_id)
        return list(self._observations.get(plot_id, []))

    def list_weather_windows(self) -> list[WeatherForecastWindow]:
        return list(self._weather_windows.values())

    def get_weather_window(self, window_label: str) -> WeatherForecastWindow:
        window = self._weather_windows.get(window_label)
        if window is None:
            available = ", ".join(self._weather_windows)
            raise ValueError(
                f"Unknown window_label '{window_label}'. Available: {available}."
            )
        return window
