import numpy as np
import pandas as pd
import pytest

import short_term_forecast.data.constants as c
from short_term_forecast.evaluation import backtest as bt


def test_periods_follow_each_other_without_overlap():
    assert bt.TRAIN.end + pd.Timedelta(hours=1) == bt.VALIDATION.start
    assert bt.VALIDATION.end + pd.Timedelta(hours=1) == bt.BACKTEST.start
    assert len(bt.BACKTEST.origins) == 14
    assert bt.BACKTEST.end == pd.Timestamp("2019-12-14 23:00")
    assert bt.TRAIN_AND_VALIDATION.end == bt.VALIDATION.end


def hourly(day: str, values: dict) -> pd.DataFrame:
    index = pd.date_range(day, periods=bt.HORIZON, freq="h")
    return pd.DataFrame(values, index=index)[list(c.BUSES)]


def test_score_reports_bus_overall_and_net_load_errors():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    # Load is over-forecast by 4 MW and solar by 2 MW, so Net Load is
    # over-forecast by 4 - 2 = 2 MW.
    offset = np.array([4.0, 2.0, 0.0, 0.0]).reshape(1, -1, 1)
    forecasts = buses.to_numpy().T[None] + offset
    table = bt.forecast_table(
        pd.DatetimeIndex(["2019-12-01"]), forecasts, buses
    )

    metrics = bt.score(table)

    assert len(table) == bt.HORIZON * len(c.BUSES)
    assert metrics["load_MAE"] == pytest.approx(4)
    assert metrics["solar_RMSE"] == pytest.approx(2)
    assert metrics["wind_onshore_MAE"] == pytest.approx(0)
    assert metrics["MAE"] == pytest.approx(1.5)
    assert metrics["RMSE"] == pytest.approx(np.sqrt((16 + 4) / 4))
    assert metrics["net_load_MAE"] == pytest.approx(2)
    assert metrics["net_load_RMSE"] == pytest.approx(2)


def test_net_load_is_load_minus_generation():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    forecasts = buses.to_numpy().T[None]
    table = bt.forecast_table(
        pd.DatetimeIndex(["2019-12-01"]), forecasts, buses
    )

    net = bt.net_load(table)

    assert (net[c.ACTUAL] == 65).all()
    assert len(net) == bt.HORIZON


def quantile_table(buses: pd.DataFrame, spread: float) -> pd.DataFrame:
    """A Quantile Forecast centred on the actuals, ``spread`` MW per level."""
    actual = buses.to_numpy().T[None]
    offsets = (np.array(c.QUANTILE_LEVELS) - 0.5) / 0.1 * spread
    quantiles = actual[..., None] + offsets
    return bt.forecast_table(
        pd.DatetimeIndex([buses.index[0]]), actual, buses, quantiles
    )


def test_forecast_table_has_a_column_per_quantile_level():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip

    table = quantile_table(buses, spread=1.0)

    assert list(c.QUANTILES) == [f"q{q}" for q in range(10, 100, 10)]
    assert bt.has_quantiles(table)
    assert (table["q10"] == table[c.ACTUAL] - 4).all()
    assert (table["q90"] == table[c.ACTUAL] + 4).all()
    assert not bt.has_quantiles(table.drop(columns="q50"))


def test_quantile_scores_match_the_pinball_loss_by_hand():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    table = quantile_table(buses, spread=0.0)
    # Every quantile 10 MW too high: the actual falls below all of them.
    table[list(c.QUANTILES)] += 10

    metrics = bt.score(table)

    # Pinball loss at level q when the forecast is 10 too high: (1 - q) * 10.
    # Weighted: 2 * that / actual, averaged over levels (mean of 1 - q is
    # 0.5), so 2 * 0.5 * 10 / 100 for Load.
    assert metrics["load_WQL"] == pytest.approx(0.1)
    assert metrics["wind_offshore_WQL"] == pytest.approx(2.0)
    assert metrics["load_coverage_80"] == 0
    assert metrics["coverage_80"] == 0
    assert metrics["WQL"] == pytest.approx(2 * 0.5 * 10 * 4 / 135)


def test_a_perfect_interval_covers_every_hour():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip

    metrics = bt.score(quantile_table(buses, spread=1.0))

    assert metrics["coverage_80"] == 1
    assert metrics["solar_coverage_80"] == 1


def test_solar_quantiles_are_scored_on_daylight_hours_only():
    index = pd.date_range("2019-12-01", periods=bt.HORIZON, freq="h")
    daylight = (index.hour >= 8) & (index.hour < 16)
    buses = pd.DataFrame(
        {"load": 100.0, "solar": np.where(daylight, 10.0, 0.0),
         "wind_onshore": 20.0, "wind_offshore": 5.0},
        index=index,
    )  # fmt: skip
    table = quantile_table(buses, spread=0.0)
    solar = table[c.BUS] == "solar"
    # Daylight intervals all miss; night quantiles are exactly 0, as is the
    # actual, which would count as covered if night hours were scored.
    table.loc[solar & (table[c.ACTUAL] > 0), list(c.QUANTILES)] += 5

    metrics = bt.score(table)

    assert len(bt.scored_hours(table)) == bt.HORIZON * 3 + daylight.sum()
    assert metrics["solar_coverage_80"] == 0
    assert metrics["load_coverage_80"] == 1
    # MAE and RMSE still count every hour.
    assert metrics["solar_MAE"] == 0


def test_point_forecasts_get_no_quantile_scores():
    buses = hourly(
        "2019-12-01",
        {"load": 100.0, "solar": 10.0, "wind_onshore": 20.0,
         "wind_offshore": 5.0},
    )  # fmt: skip
    table = bt.forecast_table(
        pd.DatetimeIndex(["2019-12-01"]), buses.to_numpy().T[None], buses
    )

    metrics = bt.score(table)

    assert not any("WQL" in k or "coverage" in k for k in metrics)
