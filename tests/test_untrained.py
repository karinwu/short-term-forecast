"""
Seasonal Naive and the zero-shot Foundation Models, with stubs in place of
the real Foundation Models so that CI never downloads weights (see
docs/adr/0002-zero-shot-foundation-models.md). The stubs check this
project's code: which hours each forecast reads, the shapes, the median as
the point forecast. One opt-in test runs the real Chronos-2: pytest -m slow.
"""

import numpy as np
import pandas as pd
import pytest
import torch

import short_term_forecast.data.constants as c
from short_term_forecast import cli, training
from short_term_forecast.data.opsd import load_buses
from short_term_forecast.evaluation import backtest as bt
from short_term_forecast.model.foundation import (
    Chronos2Forecaster,
    TimesFMForecaster,
)
from short_term_forecast.model.seasonal_naive import (
    ERROR_DAYS,
    SeasonalNaiveForecaster,
)

TWO_DAYS = bt.Period("2019-12-01", "2019-12-02")
LEVELS = np.array(c.QUANTILE_LEVELS)


class ChronosStub:
    """
    Chronos-2's ``predict_quantiles``: every quantile is the last value of
    the context plus (level - 0.5) * 100, minus 50 so that low quantiles
    of small series go below 0.
    """

    def __init__(self):
        self.inputs = []

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        self.inputs.append([x.numpy() for x in inputs])
        out = []
        for context in inputs:
            last = context[:, -1:, None].numpy()
            steps = np.ones((1, prediction_length, 1))
            offsets = (np.array(quantile_levels) - 0.5) * 100 - 50
            out.append(torch.from_numpy(last * steps + offsets))
        return out, [q[..., 0] for q in out]


class TimesFMStub:
    """
    TimesFM's ``forecast``: one series per input, the mean first, then the
    10% to 90% quantiles, each the last value plus (level - 0.5) * 100.
    """

    def forecast(self, horizon, inputs):
        last = np.array([x[-1] for x in inputs])[:, None, None]
        levels = np.concatenate([[0.5], LEVELS])
        quantiles = last + np.zeros((1, horizon, 1)) + (levels - 0.5) * 100
        return quantiles[..., 0], quantiles


@pytest.fixture(scope="module")
def buses() -> pd.DataFrame:
    return load_buses()


def changed_after(buses: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    changed = buses.copy()
    changed.loc[origin:] *= 3
    return changed


def test_seasonal_naive_repeats_the_same_hours_one_week_earlier(buses):
    forecast = SeasonalNaiveForecaster().forecast(buses, TWO_DAYS)

    assert forecast.shape == (2, len(c.BUSES), bt.HORIZON)
    week_before = buses.loc["2019-11-24 00:00":"2019-11-24 23:00"]
    np.testing.assert_array_equal(forecast[0], week_before.to_numpy().T)


def test_seasonal_naive_quantiles_come_from_errors_before_midnight(buses):
    forecaster = SeasonalNaiveForecaster()
    one_day = bt.Period("2019-12-01", "2019-12-01")

    quantiles = forecaster.forecast_quantiles(buses, one_day)

    assert quantiles.shape == (1, len(c.BUSES), bt.HORIZON, len(LEVELS))
    assert (np.diff(quantiles, axis=-1) >= 0).all()
    assert (quantiles >= 0).all()
    np.testing.assert_array_equal(
        quantiles,
        forecaster.forecast_quantiles(
            changed_after(buses, one_day.start), one_day
        ),
    )
    # The errors come from the ERROR_DAYS days just before: changing an
    # earlier day changes nothing.
    early = buses.copy()
    first = one_day.start - pd.Timedelta(days=ERROR_DAYS + 8)
    early.loc[: first - pd.Timedelta(hours=1)] *= 3
    np.testing.assert_array_equal(
        quantiles, forecaster.forecast_quantiles(early, one_day)
    )


@pytest.mark.parametrize("lookback", [bt.LOOKBACK, 2048])
def test_foundation_context_is_the_lookback_before_midnight(buses, lookback):
    forecaster = Chronos2Forecaster(lookback, model=ChronosStub())

    contexts = forecaster.contexts(buses, TWO_DAYS.origins)

    assert contexts.shape == (2, len(c.BUSES), lookback)
    for i, origin in enumerate(TWO_DAYS.origins):
        before = buses.loc[: origin - pd.Timedelta(hours=1)].tail(lookback)
        np.testing.assert_array_equal(contexts[i], before.to_numpy().T)


def test_foundation_lookback_must_fit_in_the_data(buses):
    forecaster = TimesFMForecaster(2048, model=TimesFMStub())
    early = bt.Period("2019-02-01", "2019-02-01")

    with pytest.raises(ValueError, match="starts before the data"):
        forecaster.forecast(buses, early)


@pytest.mark.parametrize(
    "forecaster",
    [
        Chronos2Forecaster(bt.LOOKBACK, model=ChronosStub()),
        TimesFMForecaster(bt.LOOKBACK, model=TimesFMStub()),
    ],
    ids=["chronos2", "timesfm"],
)
def test_foundation_forecast_is_the_median_and_ignores_later_data(
    buses, forecaster
):
    quantiles = forecaster.forecast_quantiles(buses, TWO_DAYS)
    forecast = forecaster.forecast(buses, TWO_DAYS)

    assert quantiles.shape == (2, len(c.BUSES), bt.HORIZON, len(LEVELS))
    np.testing.assert_array_equal(forecast, quantiles[..., c.MEDIAN])
    assert (quantiles >= 0).all()
    # The stubs forecast the last value before each midnight, per Bus.
    last = buses.loc["2019-11-30 23:00"].to_numpy()
    median_offset = -50 if isinstance(forecaster, Chronos2Forecaster) else 0
    np.testing.assert_allclose(
        forecast[0, :, 0], np.maximum(last + median_offset, 0), rtol=1e-6
    )
    later = changed_after(buses, TWO_DAYS.start)
    np.testing.assert_allclose(
        forecast[0], forecaster.forecast(later, TWO_DAYS)[0], rtol=1e-6
    )


def test_chronos_forecasts_the_buses_of_one_midnight_together(buses):
    stub = ChronosStub()

    Chronos2Forecaster(bt.LOOKBACK, model=stub).forecast(buses, TWO_DAYS)

    # One task per midnight, each holding every Bus.
    assert [x.shape for x in stub.inputs[0]] == [
        (len(c.BUSES), bt.LOOKBACK)
    ] * 2


def test_quantiles_are_clipped_at_zero(buses):
    # Solar is 0 at midnight and the stub's 10% quantile is 90 MW below the
    # last value, so it would go negative.
    quantiles = Chronos2Forecaster(
        bt.LOOKBACK, model=ChronosStub()
    ).forecast_quantiles(buses, bt.BACKTEST)

    assert (quantiles >= 0).all()
    assert (quantiles == 0).any()


class CrossingStub(ChronosStub):
    """Returns the levels in reverse order, as if every quantile crossed."""

    def predict_quantiles(self, inputs, prediction_length, quantile_levels):
        out, mean = super().predict_quantiles(
            inputs, prediction_length, quantile_levels
        )
        return [q.flip(-1) for q in out], mean


def test_quantiles_rise_with_the_level(buses):
    quantiles = Chronos2Forecaster(
        bt.LOOKBACK, model=CrossingStub()
    ).forecast_quantiles(buses, TWO_DAYS)

    assert (np.diff(quantiles, axis=-1) >= 0).all()


def test_evaluate_adds_quantile_columns_for_quantile_forecasts(buses):
    table = training.evaluate(
        "chronos2_168",
        Chronos2Forecaster(bt.LOOKBACK, model=ChronosStub()),
        buses,
        TWO_DAYS,
    )

    assert bt.has_quantiles(table)
    assert (table[c.FORECAST] == table["q50"]).all()
    assert "WQL" in bt.score(table)


def test_cli_offers_every_model():
    assert cli.MODEL_CHOICES == training.MODELS


@pytest.mark.slow
def test_real_chronos2_forecasts_one_day(buses):
    """Downloads Chronos-2 (about 500 MB) on first run."""
    one_day = bt.Period("2019-12-01", "2019-12-01")
    forecaster = Chronos2Forecaster(bt.LOOKBACK)

    quantiles = forecaster.forecast_quantiles(buses, one_day)

    assert quantiles.shape == (1, len(c.BUSES), bt.HORIZON, len(LEVELS))
    assert np.isfinite(quantiles).all()
    assert (np.diff(quantiles, axis=-1) >= 0).all()
    actual = buses.loc["2019-12-01"].to_numpy().T
    rmse = np.sqrt(((quantiles[0, ..., c.MEDIAN] - actual) ** 2).mean())
    assert rmse < 10_000
