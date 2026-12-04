"""
From MLflow runs to the results folder, the static page and the local app.
"""

import json

import mlflow
import numpy as np
import pytest
from omegaconf import OmegaConf
from streamlit.testing.v1 import AppTest

import build_site
import charts
import short_term_forecast.data.constants as c
from short_term_forecast import export
from short_term_forecast.data.opsd import load_buses
from short_term_forecast.evaluation import backtest as bt
from short_term_forecast.mlflow_tracker import MLFlowTracker

# Relative forecast error of each model, so the expected winner is known:
# Chronos-2 (2048h) overall, NeuralProphet among the trained models.
ERRORS = {
    "neuralprophet": 0.05,
    "temporalgnn": 0.10,
    "seasonal_naive": 0.15,
    "chronos2_168": 0.06,
    "chronos2_2048": 0.04,
    "timesfm_168": 0.07,
    "timesfm_2048": 0.08,
}
TRAINED = ["neuralprophet", "temporalgnn"]
# One valid point of each model's search space.
PARAMS = {
    "neuralprophet": {
        "learning_rate": 0.005,
        "num_hidden_layers": 1,
        "d_hidden": 16,
        "ar_reg": 0.01,
        "growth": "off",
        "daily_seasonality": True,
        "weekly_seasonality": False,
        "yearly_seasonality": True,
        "country_holidays": None,
    },
    "temporalgnn": {
        "out_channels": 32,
        "learning_rate": 0.003,
        "batch_size": 64,
    },
}


@pytest.fixture
def tracker_conf(tmp_path, monkeypatch):
    conf = OmegaConf.create(
        {
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "artifact_location": str(tmp_path / "artifacts"),
            "experiment_name": "model-comparison",
        }
    )
    real_config = export.load_config
    monkeypatch.setattr(
        export,
        "load_config",
        lambda name: conf if name == "tracker" else real_config(name),
    )
    yield conf
    if mlflow.active_run():
        mlflow.end_run()


def log_comparison(conf) -> None:
    buses = load_buses()
    rng = np.random.default_rng(0)
    for model, error in ERRORS.items():
        tracker = MLFlowTracker(
            conf.experiment_name,
            conf.tracking_uri,
            [{"name": "metrics"}, {"name": "params"}],
            (export.c.ROOT_DIR / conf.artifact_location).as_uri(),
        )
        trained = model in TRAINED
        for trial in range(2 if trained else 0):
            tags = {"model": model, "stage": "trial", "study": model}
            tracker.start_run(f"{model}-trial-{trial}", tags)
            tracker.log_and_end(
                metrics={"RMSE": 1000.0 * (trial + 1), "MAE": 500.0,
                         "net_load_RMSE": 2000.0},
                params=PARAMS[model],
            )  # fmt: skip
        actual = np.stack(
            [
                buses.loc[o : o + np.timedelta64(23, "h")].to_numpy().T
                for o in bt.BACKTEST.origins
            ]
        )
        forecast = actual * rng.normal(1, error, actual.shape)
        # Untrained models make Quantile Forecasts around their forecast.
        quantiles = (
            None
            if trained
            else forecast[..., None]
            * (1 + (np.array(c.QUANTILE_LEVELS) - 0.5) * 4 * error)
        )
        table = bt.forecast_table(
            bt.BACKTEST.origins, forecast, buses, quantiles
        )
        table.insert(0, c.MODEL, model)
        metrics = bt.score(table)
        if not trained:
            metrics["validation_RMSE"] = metrics["RMSE"] * 0.9
        tracker.to_track = [
            {"name": "metrics"},
            {"name": "params"},
            {"name": "forecasts", "artifact_file": "forecasts.csv"},
        ]
        tags = {"model": model, "stage": "final", "study": model}
        tracker.start_run(f"{model}-final", tags)
        tracker.log_and_end(
            metrics=metrics,
            params=PARAMS[model] | {"best_trial": 0}
            if trained
            else {"lookback": 168},
            forecasts=table,
        )


def test_export_then_build_the_results_page(tracker_conf, tmp_path):
    log_comparison(tracker_conf)

    results_dir = export.export(tmp_path / "results")

    summary = json.loads((results_dir / "summary.json").read_text())
    assert list(summary["models"]) == list(ERRORS)
    assert summary["protocol"]["horizon_hours"] == bt.HORIZON
    assert summary["models"]["chronos2_2048"]["kind"] == "foundation"
    assert "search_space" not in summary["models"]["seasonal_naive"]
    results = charts.load_results(results_dir)
    per_model = len(bt.BACKTEST.origins) * bt.HORIZON * (len(c.BUSES) + 1)
    assert len(results.forecasts) == per_model * len(ERRORS)
    assert set(results.forecasts["bus"]) == set(charts.BUS_LABELS)
    # Net Load and trained models have no quantiles.
    has_q = results.forecasts["q10"].notna()
    assert not has_q[results.forecasts["bus"] == "net_load"].any()
    assert set(results.forecasts.loc[has_q, "model"]) == set(ERRORS) - set(
        TRAINED
    )
    assert results.trials.groupby("model").size().tolist() == [2, 2]
    assert (results_dir / "backtest.png").stat().st_size > 10_000
    h = charts.headline(results)
    assert (h["best"], h["rival"]) == ("chronos2_2048", "neuralprophet")
    assert results.best_of_each_kind() == [
        "neuralprophet",
        "seasonal_naive",
        "chronos2_2048",
    ]

    build_site.build(tmp_path / "dist", results_dir)

    index = (tmp_path / "dist" / "index.html").read_text()
    assert "lower error than NeuralProphet, the best trained model" in index
    rows = (
        len(charts.METRIC_LABELS) * 2
        + 1  # the Skill table's weighted quantile loss row
        + len(charts.QUANTILE_METRIC_LABELS)
    )
    assert index.count('<th scope="row">') == rows
    for model in TRAINED:
        assert f'class="table-wrap runs" data-model="{model}"' in index
    assert 'data-model="chronos2_2048"' not in index
    assert "0 · best" in index
    assert "sdk: static" in (tmp_path / "dist" / "README.md").read_text()


def test_streamlit_app_runs_on_exported_results(
    tracker_conf, tmp_path, monkeypatch
):
    log_comparison(tracker_conf)
    monkeypatch.setenv(
        "STF_RESULTS_DIR", str(export.export(tmp_path / "results"))
    )

    app = AppTest.from_file(
        str(build_site.APP_DIR / "streamlit_app.py"), default_timeout=60
    )
    app.run()
    assert not app.exception
    assert app.metric[0].value.endswith("GW")
    app.selectbox[0].set_value("solar").run()
    app.multiselect[0].set_value(["temporalgnn"]).run()
    assert not app.exception
    app.multiselect[0].set_value(["chronos2_168", "seasonal_naive"]).run()
    assert not app.exception


def test_scorecard_insights_follow_the_results(tracker_conf, tmp_path):
    log_comparison(tracker_conf)
    results = charts.load_results(export.export(tmp_path / "results"))

    table = charts.scorecard(results)
    assert table["Best"].eq("Chronos-2 (2048h)").all()
    skill = charts.skill_table(results)
    assert "Seasonal Naive" not in skill
    assert (skill["Chronos-2 (2048h)"] > 0).all()
    assert skill["NeuralProphet"].isna().tolist()[-1]
    quantiles = charts.quantile_scorecard(results)
    assert len(quantiles) == len(charts.QUANTILE_METRIC_LABELS)
    assert list(quantiles.columns[1:-1]) == [
        results.label(m) for m in ERRORS if m not in TRAINED
    ]
    cards = {i.title: i for i in charts.insights(results)}
    assert list(cards) == [
        "Skill over Seasonal Naive",
        "Day by day",
        "Best per Bus",
        "Longer Lookback (2048h)",
        "Calibration",
        "Biggest lever",
    ]
    days = len(bt.BACKTEST.origins)
    assert cards["Day by day"].value.endswith(f"of {days} days")
    assert "NeuralProphet" in cards["Day by day"].text
    assert "All 6 models beat" in cards["Skill over Seasonal Naive"].text
    assert cards["Best per Bus"].value == "Chronos-2 (2048h)"
    assert "TimesFM 2.5" in cards["Longer Lookback (2048h)"].text


@pytest.mark.parametrize("theme", list(charts.THEMES))
def test_every_chart_draws_every_model(tracker_conf, tmp_path, theme):
    log_comparison(tracker_conf)
    results = charts.load_results(export.export(tmp_path / "results"))

    n = len(ERRORS)
    # Two band edges per Foundation Model, except on Net Load.
    bands = 2 * sum(results.kind(m) == "foundation" for m in ERRORS)
    for bus in charts.BUS_LABELS:
        fig = charts.forecast_figure(results, bus, theme)
        assert len(fig.data) == 1 + n + (0 if bus == "net_load" else bands)
        shown = {t.name for t in fig.data if t.visible != "legendonly"} - {
            None
        }
        assert shown == {
            "Actual",
            "NeuralProphet",
            "Seasonal Naive",
            "Chronos-2 (2048h)",
        }
        assert len(charts.daily_error_figure(results, bus, theme).data) == n
        assert len(charts.horizon_error_figure(results, bus, theme).data) == n
    assert len(charts.trials_figure(results, theme).data) == n
    for model in TRAINED:
        dims = charts.hyperparameter_figure(results, model, theme).data[0]
        space = results.summary["models"][model]["search_space"]
        assert len(dims.dimensions) == len(space) + 1
        table = charts.runs_table(results, model)
        assert len(table) == 2 and table["Best"].tolist() == [True, False]
