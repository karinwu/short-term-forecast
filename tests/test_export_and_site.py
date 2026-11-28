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

# Relative forecast error of each model, so the expected winner is known.
ERRORS = {"neuralprophet": 0.05, "temporalgnn": 0.10}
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
        for trial in range(2):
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
        noise = rng.normal(1, error, actual.shape)
        table = bt.forecast_table(bt.BACKTEST.origins, actual * noise, buses)
        table.insert(0, c.MODEL, model)
        tracker.to_track = [
            {"name": "metrics"},
            {"name": "params"},
            {"name": "forecasts", "artifact_file": "forecasts.csv"},
        ]
        tags = {"model": model, "stage": "final", "study": model}
        tracker.start_run(f"{model}-final", tags)
        tracker.log_and_end(
            metrics=bt.score(table),
            params=PARAMS[model] | {"best_trial": 0},
            forecasts=table,
        )


def test_export_then_build_the_results_page(tracker_conf, tmp_path):
    log_comparison(tracker_conf)

    results_dir = export.export(tmp_path / "results")

    summary = json.loads((results_dir / "summary.json").read_text())
    assert list(summary["models"]) == list(ERRORS)
    assert summary["protocol"]["horizon_hours"] == bt.HORIZON
    results = charts.load_results(results_dir)
    per_model = len(bt.BACKTEST.origins) * bt.HORIZON * (len(c.BUSES) + 1)
    assert len(results.forecasts) == per_model * len(ERRORS)
    assert set(results.forecasts["bus"]) == set(charts.BUS_LABELS)
    assert results.trials.groupby("model").size().tolist() == [2, 2]
    assert (results_dir / "backtest.png").stat().st_size > 10_000
    assert charts.headline(results)["best"] == "neuralprophet"

    build_site.build(tmp_path / "dist", results_dir)

    index = (tmp_path / "dist" / "index.html").read_text()
    assert "lower error than Temporal GNN" in index
    assert index.count('<th scope="row">') == len(charts.METRIC_LABELS)
    for model in ERRORS:
        assert f'class="table-wrap runs" data-model="{model}"' in index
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


def test_scorecard_insights_follow_the_results(tracker_conf, tmp_path):
    log_comparison(tracker_conf)
    results = charts.load_results(export.export(tmp_path / "results"))

    table = charts.scorecard(results)
    assert table["Lower error"].eq("NeuralProphet").all()
    assert table["Lower by"].between(0, 1).all()
    cards = {i.title: i for i in charts.insights(results)}
    assert len(cards) == 6
    days = len(bt.BACKTEST.origins)
    assert cards["Consistent winner"].value.endswith(f"of {days} days")
    assert cards["Biggest gap"].value.endswith("x")
    assert "Temporal GNN" in cards["Systematic bias"].text


@pytest.mark.parametrize("theme", list(charts.THEMES))
def test_every_chart_draws_every_model(tracker_conf, tmp_path, theme):
    log_comparison(tracker_conf)
    results = charts.load_results(export.export(tmp_path / "results"))

    for bus in charts.BUS_LABELS:
        assert len(charts.forecast_figure(results, bus, theme).data) == 3
        assert len(charts.daily_error_figure(results, bus, theme).data) == 2
        assert len(charts.horizon_error_figure(results, bus, theme).data) == 2
    assert len(charts.trials_figure(results, theme).data) == 2
    for model in ERRORS:
        dims = charts.hyperparameter_figure(results, model, theme).data[0]
        space = results.summary["models"][model]["search_space"]
        assert len(dims.dimensions) == len(space) + 1
        table = charts.runs_table(results, model)
        assert len(table) == 2 and table["Best"].tolist() == [True, False]
