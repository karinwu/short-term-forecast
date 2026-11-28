"""
From MLflow runs to the results folder to the built Space folders.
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


@pytest.fixture
def tracker_conf(tmp_path, monkeypatch):
    conf = OmegaConf.create(
        {
            "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
            "artifact_location": str(tmp_path / "artifacts"),
            "experiment_name": "model-comparison",
        }
    )
    monkeypatch.setattr(export, "load_config", lambda name: conf)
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
            [{"name": "metrics"}],
            (export.c.ROOT_DIR / conf.artifact_location).as_uri(),
        )
        for trial in range(2):
            tags = {"model": model, "stage": "trial", "study": model}
            tracker.start_run(f"{model}-trial-{trial}", tags)
            tracker.log_and_end(metrics={"RMSE": 1000.0 * (trial + 1)})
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
            metrics=bt.score(table), params={"epochs": 1}, forecasts=table
        )


def test_export_then_build_both_spaces(tracker_conf, tmp_path):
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

    index = (tmp_path / "dist" / "static" / "index.html").read_text()
    assert "lower error than Temporal GNN" in index
    assert index.count("<tr>") == len(charts.METRIC_LABELS) + 1
    app = tmp_path / "dist" / "streamlit"
    for name in ("Dockerfile", "README.md", "charts.py", "streamlit_app.py"):
        assert (app / name).exists()
    assert (app / "results" / "summary.json").exists()
    requirements = (app / "requirements.txt").read_text()
    assert "streamlit==" in requirements
    assert "torch" not in requirements

    app_test = AppTest.from_file(
        str(app / "streamlit_app.py"), default_timeout=60
    )
    app_test.run()
    assert not app_test.exception
    assert app_test.metric[0].value.endswith("GW")
    app_test.selectbox[0].set_value("solar").run()
    app_test.multiselect[0].set_value(["temporalgnn"]).run()
    assert not app_test.exception


@pytest.mark.parametrize("theme", list(charts.THEMES))
def test_every_chart_draws_every_model(tracker_conf, tmp_path, theme):
    log_comparison(tracker_conf)
    results = charts.load_results(export.export(tmp_path / "results"))

    for bus in charts.BUS_LABELS:
        assert len(charts.forecast_figure(results, bus, theme).data) == 3
        assert len(charts.daily_error_figure(results, bus, theme).data) == 2
        assert len(charts.horizon_error_figure(results, bus, theme).data) == 2
    assert len(charts.trials_figure(results, theme).data) == 2
