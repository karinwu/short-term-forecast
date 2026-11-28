from functools import partial

import mlflow
import pandas as pd
import pytest
import torch
from mlflow.tracking import MlflowClient
from omegaconf import OmegaConf

from short_term_forecast.mlflow_tracker import MLFlowTracker, root

TRACKER_CONFIG = f"{root}/configs/tracker.yaml"


@pytest.fixture
def store(tmp_path):
    yield {
        "tracking_uri": f"sqlite:///{tmp_path / 'mlflow.db'}",
        "artifact_location": (tmp_path / "artifacts").as_uri(),
    }
    if mlflow.active_run():
        mlflow.end_run()


def artifact_paths(client: MlflowClient, run_id: str, path: str) -> set:
    return {f.path for f in client.list_artifacts(run_id, path)}


def test_logs_everything_in_the_tracker_config(store):
    conf = OmegaConf.load(TRACKER_CONFIG)
    tracker = MLFlowTracker("test", to_track=conf["final"], **store)
    run_id = tracker.start_run(run_name="all").info.run_id

    tracker.log_and_end(
        model=torch.nn.Linear(2, 1),
        model_logger=partial(
            mlflow.pytorch.log_model, serialization_format="pickle"
        ),
        metrics={"MAE": 1.5},
        params={"n_lags": 168},
        weights={"mse": 1.0, "net_load": 0.0},
        forecasts=pd.DataFrame({"bus": ["load"], "forecast": [1.0]}),
    )

    assert mlflow.active_run() is None
    client = MlflowClient(store["tracking_uri"])
    run = client.get_run(run_id)
    assert run.data.metrics == {"MAE": 1.5}
    assert run.data.params == {"n_lags": "168"}
    assert "code/mlflow_tracker.py" in artifact_paths(client, run_id, "code")
    assert artifact_paths(client, run_id, "environment") == {
        "environment/pyproject.toml",
        "environment/uv.lock",
    }
    assert {"weights.json", "forecasts.csv"} <= artifact_paths(
        client, run_id, ""
    )
    models = mlflow.search_logged_models(
        experiment_ids=[tracker.experiment.experiment_id], output_format="list"
    )
    assert [m.name for m in models] == ["model"]


def test_rejects_unknown_tracked_object(store):
    tracker = MLFlowTracker("test", to_track=[{"name": "unknown"}], **store)
    tracker.start_run()
    with pytest.raises(ValueError, match="unknown not supported"):
        tracker.log_and_end()


def test_rejects_tracked_object_that_was_not_passed(store):
    tracker = MLFlowTracker("test", to_track=[{"name": "metrics"}], **store)
    tracker.start_run()
    with pytest.raises(ValueError, match="metrics is tracked"):
        tracker.log_and_end()
