"""
A wrapper class around MLflow tracking. It starts runs and logs the objects
listed in a tracking config (code, environment, model, metrics, params,
weights, forecasts) in one call.
"""

from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import pyrootutils
from mlflow import ActiveRun

root = pyrootutils.setup_root(
    search_from=__file__,
    indicator=[".git", "pyproject.toml"],
    pythonpath=True,
)

PACKAGE_DIR = Path(__file__).resolve().parent
ENVIRONMENT_FILES = ("pyproject.toml", "uv.lock")


class MLFlowTracker:
    def __init__(
        self,
        experiment_name: str,
        tracking_uri: str,
        to_track: Iterable[Mapping[str, Any]],
        artifact_location: str | None = None,
    ) -> None:
        """
        Initialise the tracker: shorthand for MLflow tracking calls.

        Args:
            experiment_name: The experiment to log to. Created if it does not
                exist yet.
            tracking_uri: Where the tracking store lives: a local folder, a
                sqlite file or a remote server.
            to_track: The objects to log on each run, each a mapping with a
                ``name`` and, where needed, ``location``, ``output_location``
                or ``artifact_file``.
            artifact_location: Where a newly created experiment stores its
                artifacts. Defaults to MLflow's default location.
        """
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        self.to_track = list(to_track)
        mlflow.set_tracking_uri(tracking_uri)
        if mlflow.get_experiment_by_name(experiment_name) is None:
            mlflow.create_experiment(
                experiment_name, artifact_location=artifact_location
            )
        self.experiment = mlflow.set_experiment(experiment_name)
        self.run_id: str | None = None

    def start_run(
        self,
        run_name: str | None = None,
        tags: Mapping[str, str] | None = None,
    ) -> ActiveRun:
        """
        Start a new run within the experiment.

        Args:
            run_name: Optional display name for the run.
            tags: Optional tags to find the run by later.

        Returns:
            The active run.
        """
        run = mlflow.start_run(
            experiment_id=self.experiment.experiment_id,
            run_name=run_name,
            tags=dict(tags) if tags else None,
        )
        self.run_id = run.info.run_id
        return run

    def log_code(self, code_dir: str | Path, output_dir: str) -> None:
        """
        Log the .py files of the code directory and of the project root.

        Args:
            code_dir: The directory with the source code. Relative paths are
                resolved against the project root.
            output_dir: The artifact folder to put the files in.
        """
        code_path = Path(code_dir)
        if not code_path.is_absolute():
            code_path = Path(root) / code_path
        for directory in (code_path, Path(root)):
            for file in sorted(directory.glob("*.py")):
                if file.name != "__init__.py":
                    mlflow.log_artifact(str(file), artifact_path=output_dir)

    def log_environment(self, output_dir: str) -> None:
        """
        Log the files that pin the Python environment of the run.

        Args:
            output_dir: The artifact folder to put the files in.
        """
        for name in ENVIRONMENT_FILES:
            path = Path(root) / name
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path=output_dir)

    def log_model(
        self,
        model: Any,
        model_logger: Callable[..., Any],
        output_dir: str,
    ) -> None:
        """
        Log a model with an MLflow flavour's ``log_model`` function, so that it
        can be registered in the MLflow model registry.

        Args:
            model: The model object to log.
            model_logger: The flavour function to log it with, for example
                ``mlflow.pytorch.log_model``. Bind flavour options with
                ``functools.partial``, such as
                ``partial(mlflow.pytorch.log_model,
                serialization_format="pickle")``.
            output_dir: The name of the logged model.
        """
        model_logger(
            model,
            name=output_dir,
            code_paths=[str(PACKAGE_DIR)],
        )

    def log_and_end(
        self,
        model: Any | None = None,
        model_logger: Callable[..., Any] | None = None,
        metrics: Mapping[str, float] | None = None,
        params: Mapping[str, Any] | None = None,
        weights: Mapping[str, float] | None = None,
        forecasts: pd.DataFrame | None = None,
    ) -> None:
        """
        Log every object in ``to_track``, using the logging call that matches
        its name, then end the active run.

        Args:
            model: The model object to log.
            model_logger: The function to log the model with.
            metrics: The error metrics to log.
            params: The model parameters to log.
            weights: The loss function weights to log.
            forecasts: The forecast table to log as a CSV artifact.

        Raises:
            ValueError: If ``to_track`` names an object that is not supported,
                or a tracked object was not passed in.
        """
        for obj in self.to_track:
            name = obj["name"]
            if name == "code":
                self.log_code(obj["location"], obj["output_location"])
            elif name == "environment":
                self.log_environment(obj["output_location"])
            elif name == "metrics":
                mlflow.log_metrics(dict(_required(metrics, name)))
            elif name == "params":
                mlflow.log_params(dict(_required(params, name)))
            elif name == "model":
                self.log_model(
                    _required(model, name),
                    _required(model_logger, "model_logger"),
                    obj["output_location"],
                )
            elif name == "weights":
                mlflow.log_dict(
                    dict(_required(weights, name)), obj["artifact_file"]
                )
            elif name == "forecasts":
                mlflow.log_text(
                    _required(forecasts, name).to_csv(index=False),
                    obj["artifact_file"],
                )
            else:
                raise ValueError(f"{name} not supported for tracking")
        mlflow.end_run()


def _required(value: Any, name: str) -> Any:
    if value is None:
        raise ValueError(f"{name} is tracked but was not passed in")
    return value
