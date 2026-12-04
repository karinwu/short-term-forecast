"""
Tune, train and score a forecasting model under the shared Model Comparison
protocol (docs/adr/0001-model-comparison-protocol.md):

1. Optuna tries hyperparameters: each trial trains on TRAIN and is scored on
   the VALIDATION days. Every trial is an MLflow run tagged ``stage=trial``.
2. The best hyperparameters are trained once on TRAIN_AND_VALIDATION and
   scored on the BACKTEST days, in one MLflow run tagged ``stage=final``,
   with the model, the forecasts, the code and the environment.

All runs of one call share a ``study`` tag, so the trials behind a final run
can be found again.

Untrained models (Seasonal Naive and the zero-shot Foundation Models, see
docs/adr/0002-zero-shot-foundation-models.md) have nothing to tune or train:
``score`` forecasts the VALIDATION and BACKTEST days and logs both in one
``stage=final`` run, the Validation metrics prefixed ``validation_``.
"""

import uuid
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import mlflow
import numpy as np
import optuna
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf

import short_term_forecast.data.constants as c
from short_term_forecast.data.opsd import load_buses
from short_term_forecast.evaluation import backtest as bt
from short_term_forecast.mlflow_tracker import MLFlowTracker
from short_term_forecast.model.foundation import (
    Chronos2Forecaster,
    TimesFMForecaster,
)
from short_term_forecast.model.neuralprophet_model import (
    NeuralProphetForecaster,
)
from short_term_forecast.model.seasonal_naive import (
    ERROR_DAYS,
    SEASON,
    SeasonalNaiveForecaster,
)
from short_term_forecast.model.temporalgnn_model import TemporalGNNForecaster

TRAINED = ("neuralprophet", "temporalgnn")
LONG_LOOKBACK = 2048
UNTRAINED = {
    "seasonal_naive": SeasonalNaiveForecaster,
    "chronos2_168": partial(Chronos2Forecaster, bt.LOOKBACK),
    f"chronos2_{LONG_LOOKBACK}": partial(Chronos2Forecaster, LONG_LOOKBACK),
    "timesfm_168": partial(TimesFMForecaster, bt.LOOKBACK),
    f"timesfm_{LONG_LOOKBACK}": partial(TimesFMForecaster, LONG_LOOKBACK),
}
MODELS = (*TRAINED, *UNTRAINED)
SELECTION_METRIC = "RMSE"
MODEL_LOGGER = partial(mlflow.pytorch.log_model, serialization_format="pickle")


class Forecaster(Protocol):
    def fit(self, buses: pd.DataFrame, period: bt.Period) -> None: ...

    def forecast(
        self, buses: pd.DataFrame, period: bt.Period
    ) -> np.ndarray: ...

    def torch_modules(self) -> torch.nn.Module: ...


class UntrainedForecaster(Protocol):
    """Forecasts with nothing learned from this project's data."""

    def forecast(
        self, buses: pd.DataFrame, period: bt.Period
    ) -> np.ndarray: ...

    def forecast_quantiles(
        self, buses: pd.DataFrame, period: bt.Period
    ) -> np.ndarray: ...


def load_config(name: str) -> DictConfig:
    return OmegaConf.load(c.CONFIG_DIR / f"{name}.yaml")


def make_forecaster(
    model: str, conf: DictConfig, params: dict[str, Any]
) -> Forecaster:
    if model == "neuralprophet":
        return NeuralProphetForecaster(params, conf.epochs, seed=conf.seed)
    if model == "temporalgnn":
        return TemporalGNNForecaster(
            params,
            conf.epochs,
            net_load_weight=conf.net_load_weight,
            stride=conf.stride,
            seed=conf.seed,
        )
    raise ValueError(f"unknown model {model}, expected one of {TRAINED}")


def fixed_params(model: str, conf: DictConfig) -> dict[str, Any]:
    """The settings that are not tuned, logged next to the tuned ones."""
    params = {
        "lookback": bt.LOOKBACK,
        "horizon": bt.HORIZON,
        "epochs": conf.epochs,
        "seed": conf.seed,
    }
    if model == "temporalgnn":
        params |= {
            "stride": conf.stride,
            "net_load_weight": conf.net_load_weight,
        }
    return params


def loss_weights(model: str, conf: DictConfig) -> dict[str, float]:
    if model == "temporalgnn":
        return {
            "mse": 1.0 - conf.net_load_weight,
            "net_load": conf.net_load_weight,
        }
    return {"mse": 1.0}


def suggest(trial: optuna.Trial, space: DictConfig) -> dict[str, Any]:
    """Sample hyperparameters from a search space config."""
    params = {}
    for name, spec in space.items():
        if spec.type == "int":
            params[name] = trial.suggest_int(
                name, spec.low, spec.high, log=spec.get("log", False)
            )
        elif spec.type == "float":
            params[name] = trial.suggest_float(
                name, spec.low, spec.high, log=spec.get("log", False)
            )
        elif spec.type == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec.choices))
        else:
            raise ValueError(f"unknown search space type {spec.type}")
    return params


def _resolve(path: str) -> str:
    return str(path if Path(path).is_absolute() else c.ROOT_DIR / path)


def tracking_uri(conf: DictConfig) -> str:
    """The tracker config's URI, with a relative sqlite path made absolute."""
    uri = conf.tracking_uri
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        uri = prefix + _resolve(uri.removeprefix(prefix))
    return uri


def make_tracker(conf: DictConfig, stage: str) -> MLFlowTracker:
    return MLFlowTracker(
        experiment_name=conf.experiment_name,
        tracking_uri=tracking_uri(conf),
        to_track=conf[stage],
        artifact_location=Path(_resolve(conf.artifact_location)).as_uri(),
    )


def evaluate(
    model: str,
    forecaster: Forecaster | UntrainedForecaster,
    buses: pd.DataFrame,
    period: bt.Period,
) -> pd.DataFrame:
    """
    Forecast every day of ``period`` and return the forecast table, with
    quantile columns when the forecaster makes Quantile Forecasts.
    """
    quantiles = (
        forecaster.forecast_quantiles(buses, period)
        if hasattr(forecaster, "forecast_quantiles")
        else None
    )
    table = bt.forecast_table(
        period.origins, forecaster.forecast(buses, period), buses, quantiles
    )
    table.insert(0, c.MODEL, model)
    return table


def untrained_params(forecaster: UntrainedForecaster) -> dict[str, Any]:
    if isinstance(forecaster, SeasonalNaiveForecaster):
        return {
            "season_hours": int(SEASON / pd.Timedelta(hours=1)),
            "error_days": ERROR_DAYS,
            "horizon": bt.HORIZON,
        }
    return forecaster.params()


def score(model: str, buses: pd.DataFrame | None = None) -> dict[str, float]:
    """
    Score an untrained model on the Validation days and the Backtest, in
    one MLflow run.

    Returns:
        The Backtest metrics.
    """
    buses = load_buses() if buses is None else buses
    forecaster = UNTRAINED[model]()
    tracker = make_tracker(load_config("tracker"), "untrained")
    tags = {"model": model, "stage": "final", "study": uuid.uuid4().hex}
    with tracker.start_run(f"{model}-final", tags):
        validation = bt.score(
            evaluate(model, forecaster, buses, bt.VALIDATION)
        )
        forecasts = evaluate(model, forecaster, buses, bt.BACKTEST)
        metrics = bt.score(forecasts)
        tracker.log_and_end(
            metrics=metrics
            | {f"validation_{k}": v for k, v in validation.items()},
            params=untrained_params(forecaster),
            forecasts=forecasts,
        )
    return metrics


def train(
    model: str, n_trials: int, buses: pd.DataFrame | None = None
) -> dict[str, float]:
    """
    Tune ``model`` with Optuna, then train it on TRAIN_AND_VALIDATION and
    score it on the Backtest. An untrained model is only scored.

    Returns:
        The Backtest metrics.
    """
    if model in UNTRAINED:
        return score(model, buses)
    buses = load_buses() if buses is None else buses
    conf = load_config(model)
    tracker_conf = load_config("tracker")
    fixed = fixed_params(model, conf)
    study_id = uuid.uuid4().hex

    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, conf.search_space)
        tracker = make_tracker(tracker_conf, "trial")
        tags = {"model": model, "stage": "trial", "study": study_id}
        with tracker.start_run(f"{model}-trial-{trial.number}", tags):
            forecaster = make_forecaster(model, conf, params)
            forecaster.fit(buses, bt.TRAIN)
            metrics = bt.score(
                evaluate(model, forecaster, buses, bt.VALIDATION)
            )
            tracker.log_and_end(metrics=metrics, params=params | fixed)
        return metrics[SELECTION_METRIC]

    study = optuna.create_study(
        study_name=model,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=conf.seed),
    )
    study.optimize(objective, n_trials=n_trials)

    params = study.best_params
    tracker = make_tracker(tracker_conf, "final")
    tags = {"model": model, "stage": "final", "study": study_id}
    with tracker.start_run(f"{model}-final", tags):
        forecaster = make_forecaster(model, conf, params)
        forecaster.fit(buses, bt.TRAIN_AND_VALIDATION)
        forecasts = evaluate(model, forecaster, buses, bt.BACKTEST)
        metrics = bt.score(forecasts)
        tracker.log_and_end(
            model=forecaster.torch_modules(),
            model_logger=MODEL_LOGGER,
            metrics=metrics,
            params=params | fixed | {"best_trial": study.best_trial.number},
            weights=loss_weights(model, conf),
            forecasts=forecasts,
        )
    return metrics
