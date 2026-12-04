"""
Export the latest Model Comparison from MLflow to a small ``results/`` folder
that the results sites read, so they never need MLflow or torch:

- ``summary.json``: protocol, and per model its kind, the Backtest metrics,
  the parameters and the MLflow run they came from.
- ``forecasts.csv``: Backtest forecasts and actuals per model, origin, hour
  and Bus, plus ``net_load`` rows. Models that make Quantile Forecasts also
  fill ``q10`` ... ``q90``; Net Load rows never do.
- ``trials.csv``: every Optuna trial behind each trained model's final run,
  as MLflow tracked it: hyperparameters (``params.*``) and validation errors
  (``metrics.*``).
- ``backtest.png``: Net Load, actual vs the best forecast of each kind, for
  the README.
"""

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.entities import Run  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

import short_term_forecast.data.constants as c  # noqa: E402
from short_term_forecast.evaluation import backtest as bt  # noqa: E402
from short_term_forecast.training import (  # noqa: E402
    MODELS,
    TRAINED,
    load_config,
    tracking_uri,
)

RESULTS_DIR = c.ROOT_DIR / "results"
NET_LOAD = "net_load"
FORECAST_COLUMNS = [
    c.MODEL,
    c.ORIGIN,
    c.TIMESTAMP,
    c.BUS,
    c.ACTUAL,
    c.FORECAST,
    *c.QUANTILES,
]
MODEL_LABELS = {
    "neuralprophet": "NeuralProphet",
    "temporalgnn": "Temporal GNN",
    "seasonal_naive": "Seasonal Naive",
    "chronos2_168": "Chronos-2 (168h)",
    "chronos2_2048": "Chronos-2 (2048h)",
    "timesfm_168": "TimesFM 2.5 (168h)",
    "timesfm_2048": "TimesFM 2.5 (2048h)",
}
# trained: tuned and trained here; foundation: zero-shot Foundation Model;
# reference: Seasonal Naive.
MODEL_KINDS = {
    "neuralprophet": "trained",
    "temporalgnn": "trained",
    "seasonal_naive": "reference",
    "chronos2_168": "foundation",
    "chronos2_2048": "foundation",
    "timesfm_168": "foundation",
    "timesfm_2048": "foundation",
}
# Reference palette, light mode: categorical slots 1 to 6 in order, the
# secondary ink for Seasonal Naive (drawn dashed), primary ink, gridline.
COLORS = {
    "neuralprophet": "#257de0",
    "temporalgnn": "#f47230",
    "chronos2_2048": "#00b894",
    "timesfm_2048": "#f2a600",
    "chronos2_168": "#ee7fac",
    "timesfm_168": "#008a17",
    "seasonal_naive": "#666666",
}
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"


def _latest_run(client: MlflowClient, experiment_id: str, model: str) -> Run:
    runs = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.model = '{model}' and tags.stage = 'final' "
            "and attributes.status = 'FINISHED'"
        ),
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise LookupError(f"no finished final run for {model}, train it")
    return runs[0]


def _trials(
    client: MlflowClient, experiment_id: str, run: Run
) -> pd.DataFrame:
    trials = client.search_runs(
        [experiment_id],
        filter_string=(
            f"tags.study = '{run.data.tags['study']}' and tags.stage = 'trial'"
        ),
    )
    return pd.DataFrame(
        {
            c.MODEL: run.data.tags["model"],
            "trial": int(t.info.run_name.rsplit("-", 1)[1]),
            "run_id": t.info.run_id,
            "duration_s": (t.info.end_time - t.info.start_time) / 1000,
            **{f"params.{k}": v for k, v in t.data.params.items()},
            **{f"metrics.{k}": v for k, v in t.data.metrics.items()},
        }
        for t in trials
    ).sort_values("trial")


def _forecasts(client: MlflowClient, run: Run) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        path = client.download_artifacts(run.info.run_id, "forecasts.csv", tmp)
        table = pd.read_csv(path, parse_dates=[c.ORIGIN, c.TIMESTAMP])
    net = bt.net_load(table.drop(columns=c.MODEL))
    net.insert(0, c.MODEL, run.data.tags["model"])
    net.insert(3, c.BUS, NET_LOAD)
    # Quantiles do not add across Buses, so Net Load rows have none.
    return pd.concat([table, net], ignore_index=True).reindex(
        columns=FORECAST_COLUMNS
    )


def _model_summary(model: str, run: Run) -> dict:
    summary = {
        "label": MODEL_LABELS[model],
        "kind": MODEL_KINDS[model],
        "run_id": run.info.run_id,
        "trained_at": pd.Timestamp(
            run.info.end_time, unit="ms", tz="UTC"
        ).isoformat(),
        "metrics": run.data.metrics,
        "params": run.data.params,
    }
    if model in TRAINED:
        summary["search_space"] = OmegaConf.to_container(
            load_config(model).search_space
        )
    return summary


def _summary(runs: dict[str, Run]) -> dict:
    return {
        "protocol": {
            "train": [bt.TRAIN.first_day, bt.TRAIN.last_day],
            "validation": [bt.VALIDATION.first_day, bt.VALIDATION.last_day],
            "backtest": [bt.BACKTEST.first_day, bt.BACKTEST.last_day],
            "horizon_hours": bt.HORIZON,
            "lookback_hours": bt.LOOKBACK,
            "buses": {bus: t.value for bus, t in c.BUSES.items()},
        },
        "models": {
            model: _model_summary(model, run) for model, run in runs.items()
        },
    }


def best_of_each_kind(forecasts: pd.DataFrame) -> list[str]:
    """
    The model of each kind with the lowest RMSE over all Buses, in MODELS
    order.
    """
    rows = forecasts[forecasts[c.BUS] != NET_LOAD]
    error = rows[c.FORECAST] - rows[c.ACTUAL]
    rmse = (error**2).groupby(rows[c.MODEL]).mean()
    best = rmse.groupby(rmse.index.map(MODEL_KINDS)).idxmin()
    return [m for m in MODELS if m in set(best)]


def plot_net_load(forecasts: pd.DataFrame, path: Path) -> None:
    """Net Load over the Backtest: actual, and the best forecast of each
    kind."""
    net = forecasts[forecasts[c.BUS] == NET_LOAD]
    models = best_of_each_kind(forecasts)
    fig, ax = plt.subplots(figsize=(10, 4), dpi=150)
    actual = net[net[c.MODEL] == models[0]].set_index(c.TIMESTAMP)[c.ACTUAL]
    ax.plot(actual / 1000, color=INK, lw=2, label="Actual")
    for model in models:
        rows = net[net[c.MODEL] == model].set_index(c.TIMESTAMP)
        rmse = ((rows[c.FORECAST] - rows[c.ACTUAL]) ** 2).mean() ** 0.5
        ax.plot(
            rows[c.FORECAST] / 1000,
            color=COLORS[model],
            lw=2 if MODEL_KINDS[model] != "reference" else 1.5,
            ls="--" if MODEL_KINDS[model] == "reference" else "-",
            label=f"{MODEL_LABELS[model]} (RMSE {rmse / 1000:.1f} GW)",
        )
    ax.set_title(
        "German Net Load, Dec 1 to 14 2019: 24-hour forecasts from each "
        "midnight, best model of each kind",
        loc="left",
        color=INK,
        fontsize=11,
        pad=30,
    )
    ax.set_ylabel("GW", color=INK_2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")
    ax.tick_params(colors=INK_2, length=0)
    ax.legend(
        frameon=False,
        ncols=4,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        borderaxespad=0.2,
        fontsize=9,
    )
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.margins(x=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def export(out_dir: Path = RESULTS_DIR) -> Path:
    """Write the results folder from the latest final run of every model."""
    conf = load_config("tracker")
    client = MlflowClient(tracking_uri(conf))
    experiment = client.get_experiment_by_name(conf.experiment_name)
    if experiment is None:
        raise LookupError("no MLflow experiment yet, run `stf all` first")
    eid = experiment.experiment_id
    runs = {model: _latest_run(client, eid, model) for model in MODELS}

    out_dir.mkdir(parents=True, exist_ok=True)
    forecasts = pd.concat(
        [_forecasts(client, run) for run in runs.values()], ignore_index=True
    )
    forecasts.to_csv(out_dir / "forecasts.csv", index=False)
    pd.concat(
        [_trials(client, eid, runs[model]) for model in TRAINED],
        ignore_index=True,
    ).to_csv(out_dir / "trials.csv", index=False)
    (out_dir / "summary.json").write_text(
        json.dumps(_summary(runs), indent=2) + "\n"
    )
    plot_net_load(forecasts, out_dir / "backtest.png")
    return out_dir
