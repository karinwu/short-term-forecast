"""
Charts and tables of the Model Comparison results, shared by the static
results page (build_site.py) and the Streamlit app (streamlit_app.py).

Reads only the files `stf export` writes, so it needs pandas and plotly but
not the forecasting package, torch or MLflow.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

BUS_LABELS = {
    "net_load": "Net Load",
    "load": "Load",
    "solar": "Solar",
    "wind_onshore": "Wind onshore",
    "wind_offshore": "Wind offshore",
}
METRIC_LABELS = {
    "RMSE": "RMSE, all Buses",
    "MAE": "MAE, all Buses",
    "net_load_RMSE": "Net Load RMSE",
    "net_load_MAE": "Net Load MAE",
    **{
        f"{bus}_{m}": f"{label} {m}"
        for bus, label in list(BUS_LABELS.items())[1:]
        for m in ("RMSE", "MAE")
    },
}

# Reference palette: categorical slots 1 (blue) and 2 (orange), with the
# selected dark-mode steps; actuals use the primary ink.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink_2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": {"neuralprophet": "#257de0", "temporalgnn": "#f47230"},
        # Sequential blue, lowest error darkest (most salient on light).
        "sequential": ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1"],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": {"neuralprophet": "#338ced", "temporalgnn": "#e76624"},
        # Lowest error lightest (most salient on dark).
        "sequential": ["#cce3fd", "#84b9f3", "#338ced", "#2370cd"],
    },
}
FONT = (
    "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, "
    "Helvetica, Arial, sans-serif"
)


@dataclass(frozen=True)
class Results:
    summary: dict
    forecasts: pd.DataFrame
    trials: pd.DataFrame

    @property
    def models(self) -> list[str]:
        return list(self.summary["models"])

    def label(self, model: str) -> str:
        return self.summary["models"][model]["label"]


def load_results(results_dir: Path = RESULTS_DIR) -> Results:
    return Results(
        summary=json.loads((results_dir / "summary.json").read_text()),
        forecasts=pd.read_csv(
            results_dir / "forecasts.csv", parse_dates=["origin", "timestamp"]
        ),
        trials=_read_trials(results_dir / "trials.csv"),
    )


def _read_trials(path: Path) -> pd.DataFrame:
    """
    Read trials with MLflow params kept as the strings MLflow logged: pandas
    would otherwise read "None" as missing and 64 as 64.0.
    """
    trials = pd.read_csv(path, dtype=str, keep_default_na=False)
    params = [col for col in trials if col.startswith("params.")]
    trials[params] = trials[params].replace("", None)
    for col in trials.columns.difference([*params, "model", "run_id"]):
        trials[col] = pd.to_numeric(trials[col])
    return trials


def _rmse(error: pd.Series) -> float:
    return float((error**2).mean() ** 0.5)


def _layout(fig: go.Figure, theme: str, title: str, y_title: str) -> None:
    t = THEMES[theme]
    axis = {
        "gridcolor": t["grid"],
        "linecolor": t["axis"],
        "zeroline": False,
        "tickfont": {"color": t["ink_2"], "size": 12},
        "title": {"font": {"color": t["ink_2"], "size": 12}},
    }
    fig.update_layout(
        title={
            "text": title,
            "x": 0,
            "xanchor": "left",
            "xref": "container",
            "y": 1,
            "yref": "container",
            "yanchor": "top",
            "pad": {"t": 14, "l": 12},
            "font": {"color": t["ink"], "size": 15},
        },
        font={"family": FONT, "color": t["ink"]},
        paper_bgcolor=t["surface"],
        plot_bgcolor=t["surface"],
        margin={"l": 56, "r": 16, "t": 72, "b": 44},
        legend={
            "orientation": "h",
            "x": 0,
            "y": 1,
            "yanchor": "bottom",
            "yref": "paper",
            "font": {"color": t["ink_2"], "size": 12},
        },
        hoverlabel={"font": {"family": FONT}},
        xaxis={**axis, "showgrid": False, "showline": True},
        yaxis={**axis, "title": {**axis["title"], "text": y_title}},
    )


def forecast_figure(
    results: Results, bus: str, theme: str = "light"
) -> go.Figure:
    """Actual vs each model's 24-hour forecasts over the Backtest."""
    t = THEMES[theme]
    rows = results.forecasts[results.forecasts["bus"] == bus]
    fig = go.Figure()
    actual = rows[rows["model"] == results.models[0]]
    fig.add_scatter(
        x=actual["timestamp"],
        y=actual["actual"] / 1000,
        name="Actual",
        line={"color": t["ink"], "width": 2},
        hovertemplate="%{y:.1f} GW",
    )
    for model in results.models:
        m = rows[rows["model"] == model]
        fig.add_scatter(
            x=m["timestamp"],
            y=m["forecast"] / 1000,
            name=results.label(model),
            line={"color": t["series"][model], "width": 2},
            hovertemplate="%{y:.1f} GW",
        )
    _layout(
        fig,
        theme,
        f"{BUS_LABELS[bus]}: actual vs 24-hour forecasts",
        "GW",
    )
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(
        showgrid=True,
        dtick=86_400_000,
        tickformat="%b %d",
        hoverformat="%b %d, %H:00 UTC",
    )
    return fig


def daily_error_figure(
    results: Results, bus: str, theme: str = "light"
) -> go.Figure:
    """RMSE of each day's forecast, per model."""
    t = THEMES[theme]
    rows = results.forecasts[results.forecasts["bus"] == bus]
    fig = go.Figure()
    for model in results.models:
        m = rows[rows["model"] == model]
        daily = (m["forecast"] - m["actual"]).groupby(m["origin"]).apply(_rmse)
        fig.add_bar(
            x=daily.index,
            y=daily / 1000,
            name=results.label(model),
            marker={
                "color": t["series"][model],
                "cornerradius": 4,
                "line": {"width": 0},
            },
            hovertemplate="%{x|%b %d}: %{y:.2f} GW<extra>%{fullData.name}"
            "</extra>",
        )
    _layout(fig, theme, "Daily forecast error (RMSE)", "GW")
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(dtick=86_400_000, tickformat="%d")
    return fig


def horizon_error_figure(
    results: Results, bus: str, theme: str = "light"
) -> go.Figure:
    """Mean absolute error by how many hours ahead the forecast reaches."""
    t = THEMES[theme]
    rows = results.forecasts[results.forecasts["bus"] == bus]
    fig = go.Figure()
    for model in results.models:
        m = rows[rows["model"] == model]
        ahead = (m["timestamp"] - m["origin"]).dt.total_seconds() // 3600 + 1
        mae = (m["forecast"] - m["actual"]).abs().groupby(ahead).mean()
        fig.add_scatter(
            x=mae.index,
            y=mae / 1000,
            name=results.label(model),
            mode="lines+markers",
            line={"color": t["series"][model], "width": 2},
            marker={"size": 8, "line": {"color": t["surface"], "width": 2}},
            hovertemplate="%{x}h ahead: %{y:.2f} GW<extra>%{fullData.name}"
            "</extra>",
        )
    _layout(fig, theme, "Error by hours ahead (MAE)", "GW")
    fig.update_xaxes(title_text="hours after midnight", dtick=3)
    return fig


def trials_figure(results: Results, theme: str = "light") -> go.Figure:
    """Validation RMSE of every Optuna trial, per model."""
    t = THEMES[theme]
    fig = go.Figure()
    for model in results.models:
        m = results.trials[results.trials["model"] == model]
        fig.add_scatter(
            x=m["trial"],
            y=m["metrics.RMSE"] / 1000,
            name=results.label(model),
            mode="lines+markers",
            line={"color": t["series"][model], "width": 2},
            marker={"size": 8, "line": {"color": t["surface"], "width": 2}},
            hovertemplate="trial %{x}: %{y:.2f} GW<extra>%{fullData.name}"
            "</extra>",
        )
    _layout(fig, theme, "Validation RMSE per Optuna trial", "GW")
    fig.update_xaxes(title_text="trial", dtick=1)
    return fig


PARAM_LABELS = {
    "learning_rate": "learning rate",
    "num_hidden_layers": "AR layers",
    "d_hidden": "AR width",
    "ar_reg": "AR reg.",
    "growth": "trend",
    "daily_seasonality": "daily",
    "weekly_seasonality": "weekly",
    "yearly_seasonality": "yearly",
    "country_holidays": "holidays",
    "out_channels": "hidden size",
    "batch_size": "batch size",
}
ERROR_COLUMNS = {
    "metrics.RMSE": "RMSE",
    "metrics.MAE": "MAE",
    "metrics.net_load_RMSE": "Net Load RMSE",
}


def model_trials(results: Results, model: str) -> pd.DataFrame:
    """The tuning trials of one model, as MLflow tracked them."""
    trials = results.trials[results.trials["model"] == model]
    return trials.dropna(axis=1, how="all").reset_index(drop=True)


def best_trial(results: Results, model: str) -> int:
    return int(results.summary["models"][model]["params"]["best_trial"])


def _choice_label(value) -> str:
    return {"None": "none", "True": "on", "False": "off"}.get(
        str(value), str(value)
    )


def _dimension(name: str, spec: dict, values: pd.Series) -> dict:
    """One parallel-coordinates axis for a tuned hyperparameter."""
    label = PARAM_LABELS.get(name, name)
    if spec["type"] == "categorical":
        choices = [str(choice) for choice in spec["choices"]]
        return {
            "label": label,
            "values": [choices.index(str(v)) for v in values],
            "tickvals": list(range(len(choices))),
            "ticktext": [_choice_label(choice) for choice in choices],
            "range": [-0.3, len(choices) - 0.7],
        }
    numbers = values.astype(float)
    if spec.get("log"):
        low, high = math.log10(spec["low"]), math.log10(spec["high"])
        # 1-2-5 ticks over narrow ranges, 1-3 over wide ones.
        steps = (1, 2, 5) if high - low < 3 else (1, 3)
        ticks = [
            10**e * m
            for e in range(math.floor(low), math.ceil(high) + 1)
            for m in steps
            if low <= math.log10(10**e * m) <= high
        ]
        return {
            "label": f"{label}<br>(log)",
            "values": numbers.map(math.log10).tolist(),
            "range": [low, high],
            "tickvals": [math.log10(v) for v in ticks],
            "ticktext": [f"{v:g}" for v in ticks],
        }
    return {
        "label": label,
        "values": numbers.tolist(),
        "range": [spec["low"], spec["high"]],
    }


def hyperparameter_figure(
    results: Results, model: str, theme: str = "light"
) -> go.Figure:
    """
    Every tuning trial as one line through its hyperparameters to its
    validation RMSE, like MLflow's parallel coordinates view.
    """
    t = THEMES[theme]
    trials = model_trials(results, model)
    space = results.summary["models"][model]["search_space"]
    rmse = trials["metrics.RMSE"] / 1000
    dims = [
        _dimension(name, spec, trials[f"params.{name}"])
        for name, spec in space.items()
    ]
    dims.append(
        {
            "label": "validation<br>RMSE (GW)",
            "values": rmse.tolist(),
            "tickformat": ".1f",
        }
    )
    ramp = t["sequential"]
    fig = go.Figure(
        go.Parcoords(
            dimensions=dims,
            line={
                "color": rmse,
                "colorscale": [
                    [i / (len(ramp) - 1), color]
                    for i, color in enumerate(ramp)
                ],
                "showscale": True,
                "colorbar": {
                    "title": {
                        "text": "RMSE (GW)",
                        "font": {"color": t["ink_2"], "size": 11},
                    },
                    "tickfont": {"color": t["ink_2"]},
                    "thickness": 10,
                    "outlinewidth": 0,
                },
            },
            labelfont={"color": t["ink"], "size": 12},
            tickfont={"color": t["ink_2"], "size": 11},
            # The min and max of each axis repeat its tick labels: hide them.
            rangefont={"color": "rgba(0,0,0,0)", "size": 1},
            labelangle=0,
            labelside="top",
        )
    )
    _layout(
        fig,
        theme,
        f"{results.label(model)}: hyperparameters of each trial",
        "",
    )
    fig.update_layout(margin={"l": 56, "r": 56, "t": 110, "b": 24})
    return fig


def runs_table(results: Results, model: str) -> pd.DataFrame:
    """
    One row per tuning trial: its tuned hyperparameters and validation
    errors in GW, as tracked in MLflow.
    """
    trials = model_trials(results, model)
    space = results.summary["models"][model]["search_space"]
    table = pd.DataFrame({"Trial": trials["trial"]})
    for name, spec in space.items():
        values = trials[f"params.{name}"]
        if spec["type"] == "float":
            values = values.astype(float).map(lambda v: f"{v:.2g}")
        elif spec["type"] == "categorical":
            values = values.map(_choice_label)
        table[PARAM_LABELS.get(name, name)] = values
    for column, label in ERROR_COLUMNS.items():
        table[f"{label} (GW)"] = trials[column] / 1000
    table["Minutes"] = trials["duration_s"] / 60
    table["Best"] = table["Trial"] == best_trial(results, model)
    return table


def scorecard(results: Results) -> pd.DataFrame:
    """Backtest metrics in GW, one column per model, and the lower one."""
    rows = []
    for key, label in METRIC_LABELS.items():
        values = {
            results.label(m): results.summary["models"][m]["metrics"][key]
            / 1000
            for m in results.models
        }
        low, high = min(values.values()), max(values.values())
        rows.append(
            {
                "Metric": label,
                **values,
                "Lower error": min(values, key=values.get),
                "Lower by": 1 - low / high if high else 0.0,
            }
        )
    return pd.DataFrame(rows)


GENERATION_BUSES = ["load", "solar", "wind_onshore", "wind_offshore"]
WEATHER_BUSES = {"solar", "wind_onshore", "wind_offshore"}


@dataclass(frozen=True)
class Insight:
    title: str
    value: str
    text: str


def _bus_rmse(results: Results, model: str, bus: str) -> float:
    return results.summary["models"][model]["metrics"][f"{bus}_RMSE"]


def insights(results: Results) -> list[Insight]:
    """
    What the scorecard shows, computed from the results so it stays true
    after retraining. Assumes two models.
    """
    h = headline(results)
    best, other = h["best"], h["other"]
    b, o = results.label(best), results.label(other)
    f = results.forecasts
    error = f["forecast"] - f["actual"]

    ratio = {
        bus: _bus_rmse(results, other, bus) / _bus_rmse(results, best, bus)
        for bus in GENERATION_BUSES
    }
    widest = max(ratio, key=ratio.get)
    closest = min(ratio, key=ratio.get)

    net = f[f["bus"] == "net_load"]
    daily = (
        (net["forecast"] - net["actual"])
        .pow(2)
        .groupby([net["origin"], net["model"]])
        .mean()
        .pow(0.5)
        .unstack()
    )
    days_won = int((daily[best] < daily[other]).sum())

    by_error = sorted(
        GENERATION_BUSES, key=lambda bus: _bus_rmse(results, best, bus)
    )
    worst_bus, runner_up = by_error[-1], by_error[-2]

    mine = net[net["model"] == best]
    ahead = (mine["timestamp"] - mine["origin"]).dt.total_seconds() // 3600
    abs_err = (mine["forecast"] - mine["actual"]).abs()
    early, late = abs_err[ahead < 6].mean(), abs_err[ahead >= 18].mean()

    rows = f[(f["model"] == other) & f["bus"].isin(GENERATION_BUSES)]
    bias = error[rows.index].groupby(rows["bus"]).mean()
    biased = bias.abs().idxmax()
    direction = "under" if bias[biased] < 0 else "over"
    # Share of the mean squared error that the average offset explains.
    bias_share = bias[biased] ** 2 / _bus_rmse(results, other, biased) ** 2

    closest_why = (
        "weather drives it, and neither model is given weather forecasts, "
        "so both struggle about equally."
        if closest in WEATHER_BUSES
        else "both models capture it about equally well."
    )
    lever_why = (
        "Better inputs for it, such as weather forecasts, would improve Net "
        "Load the most."
        if worst_bus in WEATHER_BUSES
        else "Improving it would improve Net Load the most."
    )

    gw = 1000
    return [
        Insight(
            "Biggest gap",
            f"{ratio[widest]:.1f}x",
            f"{BUS_LABELS[widest]}: {o}'s error is {ratio[widest]:.1f} times "
            f"{b}'s (RMSE {_bus_rmse(results, other, widest) / gw:.2f} vs "
            f"{_bus_rmse(results, best, widest) / gw:.2f} GW).",
        ),
        Insight(
            "Closest race",
            f"{1 - 1 / ratio[closest]:.0%} apart",
            f"{BUS_LABELS[closest]}: {closest_why}",
        ),
        Insight(
            "Consistent winner",
            f"{days_won} of {len(daily)} days",
            f"{b} had the lower Net Load error on {days_won} of the "
            f"{len(daily)} Backtest days, so the result does not rest on a "
            "few lucky days.",
        ),
        Insight(
            "Biggest lever",
            BUS_LABELS[worst_bus],
            f"{BUS_LABELS[worst_bus]} is {b}'s largest error (RMSE "
            f"{_bus_rmse(results, best, worst_bus) / gw:.1f} GW; next is "
            f"{BUS_LABELS[runner_up]} at "
            f"{_bus_rmse(results, best, runner_up) / gw:.1f} GW). {lever_why}",
        ),
        Insight(
            "Errors grow with the horizon",
            f"{early / gw:.1f} to {late / gw:.1f} GW",
            f"{b}'s Net Load error (MAE) rises from {early / gw:.1f} GW in "
            f"the first 6 hours of a forecast to {late / gw:.1f} GW in the "
            "last 6, as the last known values matter less.",
        ),
        Insight(
            "Systematic bias",
            f"{bias[biased] / gw:+.1f} GW",
            f"{o} {direction}-forecasts {BUS_LABELS[biased]} by "
            f"{abs(bias[biased]) / gw:.1f} GW on average. That offset alone "
            f"accounts for {bias_share:.0%} of its squared error there.",
        ),
    ]


def headline(results: Results) -> dict:
    """The overall RMSE of each model and how much lower the best one is."""
    rmse = {
        m: results.summary["models"][m]["metrics"]["RMSE"]
        for m in results.models
    }
    best, other = sorted(rmse, key=rmse.get)
    return {
        "rmse": rmse,
        "best": best,
        "other": other,
        "lower_by": 1 - rmse[best] / rmse[other],
    }
