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

QUANTILE_METRIC_LABELS = {
    "WQL": "Weighted quantile loss, all Buses",
    **{
        f"{bus}_WQL": f"{label} weighted quantile loss"
        for bus, label in list(BUS_LABELS.items())[1:]
    },
    "coverage_80": "80% interval coverage, all Buses",
    **{
        f"{bus}_coverage_80": f"{label} 80% interval coverage"
        for bus, label in list(BUS_LABELS.items())[1:]
    },
}
REFERENCE = "seasonal_naive"
TARGET_COVERAGE = 0.8

# Reference palette: categorical slots 1 to 6 in this fixed order (validated
# for colour vision deficiency in both modes), with the selected dark-mode
# steps. Seasonal Naive is the reference, not a competitor: it is drawn in
# the secondary ink, dashed. Actuals use the primary ink.
THEMES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#191919",
        "ink_2": "#666666",
        "grid": "#e7e7e7",
        "axis": "#c2c2c2",
        "series": {
            "neuralprophet": "#257de0",
            "temporalgnn": "#f47230",
            "chronos2_2048": "#00b894",
            "timesfm_2048": "#f2a600",
            "chronos2_168": "#ee7fac",
            "timesfm_168": "#008a17",
            "seasonal_naive": "#666666",
        },
        # Sequential blue, lowest error darkest (most salient on light).
        "sequential": ["#0e3d7e", "#1b64be", "#338ced", "#6aabf1"],
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": {
            "neuralprophet": "#338ced",
            "temporalgnn": "#e76624",
            "chronos2_2048": "#00a888",
            "timesfm_2048": "#d28e05",
            "chronos2_168": "#e24d8b",
            "timesfm_168": "#0aac23",
            "seasonal_naive": "#9c9c9c",
        },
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

    def kind(self, model: str) -> str:
        """trained, foundation or reference (Seasonal Naive)."""
        return self.summary["models"][model]["kind"]

    def metric(self, model: str, key: str) -> float:
        return self.summary["models"][model]["metrics"][key]

    @property
    def trained_models(self) -> list[str]:
        return [m for m in self.models if self.kind(m) == "trained"]

    @property
    def quantile_models(self) -> list[str]:
        """The models that make Quantile Forecasts."""
        return [
            m
            for m in self.models
            if "WQL" in self.summary["models"][m]["metrics"]
        ]

    def best_of_each_kind(self) -> list[str]:
        """The lowest-RMSE model of each kind, in model order."""
        best = {}
        for m in self.models:
            k = self.kind(m)
            if k not in best or self.metric(m, "RMSE") < self.metric(
                best[k], "RMSE"
            ):
                best[k] = m
        return [m for m in self.models if m in best.values()]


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
        margin={"l": 56, "r": 16, "t": 52, "b": 16},
        # Below the plot, against the bottom of the figure: with up to 8
        # entries it wraps, and the plot shrinks to make room rather than
        # the legend growing into the title.
        legend={
            "orientation": "h",
            "x": 0,
            "y": 0,
            "yanchor": "bottom",
            "yref": "container",
            "font": {"color": t["ink_2"], "size": 12},
        },
        hoverlabel={"font": {"family": FONT}},
        xaxis={**axis, "showgrid": False, "showline": True},
        yaxis={**axis, "title": {**axis["title"], "text": y_title}},
    )


def _line(results: Results, model: str, theme: str) -> dict:
    reference = results.kind(model) == "reference"
    return {
        "color": THEMES[theme]["series"][model],
        "width": 1.5 if reference else 2,
        "dash": "dash" if reference else "solid",
    }


def _visible(results: Results, model: str) -> bool | str:
    """
    Show the best model of each kind; the rest start hidden, one click away
    in the legend.
    """
    return True if model in results.best_of_each_kind() else "legendonly"


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def forecast_figure(
    results: Results, bus: str, theme: str = "light"
) -> go.Figure:
    """
    Actual vs each model's 24-hour forecasts over the Backtest, with the
    10% to 90% band of each Foundation Model's Quantile Forecast. A model and
    its band toggle together from the legend.
    """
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
        visible = _visible(results, model)
        # Seasonal Naive's band would sit over the others: its quantiles
        # are scored on the Scorecard instead.
        banded = (
            results.kind(model) != "reference"
            and "q10" in m
            and m["q10"].notna().all()
        )
        if banded:
            # Lower edge, then the upper edge filled down to it.
            for edge, fill in (("q10", "none"), ("q90", "tonexty")):
                fig.add_scatter(
                    x=m["timestamp"],
                    y=m[edge] / 1000,
                    legendgroup=model,
                    showlegend=False,
                    visible=visible,
                    mode="lines",
                    line={"width": 0},
                    fill=fill,
                    fillcolor=_rgba(t["series"][model], 0.16),
                    hoverinfo="skip",
                )
        fig.add_scatter(
            x=m["timestamp"],
            y=m["forecast"] / 1000,
            name=results.label(model),
            legendgroup=model,
            visible=visible,
            line=_line(results, model, theme),
            customdata=(m[["q10", "q90"]] / 1000) if banded else None,
            hovertemplate=(
                "%{y:.1f} GW (80%: %{customdata[0]:.1f} to "
                "%{customdata[1]:.1f})"
                if banded
                else "%{y:.1f} GW"
            ),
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
            visible=_visible(results, model),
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
            visible=_visible(results, model),
            mode="lines+markers",
            line=_line(results, model, theme),
            marker={"size": 8, "line": {"color": t["surface"], "width": 2}},
            hovertemplate="%{x}h ahead: %{y:.2f} GW<extra>%{fullData.name}"
            "</extra>",
        )
    _layout(fig, theme, "Error by hours ahead (MAE)", "GW")
    fig.update_xaxes(title_text="hours after midnight", dtick=3)
    return fig


def trials_figure(results: Results, theme: str = "light") -> go.Figure:
    """
    Validation RMSE of every Optuna trial, per trained model, against the
    Validation RMSE of each untrained model, which needs no trials.
    """
    t = THEMES[theme]
    fig = go.Figure()
    trials = results.trials["trial"]
    span = [trials.min(), trials.max()] if len(trials) else [0, 1]
    for model in results.trained_models:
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
    for model in results.models:
        if results.kind(model) == "trained":
            continue
        rmse = results.metric(model, "validation_RMSE") / 1000
        fig.add_scatter(
            x=span,
            y=[rmse, rmse],
            name=f"{results.label(model)} (no tuning)",
            visible=_visible(results, model),
            mode="lines",
            line={**_line(results, model, theme), "dash": "dot"},
            hovertemplate=f"{rmse:.2f} GW<extra>%{{fullData.name}}</extra>",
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
    """Backtest errors in GW, one column per model, and the best model."""
    rows = []
    for key, label in METRIC_LABELS.items():
        values = {
            results.label(m): results.metric(m, key) / 1000
            for m in results.models
        }
        low, high = min(values.values()), max(values.values())
        rows.append(
            {
                "Metric": label,
                **values,
                "Best": min(values, key=values.get),
            }
        )
    return pd.DataFrame(rows)


def skill(results: Results, model: str, key: str) -> float:
    """
    How much lower ``model``'s error is than Seasonal Naive's, as a share of
    Seasonal Naive's.
    """
    return 1 - results.metric(model, key) / results.metric(REFERENCE, key)


def skill_table(results: Results) -> pd.DataFrame:
    """
    Skill against Seasonal Naive per Backtest metric, one column per model.
    Higher is better; below 0 is worse than Seasonal Naive.
    """
    models = [m for m in results.models if m != REFERENCE]
    rows = []
    for key, label in {**METRIC_LABELS, "WQL": "Weighted quantile loss, "
                       "all Buses"}.items():  # fmt: skip
        rows.append(
            {
                "Metric": label,
                **{
                    results.label(m): skill(results, m, key)
                    if key in results.summary["models"][m]["metrics"]
                    else None
                    for m in models
                },
            }
        )
    return pd.DataFrame(rows)


def quantile_scorecard(results: Results) -> pd.DataFrame:
    """
    Weighted quantile loss (lower is better) and 80% interval coverage
    (closest to 80% is best), per Bus and over all Buses, for every model
    that makes Quantile Forecasts.
    """
    rows = []
    for key, label in QUANTILE_METRIC_LABELS.items():
        values = {
            results.label(m): results.metric(m, key)
            for m in results.quantile_models
        }
        gap = (
            {m: abs(v - TARGET_COVERAGE) for m, v in values.items()}
            if "coverage" in key
            else values
        )
        rows.append({"Metric": label, **values, "Best": min(gap, key=gap.get)})
    return pd.DataFrame(rows)


GENERATION_BUSES = ["load", "solar", "wind_onshore", "wind_offshore"]
WEATHER_BUSES = {"solar", "wind_onshore", "wind_offshore"}


@dataclass(frozen=True)
class Insight:
    title: str
    value: str
    text: str


def _bus_rmse(results: Results, model: str, bus: str) -> float:
    return results.metric(model, f"{bus}_RMSE")


def _lookback_pairs(results: Results) -> list[tuple[str, str]]:
    """(168h model, 2048h model) of each Foundation Model scored at both."""
    return [
        (m, m.replace("_168", "_2048"))
        for m in results.models
        if m.endswith("_168") and m.replace("_168", "_2048") in results.models
    ]


def insights(results: Results) -> list[Insight]:
    """
    What the scorecard shows, computed from the results so it stays true
    after rerunning any model.
    """
    h = headline(results)
    best, rival = h["best"], h["rival"]
    b, r = results.label(best), results.label(rival)
    gw = 1000
    cards = []

    # How far the best model is ahead of the reference.
    beat = [
        m
        for m in results.models
        if m != REFERENCE and skill(results, m, "RMSE") > 0
    ]
    others = len(results.models) - 1
    beaten = (
        f"All {others} models beat"
        if len(beat) == others
        else f"{len(beat)} of the {others} models beat"
    )
    cards.append(
        Insight(
            "Skill over Seasonal Naive",
            f"{h['skill']:.0%}",
            f"{b}'s RMSE over all Buses is {h['skill']:.0%} below Seasonal "
            f"Naive's ({h['rmse'][best] / gw:.2f} vs "
            f"{h['rmse'][REFERENCE] / gw:.2f} GW). {beaten} Seasonal Naive.",
        )
    )

    # Day by day against the best model of another kind.
    f = results.forecasts
    net = f[(f["bus"] == "net_load") & f["model"].isin([best, rival])]
    daily = (
        (net["forecast"] - net["actual"])
        .pow(2)
        .groupby([net["origin"], net["model"]])
        .mean()
        .pow(0.5)
        .unstack()
    )
    days_won = int((daily[best] < daily[rival]).sum())
    cards.append(
        Insight(
            "Day by day",
            f"{days_won} of {len(daily)} days",
            f"{b} had a lower Net Load error than {r} on {days_won} of the "
            f"{len(daily)} Backtest days"
            + (
                ", so its lead does not rest on a few lucky days."
                if days_won > len(daily) * 2 / 3
                else ": day to day, the two are close."
            ),
        )
    )

    # Who wins each Bus.
    winners = {
        bus: min(results.models, key=lambda m: _bus_rmse(results, m, bus))
        for bus in GENERATION_BUSES
    }
    distinct = list(dict.fromkeys(winners.values()))
    cards.append(
        Insight(
            "Best per Bus",
            results.label(distinct[0])
            if len(distinct) == 1
            else f"{len(distinct)} models",
            "Lowest RMSE: "
            + "; ".join(
                f"{BUS_LABELS[bus]}, {results.label(m)}"
                for bus, m in winners.items()
            )
            + ".",
        )
    )

    # What the longer Lookback buys the Foundation Models, Bus by Bus: the
    # all-Bus RMSE is dominated by Wind onshore and can hide the rest.
    pairs = _lookback_pairs(results)
    if pairs:

        def change(short: str, long: str, key: str) -> float:
            return results.metric(long, key) / results.metric(short, key) - 1

        short, long = min(pairs, key=lambda p: results.metric(p[1], "RMSE"))
        name = results.label(long).split(" (")[0]
        per_bus = {
            bus: change(short, long, f"{bus}_RMSE") for bus in GENERATION_BUSES
        }
        gain = min(per_bus, key=per_bus.get)
        others = "; ".join(
            f"{results.label(other).split(' (')[0]}, "
            f"{change(base, other, 'RMSE'):+.0%}"
            for base, other in pairs
            if other != long
        )
        cards.append(
            Insight(
                "Longer Lookback (2048h)",
                f"{per_bus[gain]:+.0%} on {BUS_LABELS[gain]}",
                f"Reading 2048 hours instead of 168 changes {name}'s RMSE "
                "by "
                + ", ".join(
                    f"{per_bus[bus]:+.0%} on {BUS_LABELS[bus]}"
                    for bus in GENERATION_BUSES
                )
                + f", and {change(short, long, 'RMSE'):+.0%} over all Buses"
                + (
                    f" (other models, over all Buses: {others})"
                    if others
                    else ""
                )  # fmt: skip
                + ".",
            )
        )

    # How trustworthy the best Quantile Forecast's intervals are.
    quantile_models = [m for m in results.quantile_models if m != REFERENCE]
    if quantile_models:
        q = min(quantile_models, key=lambda m: results.metric(m, "WQL"))
        coverage = results.metric(q, "coverage_80")
        per_bus = {
            bus: results.metric(q, f"{bus}_coverage_80")
            for bus in GENERATION_BUSES
        }
        low = min(per_bus, key=per_bus.get)
        verdict = (
            "too narrow: the actual falls outside more often than promised"
            if coverage < TARGET_COVERAGE - 0.05
            else "too wide: the actual falls outside less often than promised"
            if coverage > TARGET_COVERAGE + 0.05
            else "close to the 80% they promise"
        )
        cards.append(
            Insight(
                "Calibration",
                f"{coverage:.0%} inside 80%",
                f"{results.label(q)} has the lowest weighted quantile loss. "
                f"Its 10% to 90% intervals are {verdict}. Lowest coverage: "
                f"{BUS_LABELS[low]}, {per_bus[low]:.0%}.",
            )
        )

    # Where the best model has the most to gain.
    by_error = sorted(
        GENERATION_BUSES, key=lambda bus: _bus_rmse(results, best, bus)
    )
    worst_bus, next_bus = by_error[-1], by_error[-2]
    lever_why = (
        "Better inputs for it, such as weather forecasts, would improve Net "
        "Load the most."
        if worst_bus in WEATHER_BUSES
        else "Improving it would improve Net Load the most."
    )
    cards.append(
        Insight(
            "Biggest lever",
            BUS_LABELS[worst_bus],
            f"{BUS_LABELS[worst_bus]} is {b}'s largest error (RMSE "
            f"{_bus_rmse(results, best, worst_bus) / gw:.1f} GW; next is "
            f"{BUS_LABELS[next_bus]} at "
            f"{_bus_rmse(results, best, next_bus) / gw:.1f} GW). {lever_why}",
        )
    )
    return cards


def headline(results: Results) -> dict:
    """
    The overall RMSE of each model; the best model; its rival, the best
    model of another kind other than Seasonal Naive (so Chronos-2 at one
    Lookback is not just compared with itself at another); how much lower
    the best is than its rival; and the best model's Skill.
    """
    rmse = {m: results.metric(m, "RMSE") for m in results.models}
    ranked = sorted(rmse, key=rmse.get)
    best = ranked[0]
    contenders = [m for m in ranked[1:] if m != REFERENCE]
    rival = next(
        (m for m in contenders if results.kind(m) != results.kind(best)),
        contenders[0] if contenders else ranked[1],
    )
    return {
        "rmse": rmse,
        "best": best,
        "rival": rival,
        "lower_by": 1 - rmse[best] / rmse[rival],
        "skill": skill(results, best, "RMSE") if REFERENCE in rmse else None,
    }
