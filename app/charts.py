"""
Charts and tables of the Model Comparison results, shared by the static
results page (build_site.py) and the Streamlit app (streamlit_app.py).

Reads only the files `stf export` writes, so it needs pandas and plotly but
not the forecasting package, torch or MLflow.
"""

import json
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
    },
    "dark": {
        "surface": "#191919",
        "ink": "#efefef",
        "ink_2": "#9c9c9c",
        "grid": "#303030",
        "axis": "#474747",
        "series": {"neuralprophet": "#338ced", "temporalgnn": "#e76624"},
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
        trials=pd.read_csv(results_dir / "trials.csv"),
    )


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
            y=m["validation_RMSE"] / 1000,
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


def scorecard(results: Results) -> pd.DataFrame:
    """Backtest metrics in GW, one column per model, and the lower one."""
    rows = []
    for key, label in METRIC_LABELS.items():
        values = {
            results.label(m): results.summary["models"][m]["metrics"][key]
            / 1000
            for m in results.models
        }
        rows.append(
            {
                "Metric": label,
                **values,
                "Lower error": min(values, key=values.get),
            }
        )
    return pd.DataFrame(rows)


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
