"""
Interactive explorer of the Model Comparison results, run locally:

    uv run --group app streamlit run app/streamlit_app.py

Reads ``results/``, or the folder named by ``STF_RESULTS_DIR``.
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

import charts

RESULTS_DIR = Path(os.environ.get("STF_RESULTS_DIR", charts.RESULTS_DIR))
REPO_URL = "https://github.com/karinwu/short-term-forecast"
PAGE_URL = "https://huggingface.co/spaces/karinwu/short-term-forecast"

st.set_page_config(
    page_title="24-hour electricity forecasts", page_icon="⚡", layout="wide"
)


@st.cache_data
def results() -> charts.Results:
    return charts.load_results(RESULTS_DIR)


def filtered(base: charts.Results, models, days) -> charts.Results:
    f = base.forecasts
    f = f[f["model"].isin(models) & f["origin"].dt.date.between(*days)]
    summary = {
        **base.summary,
        "models": {m: base.summary["models"][m] for m in models},
    }
    trials = base.trials[base.trials["model"].isin(models)]
    return charts.Results(summary, f, trials)


def show(fig) -> None:
    st.plotly_chart(fig, width="stretch", theme=None)


base = results()
theme = "dark" if st.context.theme.type == "dark" else "light"

st.title("Trained models vs zero-shot Foundation Models")
st.caption(
    "24-hour forecasts of German Load, Solar and Wind from each midnight, "
    "scored on 14 days in December 2019 against Seasonal Naive, the same "
    f"hour one week earlier. [Code]({REPO_URL}) · [Results page]({PAGE_URL})"
)

h = charts.headline(base)
TILES_PER_ROW = 4
for row in range(0, len(base.models), TILES_PER_ROW):
    for col, model in zip(
        st.columns(TILES_PER_ROW),
        base.models[row : row + TILES_PER_ROW],
        strict=False,
    ):
        col.metric(
            f"{base.label(model)} RMSE", f"{h['rmse'][model] / 1000:.2f} GW"
        )
st.markdown(
    f"**{base.label(h['best'])}** has {h['lower_by']:.0%} lower error than "
    f"{base.label(h['rival'])}"
    + (
        f", and {h['skill']:.0%} lower than Seasonal Naive."
        if h["skill"] is not None
        else "."
    )
)

origins = sorted(base.forecasts["origin"].dt.date.unique())
c1, c2, c3 = st.columns([1, 2, 2])
bus = c1.selectbox(
    "Bus", list(charts.BUS_LABELS), format_func=charts.BUS_LABELS.get
)
models = c2.multiselect(
    "Models", base.models, default=base.models, format_func=base.label
)
days = c3.select_slider(
    "Forecast days",
    options=origins,
    value=(origins[0], origins[-1]),
    format_func=lambda d: pd.Timestamp(d).strftime("%b %d"),
)
if not models:
    st.info("Pick at least one model.")
    st.stop()
view = filtered(base, models, days)

forecasts, errors, tuning, scores = st.tabs(
    ["Forecasts", "Errors", "Tuning (MLflow)", "Scorecard"]
)
with forecasts:
    show(charts.forecast_figure(view, bus, theme))
with errors:
    left, right = st.columns(2)
    with left:
        show(charts.daily_error_figure(view, bus, theme))
    with right:
        show(charts.horizon_error_figure(view, bus, theme))
with tuning:
    st.caption(
        "Every Optuna trial is an MLflow run, logging its hyperparameters "
        "and validation errors. Filters above do not apply here."
    )
    show(charts.trials_figure(view, theme))
    for model in [m for m in models if base.kind(m) == "trained"]:
        show(charts.hyperparameter_figure(base, model, theme))
        st.dataframe(
            charts.runs_table(base, model).style.format(
                precision=2,
                subset=pd.IndexSlice[
                    :,
                    ["RMSE (GW)", "MAE (GW)", "Net Load RMSE (GW)", "Minutes"],
                ],
            ),
            hide_index=True,
            width="stretch",
        )
    params = pd.DataFrame(
        {view.label(m): view.summary["models"][m]["params"] for m in models}
    )
    st.subheader("Parameters of the final runs")
    st.dataframe(params, width="stretch")
with scores:
    st.caption(
        "Backtest metrics over all 14 days, in GW. Filters above do not "
        "apply here."
    )
    cards = charts.insights(base)
    for row in range(0, len(cards), 3):
        for col, insight in zip(
            st.columns(3), cards[row : row + 3], strict=False
        ):
            with col.container(border=True):
                st.caption(insight.title)
                st.markdown(f"**{insight.value}**")
                st.write(insight.text)
    st.subheader("Backtest error (GW)")
    st.dataframe(
        charts.scorecard(base).style.format(
            {base.label(m): "{:.2f}" for m in base.models}
        ),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Skill vs Seasonal Naive")
    st.caption(
        "How much lower each model's error is than Seasonal Naive's. "
        "Higher is better; below 0 is worse than Seasonal Naive."
    )
    skill = charts.skill_table(base)
    st.dataframe(
        skill.style.format("{:.0%}", subset=skill.columns[1:], na_rep="–"),
        hide_index=True,
        width="stretch",
    )
    st.subheader("Quantile Forecasts")
    st.caption(
        "Weighted quantile loss: lower is better. 80% interval coverage: "
        "closest to 80% is best. Solar is scored on daylight hours only; "
        "Net Load has no Quantile Forecast, since quantiles do not add up "
        "across Buses."
    )
    quantiles = charts.quantile_scorecard(base)
    coverage = quantiles["Metric"].str.contains("coverage")
    columns = [base.label(m) for m in base.quantile_models]
    st.dataframe(
        quantiles.style.format(
            "{:.3f}", subset=pd.IndexSlice[~coverage, columns]
        ).format("{:.0%}", subset=pd.IndexSlice[coverage, columns]),
        hide_index=True,
        width="stretch",
    )
