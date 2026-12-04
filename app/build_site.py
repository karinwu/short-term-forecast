"""
Build the static results page, as the folder of a static Hugging Face Space:

    python app/build_site.py --out dist

writes ``dist/index.html`` and the Space's ``dist/README.md``.
"""

import argparse
import html
import json
import shutil
from pathlib import Path
from string import Template

import pandas as pd
import plotly.io as pio
from plotly.offline import get_plotlyjs_version

import charts

APP_DIR = Path(__file__).resolve().parent
REPO_URL = "https://github.com/karinwu/short-term-forecast"
ADR_URL = f"{REPO_URL}/blob/main/docs/adr/0001-model-comparison-protocol.md"
FOUNDATION_ADR_URL = (
    f"{REPO_URL}/blob/main/docs/adr/0002-zero-shot-foundation-models.md"
)
OPSD_URL = "https://data.open-power-system-data.org/time_series/2020-10-06"
BUS_CHARTS = {
    "forecast": charts.forecast_figure,
    "daily": charts.daily_error_figure,
    "horizon": charts.horizon_error_figure,
}


def _figure_json(fig) -> dict:
    return json.loads(pio.to_json(fig, validate=False))


def figures(results: charts.Results) -> dict:
    """Every chart, per theme, and per Bus where it has one."""
    out = {}
    for theme in charts.THEMES:
        out[theme] = {
            name: {
                bus: _figure_json(make(results, bus, theme))
                for bus in charts.BUS_LABELS
            }
            for name, make in BUS_CHARTS.items()
        }
        out[theme]["trials"] = _figure_json(
            charts.trials_figure(results, theme)
        )
        out[theme]["hparams"] = {
            model: _figure_json(
                charts.hyperparameter_figure(results, model, theme)
            )
            for model in results.trained_models
        }
    return out


def _runs_html(results: charts.Results) -> str:
    """One runs table per model; the page shows the selected one."""
    tables = []
    for model in results.trained_models:
        table = charts.runs_table(results, model)
        columns = [c for c in table.columns if c != "Best"]
        numeric = set(table.select_dtypes("number").columns)
        head = "".join(
            f'<th scope="col" class="{"num" if c in numeric else ""}">'
            f"{html.escape(c)}</th>"
            for c in columns
        )
        rows = []
        for _, row in table.iterrows():
            cells = []
            for c in columns:
                value = row[c]
                if c == "Trial":
                    text = f"{value}" + (" · best" if row["Best"] else "")
                elif isinstance(value, float):
                    text = f"{value:.2f}"
                else:
                    text = html.escape(str(value))
                cls = "num" if c in numeric else ""
                cells.append(f'<td class="{cls}">{text}</td>')
            best = "best-row" if row["Best"] else ""
            rows.append(f'<tr class="{best}">{"".join(cells)}</tr>')
        tables.append(
            f'<div class="table-wrap runs" data-model="{model}"'
            f"{'' if model == results.trained_models[0] else ' hidden'}>"
            f"<table><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )
    return "".join(tables)


def _date(day: str) -> str:
    return pd.Timestamp(day).strftime("%b %-d")


def _table(head: str, rows: list[str], caption: str | None = None) -> str:
    note = f'<p class="note">{caption}</p>' if caption else ""
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
        f"{note}"
    )


def _metric_table(
    table: pd.DataFrame,
    columns: list[str],
    first: str,
    fmt,
    best: str | None = "Best",
) -> tuple[str, list[str]]:
    """Header and rows of a metric table, the best value of each row bold."""
    head = f'<th scope="col">{html.escape(first)}</th>' + "".join(
        f'<th scope="col" class="num">{html.escape(m)}</th>' for m in columns
    )
    rows = []
    for _, row in table.iterrows():
        cells = "".join(
            f'<td class="num{" best" if best and row[best] == m else ""}">'
            f"{fmt(row[m], row['Metric'])}</td>"
            for m in columns
        )
        rows.append(
            f'<tr><th scope="row">{html.escape(row["Metric"])}</th>'
            f"{cells}</tr>"
        )
    return head, rows


def _percent(value) -> str:
    return "–" if pd.isna(value) else f"{value:.0%}".replace("-", "−")


def _scorecard_html(results: charts.Results) -> str:
    models = [results.label(m) for m in results.models]
    cards = "".join(
        f'<div class="insight"><div class="insight-title">'
        f"{html.escape(i.title)}</div>"
        f'<div class="insight-value">{html.escape(i.value)}</div>'
        f"<p>{html.escape(i.text)}</p></div>"
        for i in charts.insights(results)
    )
    errors = _table(
        *_metric_table(
            charts.scorecard(results),
            models,
            "Backtest error (GW)",
            lambda v, _: f"{v:.2f}",
        ),
        "Lowest error in each row in bold.",
    )
    skill = charts.skill_table(results)
    skill_models = [c for c in skill.columns if c != "Metric"]
    skills = _table(
        *_metric_table(
            skill,
            skill_models,
            "Skill vs Seasonal Naive",
            lambda v, _: _percent(v),
            None,
        ),
        "How much lower each model's error is than Seasonal Naive's. Higher "
        "is better; below 0 is worse than Seasonal Naive.",
    )
    quantile = charts.quantile_scorecard(results)
    quantile_models = [results.label(m) for m in results.quantile_models]
    quantiles = _table(
        *_metric_table(
            quantile,
            quantile_models,
            "Score",
            lambda v, metric: (
                f"{v:.0%}" if "coverage" in metric else f"{v:.3f}"
            ),
        ),
        "Weighted quantile loss: lower is better. 80% interval coverage: "
        "the share of hours whose actual falls between the 10% and 90% "
        "quantiles; closest to 80% is best (in bold). Solar is scored on "
        "daylight hours only, since at night every forecast is trivially 0. "
        "Net Load has no Quantile Forecast: quantiles do not add up across "
        "Buses.",
    )
    return (
        f'<div class="insights">{cards}</div>'
        f"{errors}<h3>Skill</h3>{skills}"
        f"<h3>Quantile Forecasts</h3>{quantiles}"
    )


KIND_LABELS = {
    "trained": "trained model",
    "foundation": "Foundation Model",
    "reference": "reference",
}


def _series_css(results: charts.Results) -> str:
    """A swatch colour per model, for light and dark."""
    rules = {
        theme: " ".join(
            f".swatch.{m} {{ background: {t['series'][m]}; }}"
            for m in results.models
        )
        for theme, t in charts.THEMES.items()
    }
    return (
        f"{rules['light']}\n@media (prefers-color-scheme: dark) "
        f"{{ {rules['dark']} }}"
    )


def page(results: charts.Results) -> str:
    p = results.summary["protocol"]
    h = charts.headline(results)
    tiles = "".join(
        f'<div class="tile"><span class="swatch {m}"></span>'
        f'<div class="tile-label">{html.escape(results.label(m))}</div>'
        f'<div class="tile-value">{h["rmse"][m] / 1000:.2f} GW</div>'
        f'<div class="tile-note">{KIND_LABELS[results.kind(m)]}</div></div>'
        for m in results.models
    )
    options = "".join(
        f'<option value="{bus}">{label}</option>'
        for bus, label in charts.BUS_LABELS.items()
    )
    n_trials = results.trials.groupby("model").size().min()
    trained = max(
        m["trained_at"][:10] for m in results.summary["models"].values()
    )
    verdict = (
        f"<strong>{html.escape(results.label(h['best']))}</strong> has "
        f"{h['lower_by']:.0%} lower error than "
        f"{html.escape(results.label(h['rival']))}, the best "
        f"{KIND_LABELS[results.kind(h['rival'])]}"
        + (
            f", and {h['skill']:.0%} lower than Seasonal Naive"
            if h["skill"] is not None
            else ""
        )
        + ", over the 14 Backtest days."
    )
    data = json.dumps(figures(results), separators=(",", ":"))
    plotly_js = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    return Template((APP_DIR / "template.html").read_text()).substitute(
        plotly_js=plotly_js,
        font=charts.FONT,
        series_css=_series_css(results),
        repo_url=REPO_URL,
        adr_url=ADR_URL,
        foundation_adr_url=FOUNDATION_ADR_URL,
        opsd_url=OPSD_URL,
        backtest_from=_date(p["backtest"][0]),
        backtest_to=_date(p["backtest"][1]),
        train_from=_date(p["train"][0]),
        train_to=_date(p["train"][1]),
        validation_from=_date(p["validation"][0]),
        validation_to=_date(p["validation"][1]),
        horizon=p["horizon_hours"],
        lookback=p["lookback_hours"],
        tiles=tiles,
        verdict=verdict,
        options=options,
        scorecard=_scorecard_html(results),
        runs=_runs_html(results),
        model_options="".join(
            f'<option value="{m}">{html.escape(results.label(m))}</option>'
            for m in results.trained_models
        ),
        n_trials=n_trials,
        trained=trained,
        figures=data,
    )


def build(out: Path, results_dir: Path = charts.RESULTS_DIR) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page(charts.load_results(results_dir)))
    shutil.copy(APP_DIR / "space" / "README.md", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
