"""
Build the static results page and the two Hugging Face Space folders:

    python app/build_site.py --out dist

writes ``dist/static`` (the static Space: one index.html) and
``dist/streamlit`` (the Streamlit Space: app, results and Space files).
"""

import argparse
import html
import json
import shutil
import subprocess
from pathlib import Path
from string import Template

import pandas as pd
import plotly.io as pio
from plotly.offline import get_plotlyjs_version

import charts

APP_DIR = Path(__file__).resolve().parent
REPO_URL = "https://github.com/karinwu/short-term-forecast"
APP_URL = "https://huggingface.co/spaces/karinwu/short-term-forecast-app"
ADR_URL = f"{REPO_URL}/blob/main/docs/adr/0001-model-comparison-protocol.md"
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
    return out


def _date(day: str) -> str:
    return pd.Timestamp(day).strftime("%b %-d")


def _scorecard_html(results: charts.Results) -> str:
    table = charts.scorecard(results)
    models = [results.label(m) for m in results.models]
    head = "".join(
        f'<th scope="col" class="num">{html.escape(m)} (GW)</th>'
        for m in models
    )
    body = []
    for _, row in table.iterrows():
        cells = "".join(
            f'<td class="num{" best" if row["Lower error"] == m else ""}">'
            f"{row[m]:.2f}</td>"
            for m in models
        )
        body.append(
            f'<tr><th scope="row">{html.escape(row["Metric"])}</th>{cells}'
            f'<td class="lower">{html.escape(row["Lower error"])}</td></tr>'
        )
    return (
        '<div class="table-wrap"><table><thead><tr>'
        f'<th scope="col">Backtest metric</th>{head}'
        '<th scope="col" class="lower">Lower error</th></tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def page(results: charts.Results) -> str:
    p = results.summary["protocol"]
    h = charts.headline(results)
    tiles = "".join(
        f'<div class="tile"><span class="swatch {m}"></span>'
        f'<div class="tile-label">{html.escape(results.label(m))}</div>'
        f'<div class="tile-value">{h["rmse"][m] / 1000:.1f} GW</div>'
        f'<div class="tile-note">RMSE over all Buses</div></div>'
        for m in results.models
    )
    options = "".join(
        f'<option value="{bus}">{label}</option>'
        for bus, label in charts.BUS_LABELS.items()
    )
    n_trials = results.trials.groupby("model").size().min()
    trained = min(
        m["trained_at"][:10] for m in results.summary["models"].values()
    )
    data = json.dumps(figures(results), separators=(",", ":"))
    plotly_js = f"https://cdn.plot.ly/plotly-{get_plotlyjs_version()}.min.js"
    return Template((APP_DIR / "template.html").read_text()).substitute(
        plotly_js=plotly_js,
        font=charts.FONT,
        repo_url=REPO_URL,
        app_url=APP_URL,
        adr_url=ADR_URL,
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
        best=html.escape(results.label(h["best"])),
        other=html.escape(results.label(h["other"])),
        lower_by=f"{h['lower_by']:.0%}",
        options=options,
        scorecard=_scorecard_html(results),
        n_trials=n_trials,
        trained=trained,
        figures=data,
    )


def build(out: Path, results_dir: Path = charts.RESULTS_DIR) -> None:
    results = charts.load_results(results_dir)

    static = out / "static"
    static.mkdir(parents=True, exist_ok=True)
    (static / "index.html").write_text(page(results))
    shutil.copy(APP_DIR / "spaces" / "static" / "README.md", static)

    streamlit = out / "streamlit"
    if streamlit.exists():
        shutil.rmtree(streamlit)
    shutil.copytree(APP_DIR / "spaces" / "streamlit", streamlit)
    for name in ("charts.py", "streamlit_app.py"):
        shutil.copy(APP_DIR / name, streamlit)
    shutil.copytree(APP_DIR / ".streamlit", streamlit / ".streamlit")
    shutil.copytree(results_dir, streamlit / "results")
    # The app group of uv.lock, pinned, without the forecasting package.
    subprocess.run(
        [
            "uv", "export", "--only-group", "app", "--no-hashes",
            "--no-annotate", "--no-header", "--frozen",
            "-o", str(streamlit / "requirements.txt"),
        ],
        check=True,
        cwd=APP_DIR.parent,
        stdout=subprocess.DEVNULL,
    )  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("dist"))
    build(parser.parse_args().out)


if __name__ == "__main__":
    main()
