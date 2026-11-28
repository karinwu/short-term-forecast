# 📊 Short-Term Forecast with MLOps
This repository provides a structured and reproducible framework for short-term forecasting projects leveraging MLOps principles.

It focuses on predicting short-term behavioral changes and electricity consumption patterns using advanced time-series and graph-based models.

# 🚀 Overview
This project demonstrates how to:

* Structure and organize a data science project within an MLOps pipeline.

* Implement forecasting models integrating neural, graph-based, and traditional time-series methods.

* Ensure reproducibility, scalability, and experiment tracking using MLflow.

## 📈 Results
**[See the results page](https://huggingface.co/spaces/karinwu/short-term-forecast)**, or explore them in the [interactive app](https://huggingface.co/spaces/karinwu/short-term-forecast-app).

![German Net Load, Dec 1 to 14 2019: actual vs 24-hour forecasts of NeuralProphet and the temporal GNN](results/backtest.png)

Over 14 days of 24-hour forecasts (Dec 1 to 14 2019), NeuralProphet has 39% lower RMSE than the A3T-GCN temporal GNN: 4.1 GW vs 6.6 GW over all Buses, and 8.2 GW vs 13.5 GW on Net Load. NeuralProphet has the lower error on every Bus. The GNN's forecasts follow the daily cycle poorly, which is visible above.

## 🛠️ Setup
Dependencies are managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync                    # create .venv from uv.lock
uv run pytest              # run the tests
uv run ruff check .        # lint
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs
```

## 🔁 Reproduce
```bash
uv run stf data                          # download German 2019 data from OPSD (optional)
uv run stf train --model neuralprophet   # tune, train and score one model
uv run stf train --model temporalgnn
uv run stf all                           # both models, then export
uv run stf export                        # write results/ from the latest MLflow runs
```

`results/` is committed. When it changes on `main`, GitHub Actions deploys both Hugging Face Spaces once CI passes. To preview them locally:

```bash
uv run --group app python app/build_site.py --out dist   # dist/static/index.html
uv run --group app streamlit run app/streamlit_app.py
```

Each model is tuned with Optuna (10 trials by default, `--n-trials`), and every trial is logged to MLflow. The best hyperparameters are then trained once and scored on the Backtest. The rules that keep the comparison fair are in [docs/adr/0001-model-comparison-protocol.md](docs/adr/0001-model-comparison-protocol.md), and the terms are defined in [GLOSSARY.md](GLOSSARY.md).

## 🔄 MLOps: MLFlow Tracker

`short_term_forecast/mlflow_tracker.py` wraps MLflow tracking. [configs/tracker.yaml](configs/tracker.yaml) lists what to log, and one call logs it all:

* Optuna trials: parameters and validation metrics.
* Final runs: code, environment (`pyproject.toml`, `uv.lock`), model, metrics, parameters, loss weights and the Backtest forecasts.

## 🧩 Data

Hourly MW for Germany in 2019 from [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06) (CC-BY 4.0), as 4 Buses: Load, Solar, Wind Onshore and Wind Offshore. The data is in `data/de_2019.csv`, and `short_term_forecast/data/opsd.py` regenerates it.

| Period | Days (UTC) | Used for |
|---|---|---|
| Train | Jan 1 to Nov 16 | Training during tuning |
| Validation | Nov 17 to Nov 30 | Scoring Optuna trials |
| Backtest | Dec 1 to Dec 14 | Final scores, after retraining on Train + Validation |

Every model forecasts the next 24 hours from each midnight, using the previous 168 hours. Scores are MAE and RMSE per Bus, over all Buses, and on Net Load (Load minus Generation).

`short_term_forecast/data/temporalgnn_data.py` builds the GNN inputs: a fully connected graph of the Buses, weighted by the absolute correlation of their series on training data, per-Bus standardisation, and 168h/24h windows.

## 🧠 Models

#### NeuralProphet
`NeuralProphet` is built on PyTorch and combines neural networks with traditional time-series components, inspired by Facebook Prophet and AR-Net. `neuralprophet_model.py` trains one model per Bus with `n_lags=168` and `n_forecasts=24`.

#### Temporal Graph Neural Network (A3T-GCN)
`temporalgnn_model.py` is a PyTorch Lightning implementation of the A3T-GCN model, which combines graph convolutional networks (GCN) with temporal attention to capture dependencies between Buses and over time. It forecasts every Bus at once. The batched layer is vendored from PyTorch Geometric Temporal in `a3tgcn.py`. An optional Net Load loss can be weighted in through `configs/temporalgnn.yaml`.
