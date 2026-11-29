# 📊 Short-Term Forecast with MLOps
This repository compares two methods for short-term electricity forecasting: predicting the next 24 hours of German electricity Load and Solar, onshore Wind and offshore Wind Generation, hour by hour.

* **NeuralProphet**: a time-series model that combines trend and daily, weekly and yearly seasonality with an autoregressive neural network. It trains one model per series.
* **A3T-GCN temporal graph neural network**: treats the four series as connected nodes of a graph and forecasts them all at once, using graph convolutions, recurrent units and attention over time.

Both are tuned, trained and scored under the same rules, and every run is tracked with MLflow.

Examples at **[Hugging Face](https://huggingface.co/spaces/karinwu/short-term-forecast)**

# Overview
This project demonstrates how to:

* Structure and organize a data science project within an MLOps pipeline.

* Compare forecasting methods fairly: same data, same forecast horizon, same tuning budget and the same evaluation code.

* Ensure reproducibility and experiment tracking using MLflow, uv and CI.

## Models

### NeuralProphet
`NeuralProphet` is built on PyTorch and combines neural networks with traditional time-series components, inspired by Facebook Prophet and AR-Net. `neuralprophet_model.py` trains one model per Bus with `n_lags=168` and `n_forecasts=24`.

### Temporal Graph Neural Network (A3T-GCN)
`temporalgnn_model.py` is a PyTorch Lightning implementation of the A3T-GCN model, which combines graph convolutional networks (GCN) with temporal attention to capture dependencies between Buses and over time. It forecasts every Bus at once. The batched layer is vendored from PyTorch Geometric Temporal in `a3tgcn.py`. An optional Net Load loss can be weighted in through `configs/temporalgnn.yaml`.

## Data

Hourly MW for Germany in 2019 from [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06) (CC-BY 4.0), as 4 Buses: Load, Solar, Wind Onshore and Wind Offshore. The data is in `data/de_2019.csv`, and `short_term_forecast/data/opsd.py` regenerates it.

| Period | Days (UTC) | Used for |
|---|---|---|
| Train | Jan 1 to Nov 16 | Training during tuning |
| Validation | Nov 17 to Nov 30 | Scoring Optuna trials |
| Backtest | Dec 1 to Dec 14 | Final scores, after retraining on Train + Validation |

Every model forecasts the next 24 hours from each midnight, using the previous 168 hours. Scores are MAE and RMSE per Bus, over all Buses, and on Net Load (Load minus Generation).

`short_term_forecast/data/temporalgnn_data.py` builds the GNN inputs: a fully connected graph of the Buses, weighted by the absolute correlation of their series on training data, per-Bus standardisation, and 168h/24h windows.

## 📈 Results
**[Hugging Face](https://huggingface.co/spaces/karinwu/short-term-forecast)**: interactive charts for every Bus, the scorecard and the tuning history.

![German Net Load, Dec 1 to 14 2019: actual vs 24-hour forecasts of NeuralProphet and the temporal GNN](results/backtest.png)

Each model made a 24-hour forecast from every midnight of Dec 1 to 14 2019, 14 forecasts in all, using only the week of data before each midnight.

| Backtest RMSE (GW) | NeuralProphet | Temporal GNN |
|---|---|---|
| All Buses | **4.07** | 6.64 |
| Net Load (Load minus Generation) | **8.24** | 13.53 |
| Load | **1.70** | 9.18 |
| Solar | **1.17** | 3.46 |
| Wind onshore | **7.73** | 8.79 |
| Wind offshore | **1.53** | 1.67 |

## Conclusion
🏆 **NeuralProphet is the clear winner.** Its error is 39% lower over all Buses, and it is more accurate on every Bus. The gap is largest on Load (5x) and Solar (3x), the two series with a strong daily rhythm. On Wind, the two are close.

### Why the graph neural network falls behind
These are diagnoses from the results and the code. They have not yet been tested one by one, for example by removing a single cause and re-running the comparison.

1. **It does not know what time it is.** NeuralProphet models daily and weekly seasonality explicitly, tied to the clock. The GNN only sees the past 168 hourly MW values, with no hour-of-day, weekday or holiday input. Also, the A3T-GCN layer (as implemented upstream in PyTorch Geometric Temporal) runs every input hour from the same empty hidden state instead of carrying state from hour to hour, so the order of the hours reaches the model only through one attention weight per position. The result is a forecast that misses the daily shape:
   * Within each day, NeuralProphet's forecasts correlate 0.98 with the actual Load and Solar. The GNN's correlate 0.63 for Load and 0.32 for Solar.
   * The GNN's Solar forecast peaks at 14:00 UTC on average, three hours after the real peak at 11:00.
   * The GNN's Load error rises from 4.5 GW in the first 6 hours of a forecast to over 10 GW in the afternoon. NeuralProphet's stays between 1.2 and 1.5 GW.
2. **One set of weights for very different series.** The GNN shares its weights across all four Buses: Load, Solar (zero every night) and two Wind series. NeuralProphet fits a separate model to each, with its own seasonality.
3. **The graph has little to offer here.** Graph networks shine when many locations influence each other, like hundreds of road sensors in traffic forecasting, the setting A3T-GCN was designed for. Here there are 4 national totals in one country, connected only by how they correlate, so there is little spatial structure for the graph convolution to use.
4. **It is not a tuning problem.** The GNN's best tuning trial (6.3 GW validation RMSE) is worse than NeuralProphet's worst (5.0 GW).

### Where neither method wins
Wind depends on the weather, and neither model is given weather forecasts. Both start the day accurate, because the last known value carries over, and both drift as the day goes on: onshore Wind error grows from about 2.4 to 8 GW for NeuralProphet and from 3.8 to 8.7 GW for the GNN.

### What could close the gap
Adding hour-of-day and weekday inputs, carrying the GNN's hidden state across hours, and adding weather forecasts as inputs to both models. Testing each change separately would show which of the causes above matters most.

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

`results/` is committed. When `main` changes, GitHub Actions rebuilds the results page and publishes it to a free static Hugging Face Space once CI passes. To preview it, or to explore the results in a Streamlit app with filters by Bus, model and day, run locally:

```bash
uv run --group app python app/build_site.py --out dist   # open dist/index.html
uv run --group app streamlit run app/streamlit_app.py
```

Each model is tuned with Optuna (10 trials by default, `--n-trials`), and every trial is logged to MLflow. The best hyperparameters are then trained once and scored on the Backtest. The rules that keep the comparison fair are in [docs/adr/0001-model-comparison-protocol.md](docs/adr/0001-model-comparison-protocol.md), and the terms are defined in [GLOSSARY.md](GLOSSARY.md).

## 🔄 MLOps: MLFlow Tracker

`short_term_forecast/mlflow_tracker.py` wraps MLflow tracking. [configs/tracker.yaml](configs/tracker.yaml) lists what to log, and one call logs it all:

* Optuna trials: parameters and validation metrics.
* Final runs: code, environment (`pyproject.toml`, `uv.lock`), model, metrics, parameters, loss weights and the Backtest forecasts.

`stf export` copies every trial's hyperparameters and validation errors into `results/trials.csv`. The results page shows them in its **Experiment tracking (MLflow)** section: validation RMSE per trial, a parallel-coordinates chart that traces each trial from its hyperparameters to its error (drag along an axis to filter, as in MLflow's compare view), and a table of every run with the best one marked. To browse the full MLflow UI locally, run `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.

