# 📊 Short-Term Forecast with MLOps
This repository compares methods for short-term electricity forecasting: predicting the next 24 hours of German electricity Load and Solar, onshore Wind and offshore Wind Generation, hour by hour.

* **NeuralProphet**: a time-series model that combines trend and daily, weekly and yearly seasonality with an autoregressive neural network. It trains one model per series.
* **A3T-GCN temporal graph neural network**: treats the four series as connected nodes of a graph and forecasts them all at once, using graph convolutions, recurrent units and attention over time.
* **Chronos-2 and TimesFM 2.5**: pretrained time series Foundation Models, used zero-shot (no training, no fine-tuning). They also give Quantile Forecasts: the 10% to 90% range of where each hour will land.
* **Seasonal Naive**: the same hour one week earlier. The reference every other model must beat.

All are scored under the same rules, and every run is tracked with MLflow.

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

### Foundation Models: Chronos-2 and TimesFM 2.5
Pretrained time series foundation models with free (Apache-2.0) weights, used **zero-shot**: no fine-tuning and no Optuna tuning. Each is scored with a 168h and a 2048h Lookback and gives Quantile Forecasts (10% to 90%) for every Bus. Fine-tuning is deliberately left out. It would make them trained models that need the same tuning budget as NeuralProphet and the GNN, so it is a separate experiment, worth running only if zero-shot loses in a pattern we can point to.

Their unit tests use a stub that returns fixed quantiles, so CI never downloads model weights. One opt-in test loads the real Chronos-2 (`pytest -m slow`). Run it after upgrading a model package.

### Seasonal Naive
The reference every model is measured against: each hour equals the same hour one week earlier. Its Quantile Forecasts add the 10% to 90% quantiles of its errors over the previous 4 weeks.

The reasoning behind all of these decisions, including why Net Load has no quantiles and why Solar's quantile scores use daylight hours only, is in [docs/adr/0002-zero-shot-foundation-models.md](docs/adr/0002-zero-shot-foundation-models.md).

## Data

Hourly MW for Germany in 2019 from [Open Power System Data](https://data.open-power-system-data.org/time_series/2020-10-06) (CC-BY 4.0), as 4 Buses: Load, Solar, Wind Onshore and Wind Offshore. The data is in `data/de_2019.csv`, and `short_term_forecast/data/opsd.py` regenerates it.

| Period | Days (UTC) | Used for |
|---|---|---|
| Train | Jan 1 to Nov 16 | Training during tuning |
| Validation | Nov 17 to Nov 30 | Scoring Optuna trials |
| Backtest | Dec 1 to Dec 14 | Final scores, after retraining on Train + Validation |

Every model forecasts the next 24 hours from each midnight, using the previous 168 hours; each Foundation Model is also scored using the previous 2048 hours. Scores are MAE and RMSE per Bus, over all Buses, and on Net Load (Load minus Generation), and Skill: how much lower a model's error is than Seasonal Naive's. Quantile Forecasts are also scored with weighted quantile loss and 80% interval coverage, per Bus and over all Buses.

`short_term_forecast/data/temporalgnn_data.py` builds the GNN inputs: a fully connected graph of the Buses, weighted by the absolute correlation of their series on training data, per-Bus standardisation, and 168h/24h windows.

## 📈 Results
**[Hugging Face](https://huggingface.co/spaces/karinwu/short-term-forecast)**: interactive charts for every Bus, the scorecard and the tuning history.

![German Net Load, Dec 1 to 14 2019: actual vs 24-hour forecasts of the best model of each kind](results/backtest.png)

Each model made a 24-hour forecast from every midnight of Dec 1 to 14 2019, 14 forecasts in all, using only the data before each midnight: the week before (a 168h Lookback), or for the second run of each Foundation Model, the 2048 hours before.

| Backtest RMSE (GW) | NeuralProphet | Temporal GNN | Chronos-2 (168h) | Chronos-2 (2048h) | TimesFM 2.5 (168h) | TimesFM 2.5 (2048h) | Seasonal Naive |
|---|---|---|---|---|---|---|---|
| All Buses | 4.07 | 6.64 | **3.86** | 3.93 | 4.19 | 4.56 | 7.65 |
| Net Load (Load minus Generation) | **8.24** | 13.53 | 8.27 | 8.27 | 8.62 | 9.43 | 15.70 |
| Load | 1.70 | 9.18 | 1.95 | **1.19** | 1.97 | 2.03 | 2.05 |
| Solar | 1.17 | 3.46 | 1.25 | **0.90** | 1.03 | 0.99 | 1.77 |
| Wind onshore | 7.73 | 8.79 | **7.22** | 7.57 | 7.94 | 8.72 | 14.82 |
| Wind offshore | 1.53 | 1.67 | 1.49 | **1.45** | 1.51 | 1.45 | 2.59 |

| Quantile Forecasts, all Buses | Chronos-2 (168h) | Chronos-2 (2048h) | TimesFM 2.5 (168h) | TimesFM 2.5 (2048h) | Seasonal Naive |
|---|---|---|---|---|---|
| Weighted quantile loss (lower is better) | 0.075 | **0.071** | 0.081 | 0.085 | 0.145 |
| 80% interval coverage (80% is ideal) | 83% | 78% | 86% | **80%** | 72% |

## Conclusion
🏆 **A Foundation Model with no training at all matches the tuned NeuralProphet.** Chronos-2, used zero-shot, has the lowest RMSE over all Buses (3.86 GW, 5% below NeuralProphet), and the two are tied on Net Load (8.27 vs 8.24 GW). Every model beats Seasonal Naive; the best by 49%. On 14 days, differences of a few percent are within day-to-day noise: Chronos-2 had the lower Net Load error on 8 of the 14 days.

* **A longer Lookback helps the steady series and not Wind.** With 2048 hours instead of 168, Chronos-2's error falls 39% on Load and 28% on Solar, making it the best model on both by a clear margin (Load 1.19 vs NeuralProphet's 1.70 GW). It rises 5% on onshore Wind, which dominates the all-Bus RMSE, so the all-Bus figure barely moves. TimesFM 2.5 gets worse overall with 2048 hours.
* **Chronos-2 beats TimesFM 2.5** at both Lookbacks, and its Quantile Forecasts are the best: the lowest weighted quantile loss, with 10% to 90% intervals that contain the actual 78% of the time, close to the 80% they promise. TimesFM 2.5 at 168h is too cautious (86%); Seasonal Naive's intervals are too narrow (72%).
* **Onshore Wind is everyone's largest error** (7.2 GW at best). No model is given weather forecasts, so this is where better inputs would help most.

The published pretraining data of Chronos-2 and TimesFM 2.5 contains no German grid data, but parts of it are not published, so a Backtest on data after their training cutoff would make this result firmer. Why the models run zero-shot, and the other decisions behind this comparison, are in [docs/adr/0002-zero-shot-foundation-models.md](docs/adr/0002-zero-shot-foundation-models.md).

### Why the graph neural network falls behind
NeuralProphet beats the GNN on every Bus: 39% lower error over all Buses, 5x on Load and 3x on Solar. These are diagnoses from the results and the code. They have not yet been tested one by one, for example by removing a single cause and re-running the comparison.

1. **It does not know what time it is.** NeuralProphet models daily and weekly seasonality explicitly, tied to the clock. The GNN only sees the past 168 hourly MW values, with no hour-of-day, weekday or holiday input. Also, the A3T-GCN layer (as implemented upstream in PyTorch Geometric Temporal) runs every input hour from the same empty hidden state instead of carrying state from hour to hour, so the order of the hours reaches the model only through one attention weight per position. The result is a forecast that misses the daily shape:
   * Within each day, NeuralProphet's forecasts correlate 0.98 with the actual Load and Solar. The GNN's correlate 0.63 for Load and 0.32 for Solar.
   * The GNN's Solar forecast peaks at 14:00 UTC on average, three hours after the real peak at 11:00.
   * The GNN's Load error rises from 4.5 GW in the first 6 hours of a forecast to over 10 GW in the afternoon. NeuralProphet's stays between 1.2 and 1.5 GW.
2. **One set of weights for very different series.** The GNN shares its weights across all four Buses: Load, Solar (zero every night) and two Wind series. NeuralProphet fits a separate model to each, with its own seasonality.
3. **The graph has little to offer here.** Graph networks shine when many locations influence each other, like hundreds of road sensors in traffic forecasting, the setting A3T-GCN was designed for. Here there are 4 national totals in one country, connected only by how they correlate, so there is little spatial structure for the graph convolution to use.
4. **It is not a tuning problem.** The GNN's best tuning trial (6.3 GW validation RMSE) is worse than NeuralProphet's worst (5.0 GW).

### Where no model wins
Wind depends on the weather, and no model is given weather forecasts. They start the day accurate, because the last known value carries over, and drift as the day goes on: onshore Wind error grows from about 2.4 to 8 GW for NeuralProphet and from 3.8 to 8.7 GW for the GNN.

### What could close the gap
For the GNN: hour-of-day and weekday inputs, and carrying its hidden state across hours. For every model: weather forecasts as inputs. Chronos-2 takes future-known inputs like these natively, so it is the cheapest place to try them. Testing each change separately would show which of the causes above matters most.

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
uv run stf train --model chronos2_2048   # score an untrained model (no tuning)
uv run stf all                           # every model, then export
uv run stf export                        # write results/ from the latest MLflow runs
```

`results/` is committed. When `main` changes, GitHub Actions rebuilds the results page and publishes it to a free static Hugging Face Space once CI passes. To preview it, or to explore the results in a Streamlit app with filters by Bus, model and day, run locally:

```bash
uv run --group app python app/build_site.py --out dist   # open dist/index.html
uv run --group app streamlit run app/streamlit_app.py
```

Each trained model is tuned with Optuna (10 trials by default, `--n-trials`), and every trial is logged to MLflow. The best hyperparameters are then trained once and scored on the Backtest. Seasonal Naive and the Foundation Models have nothing to tune: they are scored on the Validation days and the Backtest in one run each. The first run of a Foundation Model downloads its weights from Hugging Face (Chronos-2 and TimesFM 2.5, both Apache-2.0, pinned to a revision). The rules that keep the comparison fair are in [docs/adr/0001-model-comparison-protocol.md](docs/adr/0001-model-comparison-protocol.md), and the terms are defined in [GLOSSARY.md](GLOSSARY.md).

## 🔄 MLOps: MLFlow Tracker

`short_term_forecast/mlflow_tracker.py` wraps MLflow tracking. [configs/tracker.yaml](configs/tracker.yaml) lists what to log, and one call logs it all:

* Optuna trials: parameters and validation metrics.
* Final runs of trained models: code, environment (`pyproject.toml`, `uv.lock`), model, metrics, parameters, loss weights and the Backtest forecasts.
* Runs of untrained models (Seasonal Naive and the Foundation Models): code, environment, Validation and Backtest metrics, parameters (for a Foundation Model, its Hugging Face id, pinned revision and Lookback) and the Backtest forecasts with their quantiles.

`stf export` copies every trial's hyperparameters and validation errors into `results/trials.csv`. The results page shows them in its **Experiment tracking (MLflow)** section: validation RMSE per trial, a parallel-coordinates chart that traces each trial from its hyperparameters to its error (drag along an axis to filter, as in MLflow's compare view), and a table of every run with the best one marked. To browse the full MLflow UI locally, run `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`.
