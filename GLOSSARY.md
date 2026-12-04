# Short-Term Forecast

Forecasting hourly electricity load and generation across a small power network, and comparing how well different forecasting models do it.

## Language

### Network

**Bus**:
A node in the power network that has one hourly MW series to forecast.
_Avoid_: Node (except when talking about the graph model itself), site, station

**Bus Type**:
Whether a Bus consumes power (load) or produces it (generation).
_Avoid_: Node type, kind

**Generation Source**:
What a Generation Bus produces power from: solar, onshore wind or offshore wind. A Load Bus has no Generation Source.
_Avoid_: Fuel, technology, plant type

**Load**:
Electricity consumed at a Bus, in MW.
_Avoid_: Demand, consumption

**Generation**:
Electricity produced at a Bus, in MW.
_Avoid_: Supply, production

**Net Load**:
Load minus Generation over the same hour: the part of the Load that the Generation being forecast does not cover.
_Avoid_: Balance, residual load, imbalance

### Forecasting

**Forecast Horizon**:
How far ahead a forecast reaches: always the next 24 hours, at hourly resolution.
_Avoid_: Prediction window, lookahead

**Backtest**:
A series of 24-hour forecasts, one starting at each midnight (UTC) over 14 days, each scored against what actually happened.
_Avoid_: Test set, holdout, validation

**Model Comparison**:
Scoring every forecasting model with the same evaluation, on the same Buses and the same hours, so that the scores can be compared directly.
_Avoid_: Benchmark, leaderboard

**Foundation Model**:
A forecasting model pretrained on many unrelated time series and used here as published, without any training on this project's data. It forecasts a **Bus** from its recent history alone.
_Avoid_: TSFM (in prose), pretrained model, zero-shot model

**Lookback**:
How many hours before a forecast's midnight a model reads to make that forecast: 168 for every model, and also 2048 for each **Foundation Model**.
_Avoid_: Context, context length, history window, n_lags

**Seasonal Naive**:
The reference forecast: each hour of the **Forecast Horizon** takes the actual value of the same hour one week earlier. Every other model is judged by how much it beats it.
_Avoid_: Baseline model, persistence, dummy model

**Skill**:
How much a model's error is below that of **Seasonal Naive**, as a share of Seasonal Naive's error. Zero means no better than Seasonal Naive; negative means worse.
_Avoid_: Improvement, uplift, lift

**Quantile Forecast**:
A forecast that gives, for each hour of a **Bus**, the values the actual should fall below with probability 10%, 20%, ... 90%, rather than a single value. Never made for **Net Load**.
_Avoid_: Probabilistic forecast, prediction interval, uncertainty band

**Scorecard**:
The table of **Backtest** errors and **Skill** for every model in the **Model Comparison**, per **Bus**, over all Buses and on **Net Load**.
_Avoid_: Leaderboard, results table
