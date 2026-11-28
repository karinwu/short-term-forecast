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
A series of 24-hour forecasts, one starting at each midnight over the last 14 days, each scored against what actually happened.
_Avoid_: Test set, holdout, validation

**Model Comparison**:
Scoring every forecasting model with the same evaluation, on the same Buses and the same hours, so that the scores can be compared directly.
_Avoid_: Benchmark, leaderboard
