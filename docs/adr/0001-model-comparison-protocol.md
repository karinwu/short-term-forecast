# Model comparison protocol

NeuralProphet and the A3T-GCN GNN are compared only through one shared evaluation, under identical conditions:

- Both models forecast truly 24 hours ahead from midnight. NeuralProphet uses `n_forecasts=24`.
- Both use the same 168-hour lookback.
- Both train on MSE. NeuralProphet's default loss is SmoothL1.
- Midnight is measured in UTC. This avoids the daylight-saving gaps and repeated hours of local time, which NeuralProphet's hourly frequency cannot handle.
- Both get the same Optuna trial budget. This applies to trained models only: zero-shot foundation models and Seasonal Naive are not tuned, and the foundation models also run with a 2048-hour lookback (see [ADR 0002](0002-zero-shot-foundation-models.md)).
- Each is trained once and then scored on a 14-day Backtest (Dec 1 to 14, 2019) using MAE, RMSE and Net Load error.

We chose this because the original setup flattered NeuralProphet without saying so. With `n_lags > 0` and `n_forecasts=1`, it was scored on 1-hour-ahead predictions. It was also scored on a single day, and only NeuralProphet was tuned.

## Considered Options

- **Training the GNN on its load/generation balance loss by default.** Rejected because NeuralProphet cannot use a loss that spans several Buses, so the comparison would no longer be like for like. The mixed loss remains available as a config weight (default 0) for a separate experiment.
- **Keeping the original balance metric.** The original metric compared predicted Load with predicted Generation and ignored the actual values. It was replaced by Net Load error, which compares predicted Load minus Generation with the actual Load minus Generation. The old metric pushed forecasts toward Load equal to Generation. That is false for this data, because only solar and wind Generation are modelled.
- **Backtesting on the last days of the year.** Dec 18 to 31 was rejected because Christmas and New Year make it mostly a test of holiday handling, which neither model is set up for.
- **Scoring a single 24-hour forecast.** Rejected because one unusual day decides the winner.
