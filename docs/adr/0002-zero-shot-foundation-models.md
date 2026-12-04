# Zero-shot Time Series Foundation Models and Quantile Forecasts

Chronos-2 and TimesFM 2.5 join the Model Comparison as zero-shot models: they use their pretrained weights as published, with no fine-tuning and no Optuna tuning. Both have Apache-2.0 code and weights, so the comparison uses only freely usable models. A Seasonal Naive forecast (same hour one week earlier) is added as the reference every model's Skill is measured against.

## No fine-tuning

We start zero-shot. Fine-tuning would turn a foundation model into a trained model, and ADR 0001 would then require the same Optuna budget and Validation-based selection as NeuralProphet and the GNN. That makes fine-tuning a separate experiment, worth doing only if zero-shot loses to NeuralProphet in a pattern we can point to, such as a consistent bias on one Bus.

ADR 0001's "same tuning budget" rule therefore applies to trained models only. Zero-shot models and Seasonal Naive have no hyperparameters to tune. They are still scored on the Validation days, so they appear next to the trained models there too.

## Lookback: 168h for trained models, 168h and 2048h for foundation models

NeuralProphet and the GNN keep the 168h lookback. Each foundation model is scored twice, at 168h and at 2048h (about 12 weeks), and both appear on the Scorecard as separate entries. In both cases, every forecast uses only hours before its midnight.

A trained model learns from the whole year through training; a zero-shot model's only information is its context window. At 168h a foundation model sees one week of data, while the trained models have effectively seen 46. Giving it 2048h narrows that gap rather than giving it an advantage. Scoring both lookbacks measures what the 168h rule costs instead of arguing about it.

We did not move the trained models to 2048h. Each training example would need 2048h of history before its target day, so no target before about March 25 could be used. That would drop January to March, the only winter data before the December Backtest, and cut training examples from about 7,500 to about 5,600. It would also make NeuralProphet's autoregressive input and the GNN's sequence 12 times longer.

## Quantile Forecasts

- **Which models.** The foundation models give Quantile Forecasts natively. Seasonal Naive gets empirical ones: for each Bus and each hour ahead (1 to 24), the 10% to 90% quantiles of its errors over the 4 weeks before each midnight are added to its point forecast. NeuralProphet and the GNN stay point forecasts. Giving NeuralProphet quantiles would change its training loss, and with it the point forecast it is already scored on.
- **Levels.** 10%, 20%, ... 90%, sorted so they rise with the level and clipped at 0 MW. A foundation model's point forecast, used for MAE and RMSE, is its median. Chronos-2 forecasts the 4 Buses of one midnight jointly; TimesFM 2.5 forecasts each on its own.
- **Scores.** Weighted quantile loss (pinball loss averaged over the 9 levels, divided by the total actual MW) and 80% interval coverage (the share of hours where the actual falls between the 10% and 90% quantiles; 80% is the target). Both are reported per Bus, for Load and every Generation Bus alike, and pooled over all Buses. The pooled figures are dominated by Load, the largest series, so the per-Bus rows are the ones to read.
- **No quantiles for Net Load.** Quantiles do not add or subtract across Buses: the 90% quantile of Load minus the 10% quantile of Wind is not the 90% quantile of Net Load, because the errors are correlated. Net Load stays a point forecast: median Load minus median Generation.
- **Solar: daylight hours only.** At night the actual Solar and every quantile are 0, so each night hour would count as covered and would add nothing to the loss. That inflates Solar's coverage and lowers its loss without any skill. Solar's weighted quantile loss and coverage are computed over daylight hours only (hours where the actual or any quantile is above 0). Its MAE and RMSE stay over all hours, as for every other Bus.

## Testing

Unit tests replace each foundation model with a stub that returns fixed quantiles of the right shape, so CI never downloads model weights. The stubbed tests check this project's code: that each forecast sees only hours before its midnight, the output shapes, the median as the point forecast, and the quantile scores. How well the real models forecast is what the Backtest measures. One opt-in test, marked `slow` and skipped by default, loads the real Chronos-2 (`amazon/chronos-2`, 120M parameters; no smaller Chronos-2 checkpoint is published) and makes one forecast. It already caught one thing stubs cannot: Chronos-2's quantile levels can cross by a few dozen MW, so the forecasts sort them. Run it with `pytest -m slow` after upgrading a foundation model package.

## Considered Options

- **Moirai 2 and Toto 1.0.** Rejected: both force an older torch than this project's lock, and Moirai 2's weights are licensed for non-commercial research only.
- **TiRex.** Rejected: its license requires a "Built with technology from NXAI" notice and limits commercial use by revenue, and a third foundation model added little to the comparison.
- **TimesFM 3.0, TiRex-2 and Toto 2.0.** Rejected: TimesFM 3.0's weights are non-commercial, TiRex-2 needs numpy 2 (NeuralProphet holds numpy below 2), and Toto 2.0 needs Python 3.12.
- **Pretraining leakage.** The published pretraining lists of Chronos-2 and TimesFM 2.5 contain no German grid data, and the only global weather set in them (ERA5) ends in 2018. Parts of the corpora are not published, so the Scorecard says so. A second Backtest on data after the models' training cutoff is left for later.
