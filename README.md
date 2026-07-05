# VSA Signal Detection & Predictive Power Analysis (BTCUSDT)

Fetches hourly BTCUSDT candle data from Binance's public API, computes Volume Spread Analysis (VSA) signals across five normalized axes, and trains a Random Forest classifier to test which VSA signals actually carry predictive power for short-term forward returns.

## What this does

1. Pulls the most recent 1000 hourly candles for BTCUSDT from Binance (no API key required — public market data endpoint).
2. Computes five normalized axis variables per candle: normalized spread, normalized volume, close position within the bar's range, delta-price, and Effort Value (spread x volume).
3. Generates seven binary VSA signal flags from those axes: signal_stopping_volume, Bull_Test, No_Supply, selling_climax, Buying_climax, upthrust, no_demand.
4. Labels each candle with a forward-looking target: did price move up (or down) by more than 0.5% over the next 5 hours.
5. Trains a Random Forest classifier on the seven VSA signals to predict the bullish target, and reports feature importance.
6. Plots feature importances and overlays a chosen signal directly on the price chart for visual inspection.

## Setup

```bash
git clone <your-repo-url>
cd "Technical Quant Models"
pip install -r requirements.txt
python vsa_signal_model.py
```

No .env or credentials needed — Binance's /api/v3/klines endpoint used here is public and unauthenticated.

## Signal definitions used

| Signal | Spread | Volume | Close Position | Interpretation |
|---|---|---|---|---|
| signal_stopping_volume | high | high | near top | large effort, price still pushed up - potential exhaustion |
| Bull_Test | low | low | near top | quiet test of supply, holds up |
| No_Supply | low | low | mid-upper | narrow range up-close on low volume - absence of selling |
| selling_climax | high | high | near bottom | panic selling, high effort |
| Buying_climax | high | high | near top | aggressive buying, high effort |
| upthrust | high | moderate-high | near bottom | false breakout, rejected |
| no_demand | low | low | near top | narrow up-close on low volume - absence of buying interest |

Thresholds (1.5x / 0.7x normalized spread and volume relative to a 20-period rolling average, close position splits at 0.3/0.35/0.45/0.7/0.75/0.8) are fixed constants set from general VSA convention, not tuned or validated against this specific dataset.

## Known limitations (open, not yet addressed)

- Sample size is small for the model being used. 1000 hourly candles is ~41 days. After the rolling-window warm-up drop and the forward-return label's trailing drop, the actual training set is meaningfully smaller. With 7 sparse binary features (several signals are designed to fire rarely, e.g. selling_climax, Buying_climax), expect very few positive examples for the rarer signals. Feature importance rankings from this run should be treated as a proof-of-concept demonstration of the pipeline, not a validated finding about which VSA signals predict BTC moves.
- No walk-forward or cross-validation. train_test_split(..., shuffle=False) gives a single chronological train/test split. This avoids lookahead bias, but one split on a 41-day window is a thin basis for concluding a signal has real predictive power.
- Target_Bear is computed but not used. The model currently only trains on Target_Bull. Target_Bear exists in the labeling function for potential future use but is not wired into train_vsa_model() yet.
- VSA thresholds are not calibrated to this specific asset/timeframe. The multipliers and close-position cutoffs come from general VSA convention (originally developed for equities/futures, discretionary daily-chart context) and have not been optimized or backtested specifically for hourly BTCUSDT data.

## Requirements

See requirements.txt. Requires internet access to reach Binance's public API at runtime — no local data file needed.

## License

MIT (or specify)
