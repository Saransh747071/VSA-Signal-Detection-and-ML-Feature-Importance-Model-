# VSA Signal Detection & Predictive Power Analysis (BTCUSDT)

Fetches hourly BTCUSDT candle data from Binance's public API, computes Volume Spread Analysis (VSA) signals across five normalized axes, and trains a Random Forest classifier to test whether those VSA signals carry predictive power for short-term forward returns — validated against a majority-class baseline and a threshold-independent ROC-AUC check, not accuracy alone.

## What this does

1. Pulls the most recent 1000 hourly candles for BTCUSDT from Binance (no API key required — public market data endpoint). Raises a clear error if the API response isn't the expected candle list, instead of failing on a confusing downstream parse error.
2. Computes five normalized axis variables per candle: normalized spread, normalized volume, close position within the bar's range, delta-price, and Effort Value (spread × volume).
3. Generates six binary VSA signal flags from those axes: `Bull_Test`, `No_Supply`, `selling_climax`, `Buying_climax`, `upthrust`, `no_demand`.
4. Labels each candle with a forward-looking target: did price move up by more than 0.5% over the next 5 hours (`Target_Bull`).
5. Trains a Random Forest classifier on the six VSA signals to predict the bullish target, and reports:
   - standard classification metrics (precision/recall/F1),
   - accuracy against a majority-class baseline (is the model actually better than guessing the more common outcome?),
   - ROC-AUC (does the model separate the two classes at all, independent of the default 0.5 decision threshold?),
   - feature importance.
6. Plots feature importances and overlays a chosen signal directly on the price chart for visual inspection.

## Result: this is a validated null finding, not a working predictive model

On the current 1000-candle (~41-day) BTCUSDT sample, **ROC-AUC comes out at ~0.46 — at or below random chance.** This means the six VSA signals, as implemented here, do not measurably separate bullish from non-bullish outcomes on this data. Model accuracy matches the majority-class baseline exactly (the model defaults to predicting "not bullish" for every row), confirming there's no exploitable signal for the Random Forest to have picked up in the first place.

This is a real, deliberately checked result — not an oversight. Earlier iterations of this project reported accuracy and feature importance without a baseline or AUC comparison, which would have misrepresented an unremarkable (or actively harmful, under class-weighted variants) model as if it had found something. Adding the baseline/AUC checks and running them honestly is what surfaced this.

**What this does and doesn't mean:**
- It does **not** mean VSA as a methodology is invalid — it means these six specific binary threshold rules, on this specific 41-day hourly BTCUSDT sample, with this specific 5-hour/0.5% forward label, showed no separable signal.
- A larger sample, a different forward window or return threshold, continuous (non-binarized) versions of the signals instead of hard cutoffs, or a different asset/timeframe could plausibly yield a different result. None of that has been tested yet.
- Two of the seven originally-planned signals were consolidated during review: `signal_stopping_volume` was found to be an exact formula duplicate of `Buying_climax` and was removed rather than kept as redundant input.

## Signal definitions used (verified against code)

| Signal | Spread | Volume | Close Position | Interpretation |
|---|---|---|---|---|
| Bull_Test | < 0.7 | < 0.7 | > 0.8 | quiet test of supply, holds up |
| No_Supply | < 0.7 | < 0.7 | 0.45–0.75 | narrow range up-close on low volume — absence of selling |
| selling_climax | > 1.5 | > 2.0 | < 0.3 | panic selling, high effort |
| Buying_climax | > 1.5 | > 2.0 | > 0.7 | aggressive buying, high effort |
| upthrust | > 1.5 | > 1.5 | < 0.35 | false breakout, rejected |
| no_demand | < 0.7 | < 0.7 | > 0.7 | narrow up-close on low volume — absence of buying interest |

All spread/volume values are normalized against a 20-period rolling average. Thresholds are fixed constants set from general VSA convention, not tuned or validated against this specific dataset — see limitations below.

## Setup


No `.env` or credentials needed — Binance's `/api/v3/klines` endpoint used here is public and unauthenticated.

## Known limitations (open, not yet addressed)

- **No separable signal found on the current sample (see Result section above).** This is the headline finding, not a side note — read it before relying on feature importance rankings for anything.
- **Sample size is small.** 1000 hourly candles ≈ 41 days. After the rolling-window warm-up drop and the forward-return label's trailing drop, the effective training set is smaller still, and some signals are designed to fire rarely, meaning very few positive examples for those columns.
- **No walk-forward or cross-validation.** `train_test_split(..., shuffle=False)` gives a single chronological train/test split. This avoids lookahead bias, but one split on a 41-day window is a thin basis for any conclusion, positive or negative.
- **VSA thresholds are not calibrated to this specific asset/timeframe.** The multipliers and close-position cutoffs come from general VSA convention (originally developed for equities/futures, discretionary daily-chart context) and have not been optimized or backtested specifically for hourly BTCUSDT data. This is a plausible contributor to the null result — the signals may simply not be defined correctly for this timeframe.
- **Signals are correlated with each other,** since several share overlapping spread/volume threshold logic differing mainly in close-position direction. Even with a positive result, the Random Forest's default (Gini/MDI) feature importance is known to be unreliable under correlated features — permutation importance would be a more defensible metric if this project is revisited with more data.

## Requirements

See `requirements.txt`. Requires internet access to reach Binance's public API at runtime — no local data file needed.

## License
