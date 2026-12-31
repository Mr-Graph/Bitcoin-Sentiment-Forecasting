"""Causal market and sentiment transforms on a complete daily UTC calendar."""
import numpy as np
import pandas as pd

MARKET_FORMULAS = {
    "return_1d": "close[t] / close[t-1] - 1 (fractional percentage return)",
    "log_return_1d": "log(close[t]) - log(close[t-1])",
    "return_lag_1d": "return_1d[t-1]",
    "return_lag_2d": "return_1d[t-2]",
    "momentum_7d": "close[t] / close[t-7] - 1",
    "rsi_14d": "100 * gain / (gain + loss), with simple means over the last 14 close changes including t. Flat window: 50. Gains only: 100. Losses only: 0.",
    "return_volatility_20d": "Sample std (ddof=1) of 20 trailing return_1d values through t, without annualization",
    "volume_change_1d": "volume[t] / volume[t-1] - 1. Undefined if prior volume is zero.",
    "price_vs_sma_7d": "close[t] / trailing mean(close, 7 calendar bars through t) - 1",
    "price_vs_sma_20d": "close[t] / trailing mean(close, 20 calendar bars through t) - 1",
}
RAW_SENTIMENT_FORMULAS = {
    "mean_sentiment": "Phase 2 daily mean across successfully scored tweets",
    "std_sentiment": "Phase 2 daily sample std (ddof=1). Missing with fewer than 2 scores.",
    "positive_proportion": "Phase 2 positive class count / successful tweet scores",
    "negative_proportion": "Phase 2 negative class count / successful tweet scores",
    "neutral_proportion": "Phase 2 neutral class count / successful tweet scores",
}
COVERAGE_FORMULAS = {
    "log_tweet_count": "log(1 + source tweet count)",
    "source_text_missing": "1 when source tweet count is zero",
    "sentiment_missing": "1 when successful sentiment score count is zero",
    "dispersion_missing": "1 when original sentiment std is missing",
    "inference_failure_present": "1 when any inference failed that day",
    "collection_uncertain_tweet_count": "Count of tweets whose collection timestamp is unknown",
    "days_since_last_observed_sentiment": "Elapsed calendar days from latest observed mean at or before t. 0 on observed days, -1 before first observation.",
    "no_sentiment_history": "1 before the first observed daily mean",
    "sentiment_change_1d_missing": "1 when mean is absent on t or t-1",
}
STRATEGIES = ("zero", "limited_ffill", "expanding_mean", "native")


def market_features(market):
    close = market.close.astype(float)
    returns = close.pct_change(fill_method=None)
    movement = close.diff()
    gain = movement.clip(lower=0).rolling(14).mean()
    loss = (-movement.clip(upper=0)).rolling(14).mean()
    total = gain + loss
    rsi = (100 * gain / total.where(total.ne(0))).mask(total.eq(0), 50.0)
    previous_volume = market.volume.shift(1)
    return pd.DataFrame({
        "return_1d": returns,
        "log_return_1d": np.log(close).diff(),
        "return_lag_1d": returns.shift(1),
        "return_lag_2d": returns.shift(2),
        "momentum_7d": close.pct_change(7, fill_method=None),
        "rsi_14d": rsi,
        "return_volatility_20d": returns.rolling(20).std(ddof=1),
        "volume_change_1d": market.volume / previous_volume.where(previous_volume.gt(0)) - 1,
        "price_vs_sma_7d": close / close.rolling(7).mean() - 1,
        "price_vs_sma_20d": close / close.rolling(20).mean() - 1,
    })


def sentiment_formulas(settings):
    semantic = {
        **RAW_SENTIMENT_FORMULAS,
        "sentiment_change_1d": "mean_sentiment[t] - mean_sentiment[t-1]. Requires observations on both consecutive UTC days.",
    }
    controls = COVERAGE_FORMULAS.copy()
    minimum = settings["rolling_min_observations"]
    for window in settings["rolling_days"]:
        name = f"sentiment_mean_{window}d"
        semantic[name] = f"Mean of observed daily means on [t-{window - 1}, t]. Requires {minimum} observed days, ignores NaNs."
        controls[name + "_missing"] = f"1 when fewer than {minimum} observed sentiment days exist in the trailing {window} calendar days"
    return semantic, controls


def sentiment_features(daily, settings):
    score = daily.mean_sentiment
    sentiment = daily[list(RAW_SENTIMENT_FORMULAS)].copy()
    sentiment["sentiment_change_1d"] = score.diff()
    for window in settings["rolling_days"]:
        sentiment[f"sentiment_mean_{window}d"] = score.rolling(
            window, min_periods=settings["rolling_min_observations"]
        ).mean()
    dates = daily.index.to_series()
    last_observation = dates.where(score.notna()).ffill()
    age = (dates - last_observation).dt.days.fillna(-1).astype(int)
    coverage = pd.DataFrame({
        "log_tweet_count": np.log1p(daily.tweet_count),
        "source_text_missing": daily.source_text_missing.astype("int8"),
        "sentiment_missing": score.isna().astype("int8"),
        "dispersion_missing": daily.std_sentiment.isna().astype("int8"),
        "inference_failure_present": daily.inference_failure_present.astype("int8"),
        "collection_uncertain_tweet_count": daily.collection_uncertain_tweet_count,
        "days_since_last_observed_sentiment": age,
        "no_sentiment_history": last_observation.isna().astype("int8"),
    })
    for name in sentiment.columns.difference(RAW_SENTIMENT_FORMULAS, sort=False):
        coverage[name + "_missing"] = sentiment[name].isna().astype("int8")
    return sentiment, coverage


def treat_missing(semantic, strategy, settings):
    """Fill each derived predictor from its original history and report its source."""
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown sentiment treatment: {strategy}")
    missing = semantic.isna()
    if strategy == "native":
        return semantic.copy(), missing & False, missing & False
    history = semantic.copy() if strategy == "zero" else (
        semantic.ffill(limit=settings["forward_fill_days"]) if strategy == "limited_ffill"
        else semantic.expanding(min_periods=1).mean().shift(1)
    )
    used_history = missing & history.notna()
    used_fallback = missing & ~used_history
    values = semantic.fillna(history).fillna(settings["fallback_value"])
    return values, used_history, used_fallback
