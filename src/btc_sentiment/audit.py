"""Full-calendar distributions and explicit missing-text coverage indicators."""
import pandas as pd

from .config import calendar


def longest_missing_period(daily):
    longest, current, best_start, best_end, current_start = 0, 0, None, None, None
    for day, missing in daily.sentiment_missing.items():
        if missing:
            if not current:
                current_start = day
            current += 1
            if current > longest:
                longest, best_start, best_end = current, current_start, day
        else:
            current = 0
    return {"days": longest,
            "start": str(best_start.date()) if best_start is not None else None,
            "end": str(best_end.date()) if best_end is not None else None}


def coverage(tweets, market, config):
    expected = calendar(config)
    # Zero is an observed count of retained records, never an imputed sentiment score.
    counts = tweets.groupby("date").size().reindex(expected, fill_value=0)
    created = tweets.groupby("creation_date").size().reindex(expected, fill_value=0)
    daily = pd.DataFrame({"tweet_count": counts, "creation_date_tweet_count": created})
    daily["sentiment_missing"] = daily.tweet_count.eq(0)
    daily["market_missing"] = ~daily.index.isin(market.index)
    daily["decision_time_utc"] = daily.index + pd.Timedelta(days=1)
    daily["forecast_date"] = daily.index + pd.Timedelta(days=1)
    # Availability day t can inform a decision strictly after t closes (for t+1).
    monthly = daily.resample("MS").agg(
        tweet_count=("tweet_count", "sum"),
        days_with_tweets=("sentiment_missing", lambda s: int((~s).sum())),
        days_missing_tweets=("sentiment_missing", "sum"))
    yearly = daily.resample("YS").agg(
        tweet_count=("tweet_count", "sum"),
        days_with_tweets=("sentiment_missing", lambda s: int((~s).sum())),
        days_missing_tweets=("sentiment_missing", "sum"))
    for frame in [monthly, yearly]:
        frame["missing_tweet_days_percent"] = 100 * frame.days_missing_tweets / (frame.days_with_tweets + frame.days_missing_tweets)
    summary = {
        "calendar_days": len(daily), "days_with_tweets": int((~daily.sentiment_missing).sum()),
        "days_missing_tweets": int(daily.sentiment_missing.sum()),
        "missing_tweet_days_percent": float(daily.sentiment_missing.mean() * 100),
        "longest_consecutive_missing_period": longest_missing_period(daily),
        "daily_tweet_count_all_calendar_days": {
            "mean": float(counts.mean()), "median": float(counts.median()),
            "minimum": int(counts.min()), "maximum": int(counts.max())},
        "monthly": [{"month": str(day.date())[:7], **{k: float(v) if k.endswith("percent") else int(v) for k, v in row.items()}}
                    for day, row in monthly.iterrows()],
        "yearly": [{"year": day.year, **{k: float(v) if k.endswith("percent") else int(v) for k, v in row.items()}}
                   for day, row in yearly.iterrows()],
        "alignment": "Day t contains records available in [t 00:00 UTC, (t+1) 00:00 UTC). Decision at (t+1) 00:00 UTC may use day t market OHLCV and text; forecast date is t+1. No prediction target is constructed.",
    }
    # Full research calendar retains every market date, plus flags missing market rows.
    if market.index.duplicated().any():
        raise ValueError("Cannot align market data containing duplicate dates")
    aligned = daily.join(market, how="left")
    return daily, monthly, yearly, aligned, summary
