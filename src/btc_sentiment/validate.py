"""Validate numerical market invariants and historical tweet availability."""
import numpy as np
import pandas as pd

from .config import bounds, calendar
from .timestamps import timestamp_policy_checks

OHLCV = ["open", "high", "low", "close", "volume"]


def validate_market(market, config):
    if not set(OHLCV).issubset(market.columns):
        raise ValueError("Market snapshot lacks required OHLCV columns")
    if not isinstance(market.index, pd.DatetimeIndex) or market.index.tz is None:
        raise ValueError("Market dates must have an explicit timezone")
    if str(market.index.tz) != "UTC":
        raise ValueError("Market dates must be converted to UTC before validation")
    expected = calendar(config)
    values = market[OHLCV].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(values).all(axis=1)
    positive_prices = values[["open", "high", "low", "close"]].gt(0).all(axis=1)
    nonnegative_volume = values.volume.ge(0)
    consistent = (values.high.ge(values[["open", "low", "close"]].max(axis=1))
                  & values.low.le(values[["open", "high", "close"]].min(axis=1)))
    invalid = ~(finite & positive_prices & nonnegative_volume & consistent)
    missing = expected.difference(market.index)
    extra = market.index.difference(expected)
    result = {
        "rows": len(market), "expected_days": len(expected),
        "duplicate_dates": int(market.index.duplicated().sum()),
        "missing_dates": [str(d.date()) for d in missing],
        "unexpected_dates": [str(d) for d in extra],
        "missing_values": {k: int(v) for k, v in values.isna().sum().items()},
        "non_numeric_values": {c: int((market[c].notna() & values[c].isna()).sum()) for c in OHLCV},
        "nonfinite_rows": int((~finite).sum()),
        "nonpositive_price_rows": int((~positive_prices).sum()),
        "negative_or_missing_volume_rows": int((~nonnegative_volume).sum()),
        "inconsistent_ohlc_rows": int((~consistent).sum()),
        "invalid_rows": int(invalid.sum()),
        "invalid_dates": [str(d) for d in market.index[invalid]],
        "non_midnight_utc_rows": int((market.index != market.index.normalize()).sum()),
        "utc_timezone": str(market.index.tz),
        "sorted_dates": bool(market.index.is_monotonic_increasing),
    }
    result["passed"] = bool(len(market) == len(expected) and not missing.size
                            and not extra.size and not result["duplicate_dates"]
                            and not invalid.any() and not result["non_midnight_utc_rows"]
                            and result["sorted_dates"])
    return result


def validate_tweets(tweets, config):
    start, stop = bounds(config)
    checks = {
        "nonempty_dataset": len(tweets) > 0,
        "unique_tweet_ids": not tweets.tweet_id.duplicated().any(),
        "unique_normalized_text": not tweets.text_duplicate_key.duplicated().any(),
        "nonempty_text": tweets.text_clean.str.strip().ne("").all(),
        "availability_not_before_creation": tweets.available_at.ge(tweets.created_at).all(),
        "availability_not_before_collection": (tweets.first_posted_at.isna() | tweets.available_at.ge(tweets.first_posted_at)).all(),
        "availability_not_before_edit": (tweets.edited_at.isna() | tweets.available_at.ge(tweets.edited_at)).all(),
        "creation_within_period": tweets.created_at.between(start, stop, inclusive="left").all(),
        "availability_within_period": tweets.available_at.between(start, stop, inclusive="left").all(),
        "date_matches_availability": tweets.date.eq(tweets.available_at.dt.floor("D")).all(),
        "bitcoin_match": (tweets.btc_ticker_match | tweets.btc_keyword_match).all(),
        "no_source_sentiment_or_engagement": not any(
            "sentiment" in c or c in {"likes", "views", "retweets", "financial_info", "assets"}
            for c in tweets.columns),
        "utc_timestamps": all(str(tweets[c].dt.tz) == "UTC" for c in
                              ["created_at", "first_posted_at", "edited_at", "available_at", "date"]),
    }
    checks.update(timestamp_policy_checks(tweets, config))
    result = {k: bool(v) for k, v in checks.items()}
    result["passed"] = all(result.values())
    return result
