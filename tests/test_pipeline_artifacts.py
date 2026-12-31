"""Integration checks use only the actual downloaded and processed records."""
import json
from pathlib import Path

import pandas as pd
import pytest

from btc_sentiment.config import load_config
from btc_sentiment.io import sha256
from btc_sentiment.validate import validate_market, validate_tweets

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def artifacts():
    path = ROOT / "results/data_audit.json"
    if not path.exists():
        pytest.skip("Run scripts/run_phase1.py to enable actual-data integration checks")
    report = json.loads(path.read_text())
    assert report["status"] == "completed", report.get("errors")
    data = ROOT / "data/processed"
    if not (data / "bitcoin_tweets.parquet").exists():
        pytest.skip("Local datasets are excluded from Git; run the pipeline first")
    return report, data, load_config(ROOT / "config/phase1.yaml")


def test_actual_tweet_invariants(artifacts):
    report, folder, config = artifacts
    tweets = pd.read_parquet(folder / "bitcoin_tweets.parquet")
    assert validate_tweets(tweets, config)["passed"]
    assert len(tweets) == report["tweets"]["cleaned_rows"]


def test_actual_market_invariants(artifacts):
    report, folder, config = artifacts
    market = pd.read_parquet(folder / "btc_usd_ohlcv.parquet")
    assert validate_market(market, config) == report["market_validation"]
    assert report["market_validation"]["passed"]


def test_stage_accounting_and_exclusion_ledger(artifacts):
    report, folder, _ = artifacts
    ledger = pd.read_parquet(folder / "tweet_exclusion_ledger.parquet")
    stats = report["tweets"]
    assert len(ledger) == stats["raw_cryptocurrency_rows"]
    remaining = len(ledger)
    for stage in stats["stages"]:
        assert stage["before"] == remaining
        assert stage["before"] - stage["removed"] == stage["remaining"]
        assert stage["removed"] == int(ledger.disposition.eq(stage["stage"]).sum())
        remaining = stage["remaining"]
    assert remaining == stats["cleaned_rows"] == int(ledger.disposition.eq("retained").sum())
    retained = ledger.loc[ledger.disposition.eq("retained")]
    assert not retained.is_quote.any()
    assert not retained.is_retweet.any()


def test_calendar_retention_and_missing_flags(artifacts):
    report, folder, _ = artifacts
    daily = pd.read_csv(folder / "daily_tweet_counts.csv")
    aligned = pd.read_csv(folder / "market_calendar_with_text_coverage.csv")
    assert len(daily) == len(aligned) == 1096
    assert daily.date.is_unique
    assert daily.tweet_count.sum() == report["tweets"]["cleaned_rows"]
    assert (daily.sentiment_missing == daily.tweet_count.eq(0)).all()
    assert not aligned.market_missing.any()
    assert not any("score" in c or "sentiment_label" in c for c in aligned.columns)
    assert int(daily.sentiment_missing.sum()) == report["coverage"]["days_missing_tweets"]


def test_record_availability_precedes_daily_decision(artifacts):
    _, folder, _ = artifacts
    tweets = pd.read_parquet(folder / "bitcoin_tweets.parquet")
    decision = tweets.date + pd.Timedelta(days=1)
    assert tweets.available_at.lt(decision).all()
    assert tweets.created_at.lt(decision).all()
    assert tweets.first_posted_at.lt(decision).all()
    assert (tweets.edited_at.isna() | tweets.edited_at.lt(decision)).all()


def test_artifact_and_source_checksums(artifacts):
    report, _, _ = artifacts
    for item in report["artifacts"]:
        assert sha256(ROOT / item["path"]) == item["sha256"]
    for key in ["tweet_provenance", "market_provenance"]:
        item = report[key]
        assert sha256(ROOT / item["snapshot_path"]) == item["snapshot_sha256"]


def test_earliest_text_duplicate_is_retained(artifacts):
    report, folder, _ = artifacts
    ledger = pd.read_parquet(folder / "tweet_exclusion_ledger.parquet")
    tweets = pd.read_parquet(folder / "bitcoin_tweets.parquet")
    from btc_sentiment.preprocess import clean_text
    raw = pd.read_parquet(ROOT / report["tweet_provenance"]["snapshot_path"])
    removed = ledger.loc[ledger.disposition.eq("unique_normalized_text")]
    keep_times = dict(zip(tweets.text_clean.str.casefold(), tweets.available_at))
    for row in removed.itertuples():
        key = clean_text(raw.iloc[row.source_row].text).casefold()
        assert key in keep_times
        assert keep_times[key] <= row.available_at


def test_mislabelled_quotes_are_not_treated_as_originals(artifacts):
    report, folder, _ = artifacts
    raw = pd.read_parquet(ROOT / report["tweet_provenance"]["snapshot_path"])
    ledger = pd.read_parquet(folder / "tweet_exclusion_ledger.parquet")
    hidden_quotes = ledger.loc[ledger.is_quote & raw.tweet_type.eq("tweet")]
    assert len(hidden_quotes) > 0  # Regression: this source mislabels embedded quotes.
    assert not hidden_quotes.disposition.eq("retained").any()


def test_language_filter_never_retains_confident_non_english(artifacts):
    _, folder, config = artifacts
    tweets = pd.read_parquet(folder / "bitcoin_tweets.parquet")
    confident = tweets.language_probability.ge(config["preprocessing"]["non_english_confidence"])
    assert tweets.loc[confident, "language"].eq("en").all()
