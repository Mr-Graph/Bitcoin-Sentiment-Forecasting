"""Isolated rule tests, not artificial tweets or generated research records."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btc_sentiment.audit import longest_missing_period
from btc_sentiment.config import bounds, calendar, load_config
from btc_sentiment.preprocess import BITCOIN, clean_text, lexical_text, ticker_match, timestamp_stats
from btc_sentiment.validate import validate_market

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return load_config(ROOT / "config/phase1.yaml")


def test_research_bounds_include_leap_day_and_last_day(config):
    start, stop = bounds(config)
    days = calendar(config)
    assert str(start.date()) == "2022-01-01"
    assert str(stop.date()) == "2025-01-01"
    assert len(days) == 1096
    assert pd.Timestamp("2024-02-29", tz="UTC") in days
    assert str(days[-1].date()) == "2024-12-31"


@pytest.mark.parametrize("term", ["Bitcoin", "BTC", "$BTC", "#BTC", "btc/usd", "(bitcoin)"])
def test_bitcoin_token_boundaries_accept(term):
    assert BITCOIN.search(term)


@pytest.mark.parametrize("term", ["WBTC", "BCH", "BTCST", "bitcoinist", "altbitcoin", "BTCC"])
def test_bitcoin_token_boundaries_reject(term):
    assert not BITCOIN.search(term)


def test_keyword_matching_ignores_url_and_handle():
    assert not BITCOIN.search(lexical_text("https://example.org/bitcoin @BTC"))


def test_ticker_metadata_is_exact():
    assert ticker_match(np.array(["ETH", "$btc"]))
    assert not ticker_match(["WBTC", "BTCST"])
    assert not ticker_match(None)


def test_text_cleaning_preserves_financial_tokens_and_negation():
    # Isolated tokens used to verify the cleaning contract, never added to data.
    assert clean_text("  NOT\n $BTC &amp; #BTC -10% 🚀  ") == "NOT $BTC & #BTC -10% 🚀"
    assert clean_text(None) == ""


def test_timestamp_audit_separates_missing_invalid_and_naive():
    values = pd.Series([None, "", "invalid", "2022-01-01", "2022-01-01T03:00:00+03:00"])
    parsed, stats = timestamp_stats(values)
    assert stats["missing"] == 2
    assert stats["unparseable_nonmissing"] == 1
    assert stats["naive_nonmissing"] == 1
    assert parsed.iloc[3] == parsed.iloc[4]


@pytest.mark.parametrize("flags,expected", [([False, False], 0), ([True, True], 2),
                                            ([False, True, True, False, True], 2),
                                            ([False, True, True, True], 3)])
def test_longest_missing_run(flags, expected):
    daily = pd.DataFrame({"sentiment_missing": flags}, index=pd.date_range("2022-01-01", periods=len(flags), tz="UTC"))
    result = longest_missing_period(daily)
    assert result["days"] == expected
    if expected == 0:
        assert result["start"] is None and result["end"] is None


def test_market_validation_detects_independent_failures(config):
    # Numerical invariant fixture only, not source market data or tweet records.
    index = calendar(config)
    valid = pd.DataFrame({"open": 2., "high": 3., "low": 1., "close": 2.5, "volume": 10.}, index=index)
    assert validate_market(valid, config)["passed"]
    broken = valid.copy()
    broken.iloc[0, broken.columns.get_loc("high")] = 0.5
    broken.iloc[1, broken.columns.get_loc("volume")] = -1
    broken.iloc[2, broken.columns.get_loc("close")] = np.inf
    broken.iloc[3, broken.columns.get_loc("open")] = np.nan
    broken = pd.concat([broken.iloc[:-1], broken.iloc[:1]])
    result = validate_market(broken, config)
    assert not result["passed"]
    assert result["duplicate_dates"] == 1
    assert result["missing_dates"] == ["2024-12-31"]
    assert result["inconsistent_ohlc_rows"] >= 1
    assert result["nonfinite_rows"] == 2
    assert result["negative_or_missing_volume_rows"] == 1


def test_market_naive_dates_are_rejected(config):
    frame = pd.DataFrame({c: [1.] for c in ["open", "high", "low", "close", "volume"]}, index=pd.date_range("2022-01-01", periods=1))
    with pytest.raises(ValueError, match="explicit timezone"):
        validate_market(frame, config)
