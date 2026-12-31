"""Timestamp-only fixtures and integration tests on the actual source records."""
import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from btc_sentiment.config import load_config
from btc_sentiment.io import sha256
from btc_sentiment.policy_comparison import missing_intervals
from btc_sentiment.preprocess import preprocess_tweets
from btc_sentiment.sensitivity import ensure_only_timestamp_policy_differs, verify_preservation
from btc_sentiment.timestamps import timestamp_policy, timestamp_policy_checks
from btc_sentiment.validate import validate_tweets

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def configs():
    return (load_config(ROOT / "config/phase1.yaml"),
            load_config(ROOT / "config/phase1_1_retrospective.yaml"))


@pytest.fixture
def timestamp_table():
    # Metadata only: these rows do not contain tweet text or market observations.
    table = pd.DataFrame({
        "created_at": pd.to_datetime(["2022-01-01T22:00Z"] * 3, utc=True),
        "first_posted_at": pd.to_datetime(["2022-01-02T01:00Z", None, None], utc=True),
        "edited_at": pd.to_datetime(["2022-01-02T02:00Z", None, "2022-01-03T03:00Z"], utc=True),
        "timestamp_policy": "retrospective", "collection_time_uncertain": [False, True, True],
        "is_original_tweet": True,
        "alignment_time_basis": ["latest_observed_publication_collection_or_edit",
                                 "publication_only_collection_unknown",
                                 "publication_or_observed_edit_collection_unknown"],
    })
    table["available_at"] = table[["created_at", "first_posted_at", "edited_at"]].max(axis=1)
    table["alignment_at"] = table.available_at
    return table


def test_explicit_and_backward_compatible_policy_resolution(configs):
    strict, retro = configs
    assert timestamp_policy(strict) == "strict"
    assert timestamp_policy(retro) == "retrospective"
    flag_only = copy.deepcopy(strict)
    flag_only["preprocessing"]["require_first_posted_at"] = False
    assert timestamp_policy(flag_only) == "retrospective"
    ensure_only_timestamp_policy_differs(strict, retro)


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_policy_rejects_nonboolean_requirement(configs, value):
    config = copy.deepcopy(configs[0])
    config["preprocessing"]["require_first_posted_at"] = value
    with pytest.raises(ValueError, match="boolean"):
        timestamp_policy(config)


def test_policy_rejects_contradictory_settings(configs):
    config = copy.deepcopy(configs[0])
    config["preprocessing"]["timestamp_policy"] = "retrospective"
    with pytest.raises(ValueError, match="conflicts"):
        timestamp_policy(config)


def test_comparison_rejects_other_rule_changes(configs):
    strict, retro = configs
    retro["preprocessing"]["non_english_confidence"] = 0.5
    with pytest.raises(ValueError, match="beyond"):
        ensure_only_timestamp_policy_differs(strict, retro)


def test_missing_collection_is_allowed_only_under_retrospective_policy(configs, timestamp_table):
    strict, retro = configs
    assert all(timestamp_policy_checks(timestamp_table, retro).values())
    assert not timestamp_policy_checks(timestamp_table, strict)["collection_timestamps_satisfy_policy"]
    assert timestamp_table.first_posted_at.isna().sum() == 2


def test_retrospective_requires_uncertainty_provenance(configs, timestamp_table):
    table = timestamp_table.drop(columns="collection_time_uncertain")
    assert not timestamp_policy_checks(table, configs[1])["timestamp_provenance_columns_present"]


def test_uncertainty_flag_cannot_claim_known_collection(configs, timestamp_table):
    timestamp_table.loc[1, "collection_time_uncertain"] = False
    assert not timestamp_policy_checks(timestamp_table, configs[1])["collection_uncertainty_flags_correct"]


def test_publication_cannot_override_later_collection_or_edit(configs, timestamp_table):
    timestamp_table.loc[0, "available_at"] = timestamp_table.loc[0, "created_at"]
    timestamp_table.loc[2, "alignment_at"] = timestamp_table.loc[2, "created_at"]
    result = timestamp_policy_checks(timestamp_table, configs[1])
    assert not result["availability_equals_latest_applicable_timestamp"]
    assert not result["alignment_timestamp_matches_policy"]


def test_uncertain_collection_cannot_be_retweet(configs, timestamp_table):
    timestamp_table.loc[1, "is_original_tweet"] = False
    assert not timestamp_policy_checks(timestamp_table, configs[1])["uncertain_collection_records_are_originals"]


def test_publication_fallback_basis_is_explicit(configs, timestamp_table):
    timestamp_table.loc[1, "alignment_time_basis"] = "latest_observed_publication_collection_or_edit"
    assert not timestamp_policy_checks(timestamp_table, configs[1])["alignment_basis_correct"]


def test_missing_intervals_include_trailing_missing_dates():
    frame = pd.DataFrame({"sentiment_missing": [True, False, True, True]},
                         index=pd.date_range("2022-01-01", periods=4, tz="UTC"))
    assert missing_intervals(frame) == [
        {"start": "2022-01-01", "end": "2022-01-01", "days": 1},
        {"start": "2022-01-03", "end": "2022-01-04", "days": 2}]


@pytest.fixture(scope="module")
def sensitivity_artifacts():
    report_path = ROOT / "results/coverage_comparison.json"
    if not report_path.exists():
        pytest.skip("Run scripts/run_phase1_1.py to enable actual sensitivity checks")
    report = json.loads(report_path.read_text())
    assert report["status"] == "completed", report.get("errors")
    folder = ROOT / "data/processed/phase1_1"
    if not (folder / "bitcoin_tweets_retrospective.parquet").exists():
        pytest.skip("Ignored local datasets absent; run Phase 1.1 first")
    strict = pd.read_parquet(ROOT / "data/processed/bitcoin_tweets.parquet")
    retro = pd.read_parquet(folder / "bitcoin_tweets_retrospective.parquet")
    return report, strict, retro, folder


def test_primary_outputs_are_byte_for_byte_unchanged(sensitivity_artifacts):
    assert verify_preservation(ROOT)["passed"]
    report = sensitivity_artifacts[0]
    assert all(report["strict_reproduction"].values())
    assert sha256(ROOT / "results/data_audit.json") == report["primary_audit_sha256"]


def test_actual_both_policy_validations(sensitivity_artifacts, configs):
    _, strict, retro, _ = sensitivity_artifacts
    assert validate_tweets(strict, configs[0])["passed"]
    assert validate_tweets(retro, configs[1])["passed"]
    assert not validate_tweets(retro, configs[0])["passed"]
    flag_only = copy.deepcopy(configs[0])
    flag_only["preprocessing"]["require_first_posted_at"] = False
    assert validate_tweets(retro, flag_only)["passed"]


def test_actual_uncertain_collection_is_never_filled(sensitivity_artifacts):
    _, _, retro, _ = sensitivity_artifacts
    assert retro.collection_time_uncertain.eq(retro.first_posted_at.isna()).all()
    uncertain = retro.loc[retro.collection_time_uncertain]
    assert len(uncertain) > 0
    assert uncertain.created_at.dt.year.eq(2022).all()
    assert uncertain.first_posted_at.isna().all()
    assert uncertain.is_original_tweet.all()
    no_edit = uncertain.edited_at.isna()
    assert uncertain.loc[no_edit, "alignment_at"].eq(uncertain.loc[no_edit, "created_at"]).all()


def test_known_times_always_precede_daily_decisions(sensitivity_artifacts):
    _, strict, retro, _ = sensitivity_artifacts
    for tweets in [strict, retro]:
        decision = tweets.date + pd.Timedelta(days=1)
        for column in ["created_at", "first_posted_at", "edited_at"]:
            assert (tweets[column].isna() | tweets[column].lt(decision)).all()


def test_actual_future_edit_cannot_be_backdated(sensitivity_artifacts, configs):
    report, strict, _, _ = sensitivity_artifacts
    primary = json.loads((ROOT / report["primary_audit_path"]).read_text())
    raw = pd.read_parquet(ROOT / primary["tweet_provenance"]["snapshot_path"])
    # Reuse one real original record; alter only metadata in an isolated test.
    sample = raw.iloc[[int(strict.iloc[0].source_row)]].copy()
    sample["first_posted_at"] = pd.NaT
    sample["edited_at"] = pd.Timestamp("2025-01-01T00:00:00Z")
    cleaned, ledger, _ = preprocess_tweets(sample, configs[1])
    assert cleaned.empty
    assert ledger.disposition.eq("availability_in_research_period").all()


def test_full_market_calendar_and_coverage_totals(sensitivity_artifacts):
    report, strict, retro, folder = sensitivity_artifacts
    for policy, tweets in [("strict", strict), ("retrospective", retro)]:
        daily = pd.read_csv(folder / f"daily_coverage_{policy}.csv")
        aligned = pd.read_csv(folder / f"market_calendar_with_text_coverage_{policy}.csv")
        summary = report["variants"][policy]
        assert len(daily) == len(aligned) == 1096
        assert daily.date.is_unique and aligned.date.is_unique
        assert not aligned.market_missing.any()
        assert daily.tweet_count.sum() == len(tweets) == summary["total_tweets"]
        assert sum(row["tweet_count"] for row in summary["yearly"]) == len(tweets)
        assert int(daily.sentiment_missing.sum()) == len(summary["missing_dates"])
        assert daily.collection_uncertain_tweet_count.sum() == summary["timestamp_uncertainty"]["missing_collection_timestamps"]
        assert not any("score" in column for column in aligned.columns)


def test_every_stage_has_complete_daily_and_monthly_grids(sensitivity_artifacts):
    daily = pd.read_csv(ROOT / "results/phase1_1/per_stage_daily_coverage.csv")
    monthly = pd.read_csv(ROOT / "results/phase1_1/per_stage_monthly_coverage.csv")
    assert daily.groupby(["policy", "stage", "date_basis"]).size().eq(1096).all()
    assert monthly.groupby(["policy", "stage", "date_basis"]).size().eq(36).all()
    assert monthly.groupby(["policy", "stage", "date_basis"]).calendar_days.sum().eq(1096).all()
    keys = ["policy", "stage_order", "stage", "date_basis"]
    a = daily.groupby(keys).tweet_count.sum()
    b = monthly.groupby(keys).tweet_count.sum()
    pd.testing.assert_series_equal(a, b)
    # Both policies must be identical until the missing-collection filter.
    early = daily.loc[daily.stage_order.le(10)]
    a = early.loc[early.policy.eq("strict")].drop(columns="policy").reset_index(drop=True)
    b = early.loc[early.policy.eq("retrospective")].drop(columns="policy").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_precise_strict_gap_attribution(sensitivity_artifacts):
    report = sensitivity_artifacts[0]
    records = report["original_strict_gap_investigation"]["first_coverage_loss_counts"]
    actual = {row["cause"]: row["days"] for row in records if row["policy"] == "strict" and row["date_basis"] == "alignment"}
    assert actual == {"no_raw_source_records": 33, "bitcoin_related": 1, "known_collection_availability": 98}
    assert sum(actual.values()) == 132
    table = pd.read_csv(ROOT / "results/phase1_1/strict_gap_per_stage.csv")
    row = table.loc[table.policy.eq("strict") & table.date_basis.eq("alignment") & table.stage.eq("known_collection_availability")].iloc[0]
    assert row.removed_tweets == 4907
    assert row.days_with_tweets == 0


def test_all_strict_text_keys_survive_independent_deduplication(sensitivity_artifacts):
    report, strict, retro, _ = sensitivity_artifacts
    assert set(strict.text_duplicate_key).issubset(set(retro.text_duplicate_key))
    delta = report["difference"]
    assert delta["strict_text_keys_missing_from_retrospective"] == 0
    assert delta["strict_source_rows_displaced"] == delta["displaced_rows_with_same_text_key_in_retrospective"]


def test_sensitivity_artifact_checksums(sensitivity_artifacts):
    report = sensitivity_artifacts[0]
    for item in report["artifacts"]:
        assert sha256(ROOT / item["path"]) == item["sha256"]
    assert sha256(ROOT / report["retrospective_audit_path"]) == report["retrospective_audit_sha256"]
