"""Independent formula, timing and integration checks for Phase 3."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btc_sentiment.features.dataset import DAY, make_targets
from btc_sentiment.features.pipeline import METHODS, POLICIES, read_settings, verify_previous
from btc_sentiment.features.transforms import STRATEGIES, market_features, sentiment_features, treat_missing
from btc_sentiment.io import sha256

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/phase3"
RESULTS = ROOT / "results/phase3"


@pytest.fixture(scope="module")
def config():
    return read_settings(ROOT / "config/phase3.yaml")


@pytest.fixture(scope="module")
def actual():
    path = RESULTS / "feature_audit.json"
    if not path.exists() or not (OUTPUT / "market_features.parquet").exists():
        pytest.skip("Run scripts/run_phase3.py with the accepted datasets")
    audit = json.loads(path.read_text())
    assert audit["status"] == "completed"
    market = pd.read_parquet(ROOT / "data/processed/btc_usd_ohlcv.parquet")
    index = pd.read_parquet(OUTPUT / "decision_index.parquet")
    targets = pd.read_parquet(OUTPUT / "targets.parquet")
    return audit, market, index, targets


def test_close_to_close_alignment_and_nullable_final_target(actual):
    _, market, index, targets = actual
    assert targets.index.equals(market.index)
    assert index.index.equals(market.index)
    close = market.close.to_numpy()
    np.testing.assert_equal(targets.target.iloc[:-1].to_numpy(), (close[1:] > close[:-1]).astype("int8"))
    np.testing.assert_allclose(targets.next_day_realized_return.iloc[:-1], close[1:] / close[:-1] - 1)
    assert targets.target_date.iloc[:-1].tolist() == market.index[1:].tolist()
    assert targets.decision_cutoff_utc.eq(market.index + DAY).all()
    assert targets.target_available_at_utc.iloc[:-1].eq(targets.target_date.iloc[:-1] + DAY).all()
    assert targets.iloc[-1].drop(labels="decision_cutoff_utc").isna().all()
    assert not index.supervised_eligible.iloc[-1]


def test_target_ties_are_zero():
    dates = pd.date_range("2022-01-01", periods=4, tz="UTC", name="date")
    targets = make_targets(pd.Series([2.0, 2.0, 3.0, 2.0], index=dates))
    assert targets.target.iloc[:3].tolist() == [0, 1, 0]
    assert pd.isna(targets.target.iloc[3])


def test_independent_market_rolling_calculations_and_warmup(actual):
    _, market, _, _ = actual
    frame = pd.read_parquet(OUTPUT / "market_features.parquet")
    close = market.close.to_numpy()
    volume = market.volume.to_numpy()
    for i in (20, 46, 278, 729):
        differences = np.diff(close[i - 14:i + 1])
        gain = np.maximum(differences, 0).mean()
        loss = np.maximum(-differences, 0).mean()
        expected = {
            "return_1d": close[i] / close[i - 1] - 1,
            "log_return_1d": np.log(close[i] / close[i - 1]),
            "return_lag_1d": close[i - 1] / close[i - 2] - 1,
            "return_lag_2d": close[i - 2] / close[i - 3] - 1,
            "momentum_7d": close[i] / close[i - 7] - 1,
            "rsi_14d": 100 * gain / (gain + loss),
            "return_volatility_20d": np.std(close[i - 19:i + 1] / close[i - 20:i] - 1, ddof=1),
            "volume_change_1d": volume[i] / volume[i - 1] - 1,
            "price_vs_sma_7d": close[i] / close[i - 6:i + 1].mean() - 1,
            "price_vs_sma_20d": close[i] / close[i - 19:i + 1].mean() - 1,
        }
        assert frame.iloc[i].to_dict() == pytest.approx(expected)
    assert frame.isna().any(axis=1).sum() == 20
    assert frame.iloc[20:].notna().all().all()


@pytest.mark.parametrize("slope,expected", [(0.0, 50), (1.0, 100), (-1.0, 0)])
def test_rsi_edge_conventions(slope, expected):
    market = pd.DataFrame({"close": 40 + slope * np.arange(21), "volume": 100})
    result = market_features(market).rsi_14d
    assert result.iloc[:14].isna().all()
    assert result.iloc[14:].eq(expected).all()


def test_target_date_split_boundaries_and_fold_label_availability(actual):
    _, _, index, targets = actual
    eligible = index.loc[index.supervised_eligible]
    assert eligible.groupby("split").size().to_dict() == {"train": 344, "validation": 365, "test": 366}
    assert index.loc["2022-12-31", "split"] == "validation"
    assert index.loc["2023-12-31", "split"] == "test"
    for split, year in {"train": 2022, "validation": 2023, "test": 2024}.items():
        assert eligible.loc[eligible.split.eq(split), "target_date"].dt.year.eq(year).all()
    folds = pd.read_parquet(OUTPUT / "validation_folds.parquet")
    previous_train = set()
    for _, group in folds.groupby("fold"):
        train, validation = (group.loc[group.role.eq(role)] for role in ("train", "validation"))
        assert train.target_date.max() < validation.target_date.min()
        assert group.target_date.lt(pd.Timestamp("2024-01-01", tz="UTC")).all()
        assert targets.target_available_at_utc.loc[train.date].max() <= validation.decision_cutoff_utc.min()
        assert previous_train < set(train.date)
        previous_train = set(train.date)
    assert folds.loc[folds.role.eq("validation"), "target_date"].is_unique


def test_all_sequence_windows_are_contiguous_past_predictors(actual, config):
    _, market, index, _ = actual
    windows = pd.read_parquet(OUTPUT / "sequence_windows.parquet")
    assert set(windows.window_days) == set(config["sequence_lengths"])
    assert windows.window_end_date.tolist() == market.index.take(windows.end_position).tolist()
    assert windows.window_start_date.tolist() == market.index.take(windows.start_position).tolist()
    assert (windows.end_position - windows.start_position + 1).eq(windows.window_days).all()
    assert (windows.window_end_date - windows.window_start_date).dt.days.eq(windows.window_days - 1).all()
    assert windows.target_date.eq(windows.window_end_date + DAY).all()
    assert windows.decision_cutoff_utc.eq(windows.window_end_date + DAY).all()
    assert index.supervised_eligible.iloc[windows.end_position].all()
    assert index.market_ready.iloc[windows.start_position].all()
    assert (windows.split.to_numpy() == index.split.iloc[windows.end_position].to_numpy()).all()
    assert (windows.matched_both_eligible.to_numpy() == index.matched_both_eligible.iloc[windows.end_position].to_numpy()).all()


def test_causal_imputation_with_zero_observation_and_long_gap(config):
    scores = pd.DataFrame({"mean": [np.nan, 0., 1., np.nan, np.nan, np.nan, np.nan, -1., np.nan]})
    expected = {
        "zero": [0., 0., 1., 0., 0., 0., 0., -1., 0.],
        "limited_ffill": [0., 0., 1., 1., 1., 1., 0., -1., -1.],
        "expanding_mean": [0., 0., 1., .5, .5, .5, .5, -1., 0.],
        "native": scores["mean"].tolist(),
    }
    for strategy, values in expected.items():
        filled, history, fallback = treat_missing(scores, strategy, config["missing_data"])
        np.testing.assert_allclose(filled["mean"], values, equal_nan=True)
        assert not (history & fallback).any().any()
        if strategy != "native":
            pd.testing.assert_frame_equal(history | fallback, scores.isna())


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("method", METHODS)
def test_canonical_observation_masks_and_all_treatment_exports(actual, config, policy, method):
    _, market, _, _ = actual
    original = pd.read_parquet(ROOT / f"data/processed/phase2/{policy}/{method}_daily.parquet")
    canonical = pd.read_parquet(OUTPUT / policy / method / "canonical_sentiment.parquet")
    pd.testing.assert_frame_equal(canonical[original.columns], original)
    score = original.mean_sentiment
    pd.testing.assert_series_equal(canonical.sentiment_change_1d, score - score.shift(1), check_names=False)
    for window in [3, 7]:
        for i in [0, 4, 120, 400, 930]:
            samples = score.iloc[max(0, i - window + 1):i + 1].dropna()
            result = canonical[f"sentiment_mean_{window}d"].iloc[i]
            if samples.empty:
                assert pd.isna(result)
            else:
                assert result == pytest.approx(samples.mean())
    assert canonical.dispersion_missing.astype(bool).eq(original.std_sentiment.isna()).all()
    age = canonical.days_since_last_observed_sentiment
    assert age.loc[score.notna()].eq(0).all()
    assert age.iloc[0] == -1
    assert age.loc[score.isna()].ne(0).all()
    manifest = json.loads((RESULTS / f"experiment_manifest_{policy}.json").read_text())["groups"]
    control_names = manifest["market_plus_coverage"]["predictor_columns"]
    controls = pd.read_parquet(ROOT / manifest["market_plus_coverage"]["path"])
    group = manifest[f"market_plus_{method}"]
    score_names = [name for name in group["predictor_columns"] if name not in control_names]
    forbidden = {"target", "target_date", "target_available_at_utc", "next_day_realized_return", "split", "decision_cutoff_utc"}
    for strategy, path in group["paths_by_treatment"].items():
        table = pd.read_parquet(ROOT / path)
        assert table.index.equals(market.index)
        assert table.columns.tolist() == group["predictor_columns"]
        assert forbidden.isdisjoint(table.columns)
        pd.testing.assert_frame_equal(table[control_names], controls)
        expected = canonical[score_names]
        pd.testing.assert_frame_equal(table[score_names].where(expected.notna()), expected)
        if strategy == "native":
            pd.testing.assert_frame_equal(table[score_names], expected)
        else:
            assert table[score_names].notna().all().all()
    for name in ["market_only", "market_plus_coverage"]:
        assert forbidden.isdisjoint(manifest[name]["predictor_columns"])
    assert set(score_names).isdisjoint(control_names)


@pytest.mark.parametrize("cutoff", ["2022-05-01", "2023-12-31"])
def test_changing_future_values_and_missingness_leaves_prefix_unchanged(actual, config, cutoff):
    _, market, _, _ = actual
    future = market.index > pd.Timestamp(cutoff, tz="UTC")
    modified = market.copy()
    modified.loc[future, "close"] *= 11
    modified.loc[future, "volume"] *= 3
    pd.testing.assert_frame_equal(market_features(market).loc[~future], market_features(modified).loc[~future])
    for policy in POLICIES:
        daily = pd.read_parquet(ROOT / f"data/processed/phase2/{policy}/finbert_daily.parquet")
        altered = daily.copy()
        altered.loc[future, ["mean_sentiment", "std_sentiment"]] = np.nan
        altered.loc[future, "tweet_count"] = 20
        original, original_controls = sentiment_features(daily, config["sentiment"])
        changed, changed_controls = sentiment_features(altered, config["sentiment"])
        pd.testing.assert_frame_equal(original_controls.loc[~future], changed_controls.loc[~future])
        for strategy in STRATEGIES:
            for before, after in zip(treat_missing(original, strategy, config["missing_data"]),
                                     treat_missing(changed, strategy, config["missing_data"])):
                pd.testing.assert_frame_equal(before.loc[~future], after.loc[~future])


def test_matched_masks_and_artifact_preservation(actual):
    audit, _, index, _ = actual
    for policy in POLICIES:
        daily = pd.read_parquet(ROOT / f"data/processed/phase2/{policy}/finbert_daily.parquet")
        assert index[f"matched_{policy}_eligible"].eq(index.supervised_eligible & daily.mean_sentiment.notna()).all()
    assert index.matched_both_eligible.eq(index.matched_strict_eligible & index.matched_retrospective_eligible).all()
    assert audit["preservation_before"] == audit["preservation_after"] == verify_previous(ROOT)
    for path, digest in audit["artifacts"].items():
        assert sha256(ROOT / path) == digest
