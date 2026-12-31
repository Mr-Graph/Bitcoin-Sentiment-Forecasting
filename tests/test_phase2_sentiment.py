"""Sentiment contract tests plus checks against completed, actual-data inference."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch", reason="Use .venv-phase2 for sentiment inference tests")

from btc_sentiment.io import sha256
from btc_sentiment.sentiment.aggregate import aggregate_daily, attach_predictions
from btc_sentiment.sentiment.cache import PredictionCache, cache_key
from btc_sentiment.sentiment.engines import NeuralEngine, prediction_frame
from btc_sentiment.sentiment.inference import verify_previous_artifacts
from btc_sentiment.sentiment.labels import neural_result, resolve_labels
from btc_sentiment.sentiment.settings import load_settings
from btc_sentiment.sentiment.validation import validate_daily, validate_predictions, validate_tweet_alignment

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    return load_settings(ROOT / "config/phase2.yaml")


@pytest.mark.parametrize("mapping,expected", [
    ({0: "positive", 1: "negative", 2: "neutral"}, {0: "positive", 1: "negative", 2: "neutral"}),
    ({"0": "Bearish", "1": "Neutral", "2": "Bullish"}, {0: "negative", 1: "neutral", 2: "positive"}),
    ({0: "neutral", 1: "positive", 2: "negative"}, {0: "neutral", 1: "positive", 2: "negative"}),
])
def test_mapping_follows_actual_labels_not_assumed_positions(mapping, expected):
    reverse = {label: int(index) for index, label in mapping.items()}
    assert resolve_labels(mapping, reverse) == expected


@pytest.mark.parametrize("mapping", [{0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"},
                                      {0: "positive", 1: "positive", 2: "neutral"}])
def test_unknown_or_duplicate_labels_are_rejected(mapping):
    with pytest.raises(ValueError):
        resolve_labels(mapping)


def test_inconsistent_reverse_mapping_is_rejected():
    with pytest.raises(ValueError, match="disagree"):
        resolve_labels({0: "positive", 1: "negative", 2: "neutral"}, {"positive": 1, "negative": 0, "neutral": 2})


def test_neural_score_uses_canonical_positive_minus_negative():
    labels = {0: "negative", 1: "neutral", 2: "positive"}
    value = neural_result([0.7, 0.2, 0.1], labels)
    assert value["predicted_class"] == "negative"
    assert value["positive_probability"] == 0.1
    assert value["negative_probability"] == 0.7
    assert value["sentiment_score"] == pytest.approx(-0.6)


@pytest.mark.parametrize("values", [[0.5, 0.5, 0.5], [-0.1, 0.5, 0.6], [0, 0, np.nan], [0.5, 0.5]])
def test_invalid_probabilities_are_rejected(values):
    with pytest.raises(ValueError):
        neural_result(values, {0: "negative", 1: "neutral", 2: "positive"})


def test_cache_key_depends_on_exact_text_revision_and_settings():
    identity = {"model": "checkpoint", "revision": "rev-1", "settings": {"max_length": 128}}
    key = cache_key("$BTC!", identity)
    assert key == cache_key("$BTC!", copy.deepcopy(identity))
    assert key != cache_key("$btc!", identity)
    assert key != cache_key("$BTC", identity)
    assert key != cache_key("$BTC! ", identity)
    assert key != cache_key("$BTC!", {**identity, "revision": "rev-2"})
    assert key != cache_key("$BTC!", {**identity, "settings": {"max_length": 64}})


def test_cache_is_resumable_and_retries_failed_predictions(tmp_path):
    # Isolated lexical token fixture, never added to the research datasets.
    path = tmp_path / "predictions.sqlite3"
    identity = {"revision": "test", "settings": {"max_length": 128}}
    cache = PredictionCache(path)
    cache.put_batch([("BTC", None, "explicit test failure", "cpu")], identity)
    assert cache.get("BTC", identity)["prediction_status"] == "failed"
    cache.close()
    cache = PredictionCache(path)
    assert cache.get("BTC", identity)["inference_attempts"] == 1
    cache.put_batch([("BTC", {"sentiment_score": 0.0}, None, "cpu")], identity)
    assert cache.get("BTC", identity)["prediction_status"] == "success"
    assert cache.get("BTC", identity)["inference_attempts"] == 2
    assert cache.get("BTC", {"revision": "different"}) is None
    cache.close()


def test_inconsistent_cache_text_is_not_silently_reused(tmp_path):
    cache = PredictionCache(tmp_path / "cache.sqlite3")
    identity = {"revision": "test"}
    cache.put_batch([("BTC", {"sentiment_score": 0.0}, None, "cpu")], identity)
    cache.connection.execute("UPDATE predictions SET input_text='altered'")
    cache.connection.commit()
    with pytest.raises(ValueError, match="mismatch"):
        cache.get("BTC", identity)
    cache.close()


@pytest.fixture
def aggregation_metadata():
    # Numerical and timestamp metadata only; no synthetic tweet text is generated.
    return pd.DataFrame({
        "date": pd.to_datetime(["2022-01-01", "2022-01-01", "2022-01-02", "2022-01-03"], utc=True),
        "prediction_status": ["success", "success", "failed", "success"],
        "sentiment_score": [-0.5, 0.5, np.nan, 0.2],
        "predicted_class": ["negative", "positive", None, "positive"],
        "collection_time_uncertain": [False, True, True, False],
        "language_uncertain": [False, True, False, False],
        "truncated": [False, False, False, True],
        "timestamp_policy": "retrospective", "sentiment_method": "finbert",
    })


def test_daily_mean_sample_std_and_class_denominators(settings, aggregation_metadata):
    daily = aggregate_daily(aggregation_metadata, settings)
    first = daily.iloc[0]
    assert first.tweet_count == first.scored_tweet_count == 2
    assert first.mean_sentiment == 0
    assert first.std_sentiment == pytest.approx(np.sqrt(0.5))
    assert first.positive_proportion == first.negative_proportion == 0.5
    assert first.neutral_proportion == 0
    assert pd.isna(daily.iloc[2].std_sentiment)
    assert validate_daily(daily, aggregation_metadata, settings)["passed"]


def test_source_missingness_and_inference_failure_are_distinct(settings, aggregation_metadata):
    daily = aggregate_daily(aggregation_metadata, settings)
    failed_day = daily.iloc[1]
    empty_day = daily.iloc[3]
    assert not failed_day.source_text_missing
    assert failed_day.sentiment_missing and failed_day.all_inferences_failed
    assert failed_day.inference_failure_count == 1
    assert empty_day.source_text_missing and empty_day.sentiment_missing
    assert empty_day.tweet_count == empty_day.inference_failure_count == 0
    for column in ["mean_sentiment", "std_sentiment", "positive_proportion", "negative_proportion", "neutral_proportion"]:
        assert pd.isna(failed_day[column]) and pd.isna(empty_day[column])
    assert len(daily) == 1096
    assert daily.collection_uncertain_tweet_count.sum() == 2
    assert daily.collection_uncertain_scored_count.sum() == 1


def test_neutral_filling_is_rejected(settings, aggregation_metadata):
    daily = aggregate_daily(aggregation_metadata, settings)
    daily.loc[daily.source_text_missing, "mean_sentiment"] = 0
    with pytest.raises(ValueError, match="missing"):
        validate_daily(daily, aggregation_metadata, settings)


def test_mps_batch_failure_retries_on_cpu_and_keeps_result(tmp_path, monkeypatch):
    engine = NeuralEngine.__new__(NeuralEngine)
    engine.method, engine.device = "test", "mps"
    engine.identity = {"revision": "test"}
    engine.options = {"max_length": 128}
    engine.events = []
    engine.labels = {0: "negative", 1: "neutral", 2: "positive"}
    engine.original_labels = {0: "Bearish", 1: "Neutral", 2: "Bullish"}
    engine.model = type("Model", (), {"to": lambda self, device: self})()
    def predict(texts, device):
        if device == "mps":
            raise RuntimeError("injected MPS failure")
        return np.array([[0.7, 0.2, 0.1]] * len(texts))
    engine.predict = predict
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    cache = PredictionCache(tmp_path / "cache.sqlite3")
    engine.score_batch(["BTC"], [3], cache)
    row = cache.get("BTC", engine.identity)
    assert row["prediction_status"] == "success" and row["device_used"] == "cpu"
    assert row["sentiment_score"] == pytest.approx(-0.6)
    assert len(engine.events) == 1
    cache.close()


def test_cpu_batch_failure_isolates_errors_without_dropping_inputs(tmp_path):
    engine = NeuralEngine.__new__(NeuralEngine)
    engine.method, engine.device = "test", "cpu"
    engine.identity, engine.options, engine.events = {"revision": "test"}, {"max_length": 128}, []
    engine.labels = {0: "negative", 1: "neutral", 2: "positive"}
    engine.original_labels = {0: "Bearish", 1: "Neutral", 2: "Bullish"}
    def predict(texts, device):
        if "ETH" in texts:
            raise RuntimeError("injected per-input failure")
        return np.array([[0.1, 0.2, 0.7]] * len(texts))
    engine.predict = predict
    cache = PredictionCache(tmp_path / "cache.sqlite3")
    engine.score_batch(["BTC", "ETH"], [3, 3], cache)
    frame = prediction_frame(["BTC", "ETH"], engine.identity, cache)
    assert frame.prediction_status.tolist() == ["success", "failed"]
    assert frame.iloc[1].inference_error
    assert pd.isna(frame.iloc[1].sentiment_score)
    assert validate_predictions(frame, "finbert")["failures"] == 1
    cache.close()


@pytest.fixture(scope="module")
def artifacts():
    path = ROOT / "results/sentiment_audit.json"
    if not path.exists():
        pytest.skip("Run Phase 2 to enable actual-data sentiment checks")
    report = json.loads(path.read_text())
    assert report["status"] == "completed", report.get("errors")
    folder = ROOT / "data/processed/phase2"
    if not (folder / "strict/vader_tweets.parquet").exists():
        pytest.skip("Local datasets are excluded from Git; run the pipeline")
    return report, folder


def test_prior_datasets_configs_tests_and_reports_are_unchanged(artifacts):
    assert verify_previous_artifacts(ROOT)["passed"]
    assert artifacts[0]["preservation_after"]["protected_files"] == 73


@pytest.mark.parametrize("method", ["vader", "finbert", "cryptobert"])
@pytest.mark.parametrize("policy,expected", [("strict", 17348), ("retrospective", 21951)])
def test_full_actual_tweet_outputs_and_complete_daily_calendars(artifacts, settings, method, policy, expected):
    _, folder = artifacts
    source = pd.read_parquet(ROOT / settings["inputs"][policy])
    scored = pd.read_parquet(folder / policy / (method + "_tweets.parquet"))
    daily = pd.read_parquet(folder / policy / (method + "_daily.parquet"))
    assert len(scored) == expected
    assert validate_tweet_alignment(source, scored)["passed"]
    assert validate_predictions(scored, method)["successes"] == expected
    assert validate_daily(daily, scored, settings)["passed"]
    assert len(daily) == 1096
    assert daily.scored_tweet_count.gt(0).sum() == (669 if policy == "strict" else 767)
    assert daily.collection_uncertain_tweet_count.sum() == (0 if policy == "strict" else 4630)


def test_shared_inputs_are_scored_once_per_model_and_cache_matches(artifacts):
    report, folder = artifacts
    assert report["inference"]["unique_exact_texts"] == 21956
    cache = PredictionCache(ROOT / ".cache/phase2/predictions.sqlite3")
    try:
        for method in ["vader", "finbert", "cryptobert"]:
            identity = json.loads((ROOT / "results/phase2" / (method + "_cache_identity.json")).read_text())
            unique = pd.read_parquet(folder / "unique_text_predictions" / (method + ".parquet"))
            assert len(unique) == 21956 and unique.model_input_text.is_unique
            for row in unique.itertuples():
                cached = cache.get(row.model_input_text, identity)
                assert cached["cache_key"] == row.cache_key
                assert cached["sentiment_score"] == row.sentiment_score
                assert cached["predicted_class"] == row.predicted_class
                assert cached["inference_attempts"] == 1
    finally:
        cache.close()


@pytest.mark.parametrize("method", ["finbert", "cryptobert"])
def test_actual_checkpoint_mapping_and_cpu_mps_validation(artifacts, method):
    report = artifacts[0]
    provenance = report["models"][method]
    mapping = resolve_labels(provenance["classifier_id2label"], provenance["classifier_label2id"])
    assert mapping[0] == ("positive" if method == "finbert" else "negative")
    events = report["inference"]["runtime_events"]
    runs = [event["details"] for event in events if event["method"] == method and event["details"].get("event") == "device_validation"]
    assert runs
    latest = runs[-1]
    if latest["mps_available"]:
        assert latest["mps_cpu_parity"]["status"] == "passed"
        assert latest["mps_cpu_parity"]["class_agreement"] == 1
        assert latest["mps_cpu_parity"]["samples"] == 24


@pytest.mark.parametrize("method", ["finbert", "cryptobert"])
def test_actual_cpu_inference_matches_cached_scores_with_truncation(artifacts, settings, method):
    report, folder = artifacts
    frame = pd.read_parquet(folder / "unique_text_predictions" / (method + ".parquet"))
    selected = frame.sort_values("raw_token_count").iloc[[0, len(frame) // 2, -1]]
    engine = NeuralEngine(method, settings, ROOT, report["models"][method])
    engine.load()
    assert not engine.model.training
    assert all(not parameter.requires_grad for parameter in engine.model.parameters())
    seen = []
    def inspect_mode(module, args, kwargs):
        seen.append(torch.is_inference_mode_enabled())
        assert "attention_mask" in kwargs
        assert kwargs["input_ids"].shape[1] <= 128
    handle = engine.model.register_forward_pre_hook(inspect_mode, with_kwargs=True)
    actual = engine.predict(selected.model_input_text.tolist(), "cpu")
    handle.remove()
    assert seen == [True]
    for distribution, row in zip(actual, selected.itertuples()):
        decoded = neural_result(distribution, engine.labels)
        assert decoded["sentiment_score"] == pytest.approx(row.sentiment_score, abs=0.0002)
        assert decoded["predicted_class"] == row.predicted_class


def test_shuffled_prediction_table_does_not_change_tweet_id_alignment(artifacts, settings):
    _, folder = artifacts
    source = pd.read_parquet(ROOT / settings["inputs"]["strict"]).head(30)
    unique = pd.read_parquet(folder / "unique_text_predictions/finbert.parquet").sample(frac=1, random_state=42)
    scored = attach_predictions(source, unique, "strict", "finbert")
    assert scored.tweet_id.tolist() == source.tweet_id.tolist()
    assert scored.model_input_text.tolist() == source.text_clean.tolist()


def test_backdating_of_any_known_timestamp_is_rejected(artifacts, settings):
    _, folder = artifacts
    source = pd.read_parquet(ROOT / settings["inputs"]["strict"]).head(1)
    scored = pd.read_parquet(folder / "strict/finbert_tweets.parquet").head(1).copy()
    scored["date"] -= pd.Timedelta(days=1)
    with pytest.raises((AssertionError, ValueError)):
        validate_tweet_alignment(source, scored)


def test_comparison_denominators_and_truncation_match_actual_outputs(artifacts):
    report, folder = artifacts
    comparison = json.loads((ROOT / report["comparison_path"]).read_text())
    for policy, expected in [("strict", 17348), ("retrospective", 21951)]:
        summary = comparison["variants"][policy]
        assert summary["all_three_common_successful_tweets"] == expected
        for pair in summary["pairwise"].values():
            assert pair["class_agreement_denominator"] == expected
            assert sum(sum(row) for row in pair["class_contingency_counts"]) == expected
            assert pair["daily_mean_correlations"]["common_observations"] == (669 if policy == "strict" else 767)
        for method in ["finbert", "cryptobert"]:
            scored = pd.read_parquet(folder / policy / (method + "_tweets.parquet"))
            assert scored.truncated.eq(scored.raw_token_count.gt(128)).all()
            actual = int(scored.truncated.sum())
            assert report["variants"][policy]["methods"][method]["truncation"]["truncated_inputs"] == actual


def test_sentiment_artifact_checksums(artifacts):
    report = artifacts[0]
    for item in report["artifacts"]:
        assert sha256(ROOT / item["path"]) == item["sha256"]
    assert sha256(ROOT / report["comparison_path"]) == report["comparison_sha256"]
