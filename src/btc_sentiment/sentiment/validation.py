"""Independent numerical, identity and daily-missingness checks for sentiment."""
import numpy as np
import pandas as pd

from ..config import calendar


def validate_predictions(predictions, method):
    if not predictions.prediction_status.isin(["success", "failed"]).all():
        raise ValueError("Every text must have a successful or explicit failed prediction")
    good = predictions.loc[predictions.prediction_status.eq("success")]
    if not good.sentiment_score.between(-1, 1).all() or not np.isfinite(good.sentiment_score).all():
        raise ValueError("Sentiment scores must be finite and in [-1,1]")
    if not good.predicted_class.isin(["positive", "negative", "neutral"]).all():
        raise ValueError("Unknown canonical sentiment class")
    if method != "vader":
        columns = ["positive_probability", "negative_probability", "neutral_probability"]
        values = good[columns].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Neural probability normalization/range check failed")
        if not np.allclose(good.sentiment_score, good.positive_probability - good.negative_probability, atol=1e-7):
            raise ValueError("Neural continuous sentiment must be positive minus negative probability")
        if len(good):
            positions = good.predicted_class.map({"positive": 0, "negative": 1, "neutral": 2}).to_numpy(dtype=int)
            selected = values[np.arange(len(good)), positions]
            if not np.allclose(selected, values.max(axis=1), atol=1e-7):
                raise ValueError("Predicted neural class is inconsistent with the maximal probability")
    else:
        values = good[["vader_positive", "vader_negative", "vader_neutral"]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any() or not np.allclose(values.sum(axis=1), 1, atol=0.002):
            raise ValueError("Invalid VADER rule-based valence proportions")
        if not np.allclose(good.sentiment_score, good.vader_compound):
            raise ValueError("VADER continuous sentiment must equal compound")
    failed = predictions.loc[predictions.prediction_status.eq("failed")]
    if not failed.inference_error.notna().all():
        raise ValueError("Failed predictions require an explicit error")
    if len(failed) and failed.sentiment_score.notna().any():
        raise ValueError("A failed prediction cannot carry a sentiment score")
    return {"passed": True, "rows": len(predictions), "successes": len(good), "failures": len(failed)}


def validate_tweet_alignment(source, scored):
    if len(source) != len(scored) or not source.tweet_id.reset_index(drop=True).equals(scored.tweet_id.reset_index(drop=True)):
        raise ValueError("Tweet IDs or row count changed during inference alignment")
    provenance = [column for column in source.columns if column in {
        "source_row", "created_at", "first_posted_at", "edited_at", "available_at", "creation_date", "date",
        "collection_time_uncertain", "alignment_at", "alignment_time_basis", "timestamp_policy", "is_original_tweet",
        "language_uncertain", "language", "language_probability", "text_clean"}]
    pd.testing.assert_frame_equal(source[provenance].reset_index(drop=True), scored[provenance].reset_index(drop=True))
    latest = scored[["created_at", "first_posted_at", "edited_at"]].max(axis=1)
    if not latest.eq(scored.available_at).all() or not scored.date.eq(scored.available_at.dt.floor("D")).all():
        raise ValueError("Tweet timestamp was backdated or aligned to the wrong day")
    decision = scored.date + pd.Timedelta(days=1)
    for name in ["created_at", "first_posted_at", "edited_at"]:
        if not (scored[name].isna() | scored[name].lt(decision)).all():
            raise ValueError("Known timestamp is not before the daily decision boundary")
    return {"passed": True, "rows": len(scored), "timestamp_columns_preserved": provenance}


def validate_daily(daily, tweets, settings):
    expected = calendar(settings)
    if not daily.index.equals(expected):
        raise ValueError("Daily sentiment must retain the complete ordered UTC market calendar")
    if daily.tweet_count.sum() != len(tweets) or not (daily.scored_tweet_count + daily.inference_failure_count).eq(daily.tweet_count).all():
        raise ValueError("Daily inference counts do not reconcile with source tweets")
    if not daily.source_text_missing.eq(daily.tweet_count.eq(0)).all():
        raise ValueError("Source missingness must be distinguished from scoring failures")
    if not daily.sentiment_missing.eq(daily.scored_tweet_count.eq(0)).all():
        raise ValueError("Sentiment missingness must follow valid prediction counts")
    statistics = ["mean_sentiment", "std_sentiment", "positive_proportion", "negative_proportion", "neutral_proportion"]
    if not daily.loc[daily.sentiment_missing, statistics].isna().all().all():
        raise ValueError("Unobserved sentiment statistics must remain missing")
    if not daily.loc[daily.scored_tweet_count.lt(2), "std_sentiment"].isna().all():
        raise ValueError("Sample sentiment standard deviation requires at least two scores")
    if not daily.loc[~daily.sentiment_missing, "mean_sentiment"].between(-1, 1).all():
        raise ValueError("Daily mean sentiment is out of range")
    proportions = daily.loc[~daily.sentiment_missing, ["positive_proportion", "negative_proportion", "neutral_proportion"]]
    if not np.allclose(proportions.sum(axis=1), 1, atol=1e-9):
        raise ValueError("Daily class proportions do not sum to one")
    return {"passed": True, "calendar_days": len(daily), "source_missing_days": int(daily.source_text_missing.sum()),
            "sentiment_missing_days": int(daily.sentiment_missing.sum()),
            "inference_failure_count": int(daily.inference_failure_count.sum())}
