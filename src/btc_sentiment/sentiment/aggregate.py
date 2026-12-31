"""Attach exact-text predictions to original IDs and aggregate without imputation."""
import pandas as pd

from ..config import calendar


def attach_predictions(source, predictions, policy, method):
    if predictions.model_input_text.duplicated().any():
        raise ValueError("Prediction table must have one row per exact input text")
    result = source.reset_index(drop=True).copy()
    result["_input_order"] = range(len(result))
    result = result.merge(predictions, how="left", left_on="text_clean", right_on="model_input_text",
                          sort=False, validate="many_to_one", indicator=True)
    if not result["_merge"].eq("both").all():
        raise ValueError("Some source texts have neither a prediction nor an explicit failure")
    result = result.sort_values("_input_order").drop(columns=["_input_order", "_merge"]).reset_index(drop=True)
    if "timestamp_policy" not in result:
        result["timestamp_policy"] = policy
    if "collection_time_uncertain" not in result:
        result["collection_time_uncertain"] = result.first_posted_at.isna()
    if "alignment_at" not in result:
        result["alignment_at"] = result.available_at
    if "alignment_time_basis" not in result:
        result["alignment_time_basis"] = "latest_observed_publication_collection_or_edit"
    if not result.collection_time_uncertain.eq(result.first_posted_at.isna()).all():
        raise ValueError("Collection uncertainty was changed during sentiment inference")
    result["sentiment_method"] = method
    result["score_semantics"] = "rule_based_vader_compound" if method == "vader" else "neural_positive_minus_negative_probability"
    return result


def aggregate_daily(tweets, settings):
    expected = calendar(settings)
    daily = pd.DataFrame(index=expected)
    source_count = tweets.groupby("date").size()
    good = tweets.loc[tweets.prediction_status.eq("success")]
    failed = tweets.loc[tweets.prediction_status.eq("failed")]
    daily["tweet_count"] = source_count.reindex(expected, fill_value=0).astype(int)
    daily["scored_tweet_count"] = good.groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["inference_failure_count"] = failed.groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["mean_sentiment"] = good.groupby("date").sentiment_score.mean().reindex(expected)
    daily["std_sentiment"] = good.groupby("date").sentiment_score.std(ddof=1).reindex(expected)
    denominator = daily.scored_tweet_count.where(daily.scored_tweet_count.gt(0))
    for label in ["positive", "negative", "neutral"]:
        counts = good.loc[good.predicted_class.eq(label)].groupby("date").size().reindex(expected, fill_value=0)
        daily[label + "_proportion"] = counts / denominator
    daily["source_text_missing"] = daily.tweet_count.eq(0)
    daily["sentiment_missing"] = daily.scored_tweet_count.eq(0)
    daily["inference_failure_present"] = daily.inference_failure_count.gt(0)
    daily["all_inferences_failed"] = daily.tweet_count.gt(0) & daily.scored_tweet_count.eq(0)
    uncertain = tweets.collection_time_uncertain
    daily["collection_uncertain_tweet_count"] = tweets.loc[uncertain].groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["collection_uncertain_scored_count"] = good.loc[good.collection_time_uncertain].groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["collection_uncertainty_present"] = daily.collection_uncertain_tweet_count.gt(0)
    daily["coverage_relies_entirely_on_uncertain_collection"] = daily.tweet_count.gt(0) & daily.collection_uncertain_tweet_count.eq(daily.tweet_count)
    daily["language_uncertain_tweet_count"] = tweets.loc[tweets.language_uncertain].groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["truncated_tweet_count"] = tweets.loc[tweets.truncated.fillna(False).astype(bool)].groupby("date").size().reindex(expected, fill_value=0).astype(int)
    daily["timestamp_policy"] = str(tweets.timestamp_policy.iloc[0])
    daily["sentiment_method"] = str(tweets.sentiment_method.iloc[0])
    return daily
