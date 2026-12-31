"""Compare actual timestamp-policy populations and complete market calendars."""
import pandas as pd

from .audit import coverage


def missing_intervals(daily):
    intervals = []
    start = None
    previous = None
    for day, missing in daily.sentiment_missing.items():
        if missing and start is None:
            start = day
        if not missing and start is not None:
            intervals.append({"start": str(start.date()), "end": str(previous.date()),
                              "days": int((previous - start).days + 1)})
            start = None
        previous = day
    if start is not None:
        intervals.append({"start": str(start.date()), "end": str(previous.date()),
                          "days": int((previous - start).days + 1)})
    return intervals


def variant_coverage(tweets, market, config, policy):
    daily, monthly, yearly, aligned, summary = coverage(tweets, market, config)
    unknown = tweets.first_posted_at.isna()
    uncertain_counts = tweets.loc[unknown].groupby("date").size().reindex(daily.index, fill_value=0)
    daily["collection_uncertain_tweet_count"] = uncertain_counts
    daily["known_collection_tweet_count"] = daily.tweet_count - uncertain_counts
    daily["collection_uncertainty_present"] = uncertain_counts.gt(0)
    daily["coverage_relies_entirely_on_uncertain_collection"] = daily.tweet_count.gt(0) & daily.known_collection_tweet_count.eq(0)
    aligned = daily.join(market, how="left")
    summary.update({
        "timestamp_policy": policy, "total_tweets": len(tweets),
        "missing_dates": [str(day.date()) for day in daily.index[daily.sentiment_missing]],
        "missing_intervals": missing_intervals(daily),
        "timestamp_uncertainty": {
            "missing_collection_timestamps": int(unknown.sum()),
            "missing_collection_percent": float(unknown.mean() * 100),
            "uncertain_rows_with_observed_edit": int((unknown & tweets.edited_at.notna()).sum()),
            "publication_only_alignment_rows": int((unknown & tweets.edited_at.isna()).sum()),
            "days_with_uncertain_collection_records": int(daily.collection_uncertainty_present.sum()),
            "days_relying_entirely_on_uncertain_collection": int(daily.coverage_relies_entirely_on_uncertain_collection.sum()),
        },
        "alignment": "Day t uses max(created_at, observed first_posted_at, observed edited_at) in [t, t+1) UTC; missing collection time stays null and is flagged. For retrospective rows without collection time, alignment is an assumption, not verified historical availability. No known later observation is backdated.",
    })
    for annual in summary["yearly"]:
        selected = tweets.created_at.dt.year.eq(annual["year"])
        aligned_selected = tweets.date.dt.year.eq(annual["year"])
        annual["collection_uncertain_tweets"] = int((aligned_selected & unknown).sum())
        annual["collection_uncertain_creation_year_tweets"] = int((selected & unknown).sum())
        annual["days_relying_entirely_on_uncertain_collection"] = int(
            daily.loc[daily.index.year == annual["year"], "coverage_relies_entirely_on_uncertain_collection"].sum())
    return daily, monthly, yearly, aligned, summary


def compare_variants(strict, retrospective, strict_daily, retro_daily):
    gained = strict_daily.sentiment_missing & ~retro_daily.sentiment_missing
    lost = ~strict_daily.sentiment_missing & retro_daily.sentiment_missing
    strict_only = strict.loc[~strict.source_row.isin(retrospective.source_row)]
    retro_only = retrospective.loc[~retrospective.source_row.isin(strict.source_row)]
    missing_keys = set(strict.text_duplicate_key) - set(retrospective.text_duplicate_key)
    return {
        "additional_tweets_net": len(retrospective) - len(strict),
        "additional_covered_days_net": int(gained.sum() - lost.sum()),
        "recovered_dates": [str(day.date()) for day in strict_daily.index[gained]],
        "lost_coverage_dates": [str(day.date()) for day in strict_daily.index[lost]],
        "shared_source_rows": int(strict.source_row.isin(retrospective.source_row).sum()),
        "strict_source_rows_displaced": len(strict_only),
        "retrospective_only_source_rows": len(retro_only),
        "strict_text_keys_missing_from_retrospective": len(missing_keys),
        "displaced_rows_with_same_text_key_in_retrospective": int(strict_only.text_duplicate_key.isin(retrospective.text_duplicate_key).sum()),
        "interpretation": "The same global earliest-alignment text deduplication is applied independently. Added earlier originals can replace a later strict source row with the same text; strict rows and daily counts need not be a subset. The strict primary remains unchanged.",
    }
