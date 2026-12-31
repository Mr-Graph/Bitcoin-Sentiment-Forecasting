"""Explicit historical timestamp policies without inventing collection timestamps."""
import pandas as pd


def timestamp_policy(config):
    settings = config["preprocessing"]
    required = settings["require_first_posted_at"]
    if not isinstance(required, bool):
        raise ValueError("require_first_posted_at must be a boolean")
    inferred = "strict" if required else "retrospective"
    policy = settings.get("timestamp_policy", inferred)
    if policy not in {"strict", "retrospective"}:
        raise ValueError("timestamp_policy must be strict or retrospective")
    if policy != inferred:
        raise ValueError("timestamp_policy conflicts with require_first_posted_at")
    return policy


def annotate_timestamp_policy(tweets, config, raw):
    """Add provenance columns to a new variant; never modify the strict file."""
    result = tweets.copy()
    result["timestamp_policy"] = timestamp_policy(config)
    result["collection_time_uncertain"] = result.first_posted_at.isna()
    result["alignment_at"] = result.available_at
    result["alignment_time_basis"] = "latest_observed_publication_collection_or_edit"
    unknown = result.collection_time_uncertain
    result.loc[unknown & result.edited_at.notna(), "alignment_time_basis"] = "publication_or_observed_edit_collection_unknown"
    result.loc[unknown & result.edited_at.isna(), "alignment_time_basis"] = "publication_only_collection_unknown"
    types = raw.iloc[result.source_row.to_numpy()].tweet_type.fillna("").str.strip().str.lower()
    result["is_original_tweet"] = types.eq("tweet").to_numpy()
    return result


def timestamp_policy_checks(tweets, config):
    policy = timestamp_policy(config)
    missing = tweets.first_posted_at.isna()
    latest = tweets[["created_at", "first_posted_at", "edited_at"]].max(axis=1)
    checks = {
        "collection_timestamps_satisfy_policy": bool(not missing.any() or policy == "retrospective"),
        "availability_equals_latest_applicable_timestamp": bool(tweets.available_at.eq(latest).all()),
        "collection_not_before_creation": bool((missing | tweets.first_posted_at.ge(tweets.created_at)).all()),
        "edit_not_before_creation": bool((tweets.edited_at.isna() | tweets.edited_at.ge(tweets.created_at)).all()),
    }
    columns = {"timestamp_policy", "collection_time_uncertain", "alignment_at",
               "alignment_time_basis", "is_original_tweet"}
    # Existing primary strict exports predate these columns and remain valid unchanged.
    complete = columns.issubset(tweets.columns)
    if policy == "retrospective" or columns.intersection(tweets.columns):
        checks["timestamp_provenance_columns_present"] = complete
        if complete:
            expected_basis = pd.Series("latest_observed_publication_collection_or_edit", index=tweets.index)
            expected_basis.loc[missing & tweets.edited_at.notna()] = "publication_or_observed_edit_collection_unknown"
            expected_basis.loc[missing & tweets.edited_at.isna()] = "publication_only_collection_unknown"
            checks.update({
                "timestamp_policy_label_correct": bool(tweets.timestamp_policy.eq(policy).all()),
                "collection_uncertainty_flags_correct": bool(
                    pd.api.types.is_bool_dtype(tweets.collection_time_uncertain)
                    and tweets.collection_time_uncertain.eq(missing).all()),
                "alignment_timestamp_matches_policy": bool(tweets.alignment_at.eq(latest).all()),
                "alignment_basis_correct": bool(tweets.alignment_time_basis.eq(expected_basis).all()),
                "uncertain_collection_records_are_originals": bool(
                    pd.api.types.is_bool_dtype(tweets.is_original_tweet)
                    and tweets.loc[missing, "is_original_tweet"].all()),
            })
    return checks
