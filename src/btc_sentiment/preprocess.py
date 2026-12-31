"""Conservative tweet filtering with a row-level, first-exclusion audit trail."""
import hashlib
import html
import logging
import re
import unicodedata

import numpy as np
import pandas as pd
from langdetect import DetectorFactory, detect_langs
from langdetect.lang_detect_exception import LangDetectException

from .config import bounds

LOG = logging.getLogger(__name__)
URL = re.compile(r"https?://\S+|www\.\S+", re.I)
MENTION = re.compile(r"(?<!\w)@\w+")
BITCOIN = re.compile(r"(?<!\w)(?:[$#]?btc|bitcoin)(?!\w)", re.I)
RETWEET = re.compile(r"^\s*RT\s+@", re.I)
QUOTE = re.compile(r"(?:^|\n)\s*>\s*\S")


def clean_text(value):
    """Decode HTML and collapse whitespace; keep case, punctuation, emoji and tickers."""
    if not isinstance(value, str):
        return ""
    value = unicodedata.normalize("NFC", html.unescape(value))
    return " ".join(value.split())


def lexical_text(value):
    """Exclude URLs and handles from keyword/relevance checks, not stored text."""
    return MENTION.sub(" ", URL.sub(" ", value))


def ticker_match(values):
    if isinstance(values, (list, tuple, np.ndarray)):
        return any(str(v).strip().lstrip("$#").upper() in {"BTC", "BITCOIN"} for v in values)
    return False


def timestamp_stats(values):
    parsed = pd.to_datetime(values, utc=True, errors="coerce", format="mixed")
    missing = values.isna() | values.astype(str).str.strip().eq("")
    # A timezone-aware Arrow/pandas column is already explicit about UTC.
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        naive = 0
    else:
        naive = sum(pd.Timestamp(v).tzinfo is None
                    for v in values[parsed.notna()] if str(v).strip())
    return parsed, {"total": len(values), "missing": int(missing.sum()),
                    "unparseable_nonmissing": int((parsed.isna() & ~missing).sum()),
                    "naive_nonmissing": int(naive),
                    "missing_or_invalid_percent": float(parsed.isna().mean() * 100)}


def classify_language(text, settings):
    probe = lexical_text(text)
    probe = re.sub(r"[$#]\w+", " ", probe)
    if sum(c.isalpha() for c in probe) < settings["language_min_letters"]:
        return "unknown_short", 0.0
    try:
        # Reset per document: output does not depend on processing order.
        DetectorFactory.seed = settings["language_seed"]
        best = detect_langs(probe)[0]
        return best.lang, float(best.prob)
    except LangDetectException:
        return "unknown_undetectable", 0.0


def preprocess_tweets(raw, config):
    required = {"tweet_id", "created_at", "first_posted_at", "edited_at", "text",
                "tickers", "tweet_type", "title", "quoted_tweet"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Dataset schema changed; missing {sorted(required - set(raw.columns))}")
    df = raw.copy().reset_index(drop=True)
    df["source_row"] = df.index
    stats = {"raw_cryptocurrency_rows": len(df), "timestamp_statistics_raw": {}}
    for column in ["created_at", "first_posted_at", "edited_at"]:
        df[column], info = timestamp_stats(df[column])
        stats["timestamp_statistics_raw"][column] = info
        if info["naive_nonmissing"]:
            raise ValueError(f"Ambiguous naive timestamps in {column}; explicit source review needed")
    df["text_clean"] = df.text.map(clean_text)
    df["btc_ticker_match"] = df.tickers.map(ticker_match)
    df["btc_keyword_match"] = df.text_clean.map(lambda t: bool(BITCOIN.search(lexical_text(t))))
    df["is_bitcoin"] = df.btc_ticker_match | df.btc_keyword_match
    tweet_type = df.tweet_type.fillna("").str.lower().str.strip()
    title = df.title.fillna("").str.lower()
    df["is_retweet"] = (tweet_type.isin(["retweet", "retweeted", "rt"])
                         | df.text_clean.str.match(RETWEET)
                         | title.str.contains(r"\bretweeted\b", regex=True))
    df["is_quote"] = (tweet_type.str.contains("quote", regex=False)
                       | title.str.contains(r"\bquote tweeted\b", regex=True)
                       | df.quoted_tweet.notna()
                       | df.text.fillna("").str.contains(QUOTE))
    start, stop = bounds(config)
    in_period = df.created_at.ge(start) & df.created_at.lt(stop)
    btc_period = in_period & df.is_bitcoin
    original_nonempty = (btc_period & ~df.is_retweet & ~df.is_quote
                         & df.text_clean.ne(""))
    type_only_original = btc_period & tweet_type.eq("tweet") & df.text_clean.ne("")
    stats.update({
        "raw_rows_created_in_period": int(in_period.sum()),
        "bitcoin_rows_all_dates": int(df.is_bitcoin.sum()),
        "bitcoin_rows_created_in_period": int(btc_period.sum()),
        "type_only_original_nonempty": int(type_only_original.sum()),
        "type_only_original_creation_days": int(df.loc[type_only_original, "created_at"].dt.floor("D").nunique()),
        "strict_original_nonempty": int(original_nonempty.sum()),
        "strict_original_creation_days": int(df.loc[original_nonempty, "created_at"].dt.floor("D").nunique()),
        "mislabelled_type_tweet_diagnostics": {
            "retweet_evidence": int((btc_period & tweet_type.eq("tweet") & df.is_retweet).sum()),
            "quote_evidence": int((btc_period & tweet_type.eq("tweet") & df.is_quote).sum())},
        "bitcoin_keyword_diagnostics": {
            "bounded_keywords_including_urls_handles_or_metadata": int((in_period & (df.btc_ticker_match | df.text_clean.map(lambda t: bool(BITCOIN.search(t))))).sum()),
            "unbounded_substrings_or_metadata_investigation_only": int((in_period & (df.btc_ticker_match | df.text_clean.str.contains("bitcoin|btc", case=False, regex=True))).sum())},
        "bitcoin_match_breakdown_in_period": {
            "both": int((btc_period & df.btc_ticker_match & df.btc_keyword_match).sum()),
            "ticker_only": int((btc_period & df.btc_ticker_match & ~df.btc_keyword_match).sum()),
            "keyword_only": int((btc_period & ~df.btc_ticker_match & df.btc_keyword_match).sum())},
        "tweet_types_bitcoin_in_period": {str(k): int(v) for k, v in df.loc[btc_period, "tweet_type"].fillna("missing").value_counts().items()},
        "missing_timestamps_bitcoin_in_period": {
            col: int(df.loc[btc_period, col].isna().sum())
            for col in ["created_at", "first_posted_at", "edited_at"]},
        "bitcoin_rows_with_missing_creation_timestamp": int((df.is_bitcoin & df.created_at.isna()).sum()),
        "duplicate_id_excess_raw": int(df.loc[df.tweet_id.notna(), "tweet_id"].duplicated().sum()),
        "duplicate_id_excess_bitcoin_in_period": int(df.loc[btc_period & df.tweet_id.notna(), "tweet_id"].duplicated().sum()),
    })
    # The historical content must not precede either collection or an observed edit.
    df["available_at"] = df[["created_at", "first_posted_at", "edited_at"]].max(axis=1)
    df["creation_date"] = df.created_at.dt.floor("D")
    df["date"] = df.available_at.dt.floor("D")
    stats["availability_bitcoin_in_period"] = {
        "first_posted_before_creation": int((btc_period & (df.first_posted_at < df.created_at)).sum()),
        "edited_before_creation": int((btc_period & (df.edited_at < df.created_at)).sum()),
        "available_on_later_utc_day": int((btc_period & (df.date > df.creation_date)).sum()),
        "available_outside_research_period": int((btc_period & ~df.available_at.between(start, stop, inclusive="left")).sum()),
        "edited_timestamp_present": int((btc_period & df.edited_at.notna()).sum()),
    }
    # One row per source record; no tweet text is exported to the exclusion ledger.
    reason = pd.Series("", index=df.index, dtype="string")
    stages = []
    active = pd.Series(True, index=df.index)

    def keep(name, mask):
        nonlocal active
        mask = pd.Series(mask, index=df.index)
        rejected = active & ~mask.fillna(False)
        reason.loc[rejected] = name
        before = int(active.sum())
        active = active & mask.fillna(False)
        stages.append({"stage": name, "before": before, "removed": int(rejected.sum()),
                       "remaining": int(active.sum())})

    keep("valid_creation_timestamp", df.created_at.notna())
    keep("creation_in_research_period", in_period)
    keep("bitcoin_related", df.is_bitcoin)
    keep("remove_retweets", ~df.is_retweet)
    keep("remove_quote_tweets", ~df.is_quote)
    keep("nonempty_text", df.text_clean.ne(""))
    keep("meaningful_text", df.text_clean.map(lambda t: any(c.isalnum() for c in lexical_text(t))))
    keep("valid_tweet_id", df.tweet_id.notna() & df.tweet_id.fillna("").astype(str).str.fullmatch(r"\d+"))
    # Conflicting text under one ID is ambiguous; do not pick an arbitrary version.
    id_text_counts = df.loc[active].groupby("tweet_id").text_clean.nunique()
    conflicting_ids = id_text_counts[id_text_counts > 1].index
    stats["conflicting_text_tweet_ids"] = len(conflicting_ids)
    keep("unambiguous_tweet_id", ~df.tweet_id.isin(conflicting_ids))
    eligible = df.loc[active].sort_values(["available_at", "source_row"])
    duplicate_ids = eligible.index[eligible.tweet_id.duplicated()]
    keep("unique_tweet_id", ~df.index.isin(duplicate_ids))
    known_availability = df.first_posted_at.notna() if config["preprocessing"]["require_first_posted_at"] else df.created_at.notna()
    keep("known_collection_availability", known_availability)
    consistent = ((df.first_posted_at.isna() | df.first_posted_at.ge(df.created_at))
                  & (df.edited_at.isna() | df.edited_at.ge(df.created_at)))
    keep("consistent_timestamps", consistent)
    keep("availability_in_research_period", df.available_at.ge(start) & df.available_at.lt(stop))
    LOG.info("Identifying language for %s eligible records", active.sum())
    language = df.loc[active, "text_clean"].map(lambda t: classify_language(t, config["preprocessing"]))
    df["language"] = "not_evaluated"
    df["language_probability"] = 0.0
    df.loc[active, "language"] = language.map(lambda v: v[0])
    df.loc[active, "language_probability"] = language.map(lambda v: v[1])
    confident_nonenglish = (~df.language.isin(["en", "unknown_short", "unknown_undetectable", "not_evaluated"])
                            & df.language_probability.ge(config["preprocessing"]["non_english_confidence"]))
    stats["language_before_filter"] = {str(k): int(v) for k, v in df.loc[active, "language"].value_counts().items()}
    stats["confident_non_english_removed"] = int((active & confident_nonenglish).sum())
    keep("remove_confident_non_english", ~confident_nonenglish)
    df["language_uncertain"] = (df.language.str.startswith("unknown")
                                 | df.language_probability.lt(config["preprocessing"]["non_english_confidence"]))
    df["text_duplicate_key"] = df.text_clean.map(lambda t: hashlib.sha256(t.casefold().encode("utf-8")).hexdigest())
    eligible = df.loc[active].sort_values(["available_at", "source_row"])
    duplicates = eligible.text_duplicate_key.duplicated()
    stats["text_duplicates_before_removal"] = {
        "excess_rows_casefold_whitespace_normalized": int(duplicates.sum()),
        "groups": int((eligible.text_duplicate_key.value_counts() > 1).sum()),
        "excess_rows_after_url_removal_investigation_only": int(eligible.text_clean.map(lambda t: clean_text(URL.sub(" ", t)).casefold()).duplicated().sum()),
    }
    keep("unique_normalized_text", ~df.index.isin(eligible.index[duplicates]))
    reason.loc[active] = "retained"
    ledger = df[["source_row", "tweet_id", "created_at", "available_at", "is_bitcoin", "is_retweet", "is_quote"]].copy()
    ledger["disposition"] = reason
    output_columns = ["source_row", "tweet_id", "created_at", "first_posted_at", "edited_at",
                      "available_at", "creation_date", "date", "text", "text_clean", "tickers",
                      "btc_ticker_match", "btc_keyword_match", "language", "language_probability",
                      "language_uncertain", "text_duplicate_key"]
    cleaned = df.loc[active, output_columns].sort_values(["available_at", "source_row"]).reset_index(drop=True)
    stats["stages"] = stages
    stats["cleaned_rows"] = len(cleaned)
    stats["cleaned_language_counts"] = {str(k): int(v) for k, v in cleaned.language.value_counts().items()}
    stats["cleaned_language_uncertain"] = int(cleaned.language_uncertain.sum())
    stats["reference_comparison"] = {
        "bitcoin_records": {"reference": config["reference_audit"]["bitcoin_records"],
                            "actual": stats["bitcoin_rows_created_in_period"],
                            "difference": stats["bitcoin_rows_created_in_period"] - config["reference_audit"]["bitcoin_records"]},
        "original_nonempty_records": {"reference": config["reference_audit"]["original_nonempty_records"],
                                      "actual": stats["type_only_original_nonempty"],
                                      "difference": stats["type_only_original_nonempty"] - config["reference_audit"]["original_nonempty_records"]},
        "creation_days": {"reference": config["reference_audit"]["covered_creation_days"],
                          "actual": stats["type_only_original_creation_days"],
                          "difference": stats["type_only_original_creation_days"] - config["reference_audit"]["covered_creation_days"]},
        "interpretation": "Closest pre-cleaning comparison uses source tweet_type=tweet, nonempty text and creation-day coverage. Strong RT/quote checks are reported separately because source types mislabel some quoted/retweeted text. Exact reference code/revision was not supplied; the small pre-cleaning differences cannot be fully attributed. Language, text deduplication and strict collection availability further reduce the final corpus; no counts are forced.",
    }
    return cleaned, ledger, stats
