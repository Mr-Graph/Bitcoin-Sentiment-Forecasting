"""Recover exact cumulative filter populations from first-exclusion ledgers."""
import pandas as pd

from .audit import longest_missing_period
from .config import calendar


def stage_coverage(ledger, statistics, raw, config, policy):
    """Counts are reconstructed from actual dispositions, not approximate masks.

    Both creation and alignment dates are reported. Before the collection filter,
    alignment of a record without first_posted_at is hypothetical and counted as
    uncertain. All-crypto stages precede Bitcoin selection and are labeled as such.
    """
    expected = calendar(config)
    if not ledger.source_row.is_unique or len(ledger) != len(raw):
        raise ValueError("Ledger must contain every raw row exactly once")
    rows = raw.iloc[ledger.source_row.to_numpy()]
    work = ledger.copy()
    work["collection_time_uncertain"] = rows.first_posted_at.isna().to_numpy()
    work["creation_date"] = work.created_at.dt.floor("D")
    work["alignment_date"] = work.available_at.dt.floor("D")
    stages = statistics["stages"]
    stage_names = [stage["stage"] for stage in stages]
    if not set(work.disposition).issubset(set(stage_names) | {"retained"}):
        raise ValueError("Unknown ledger disposition")
    active = pd.Series(True, index=work.index)
    frames, summaries = [], []
    previous = {}
    for order, name in enumerate(["raw_snapshot"] + stage_names):
        removed = pd.Series(False, index=work.index)
        if order:
            stage = stages[order - 1]
            removed = active & work.disposition.eq(name)
            if int(active.sum()) != stage["before"] or int(removed.sum()) != stage["removed"]:
                raise ValueError(f"Ledger/stage count mismatch at {name}")
            active &= ~removed
            if int(active.sum()) != stage["remaining"]:
                raise ValueError(f"Ledger remaining count mismatch at {name}")
        for basis in ["creation", "alignment"]:
            date_column = basis + "_date"
            counts = work.loc[active].groupby(date_column).size().reindex(expected, fill_value=0)
            lost = work.loc[removed].groupby(date_column).size().reindex(expected, fill_value=0)
            uncertain = work.loc[active & work.collection_time_uncertain].groupby(date_column).size().reindex(expected, fill_value=0)
            before = previous.get(basis, counts)
            newly_missing = before.gt(0) & counts.eq(0) if order else counts.eq(0) & False
            frame = pd.DataFrame({"tweet_count": counts, "removed_at_stage": lost,
                                  "collection_uncertain_tweet_count": uncertain,
                                  "sentiment_missing": counts.eq(0),
                                  "newly_missing_at_stage": newly_missing})
            frame["policy"] = policy
            frame["stage_order"] = order
            frame["stage"] = name
            frame["date_basis"] = basis
            frame["population"] = "all_cryptocurrency" if order < 3 else "bitcoin"
            frame.index.name = "date"
            frames.append(frame.reset_index())
            summaries.append({
                "policy": policy, "stage_order": order, "stage": name, "date_basis": basis,
                "total_surviving_rows_all_dates": int(active.sum()),
                "tweets_on_research_calendar": int(counts.sum()),
                "days_with_tweets": int(counts.gt(0).sum()),
                "missing_days": int(counts.eq(0).sum()),
                "newly_missing_days": int(newly_missing.sum()),
                "collection_uncertain_tweets_on_calendar": int(uncertain.sum()),
                "longest_missing_interval": longest_missing_period(frame),
            })
            previous[basis] = counts
    daily = pd.concat(frames, ignore_index=True)
    keys = ["policy", "stage_order", "stage", "date_basis", "population"]
    monthly = daily.assign(month=daily.date.dt.strftime("%Y-%m")).groupby(keys + ["month"], sort=False).agg(
        tweet_count=("tweet_count", "sum"),
        removed_at_stage=("removed_at_stage", "sum"),
        collection_uncertain_tweet_count=("collection_uncertain_tweet_count", "sum"),
        days_missing_tweets=("sentiment_missing", "sum"),
        newly_missing_days=("newly_missing_at_stage", "sum"),
        calendar_days=("date", "size"),
    ).reset_index()
    monthly["days_with_tweets"] = monthly.calendar_days - monthly.days_missing_tweets
    monthly["missing_days_percent"] = 100 * monthly.days_missing_tweets / monthly.calendar_days
    return daily, monthly, summaries


def investigate_gap(daily_stages, gap):
    start = pd.Timestamp(gap["start"], tz="UTC")
    stop = pd.Timestamp(gap["end"], tz="UTC")
    selected = daily_stages.loc[daily_stages.date.between(start, stop)].copy()
    stage_totals = selected.groupby(["policy", "stage_order", "stage", "date_basis"], sort=False).agg(
        tweets=("tweet_count", "sum"),
        days_with_tweets=("sentiment_missing", lambda s: int((~s).sum())),
        days_newly_missing=("newly_missing_at_stage", "sum"),
        removed_tweets=("removed_at_stage", "sum"),
        uncertain_tweets=("collection_uncertain_tweet_count", "sum"),
    ).reset_index()
    attribution = []
    for (policy, basis), frame in selected.groupby(["policy", "date_basis"], sort=False):
        raw = frame.loc[frame.stage.eq("raw_snapshot")].set_index("date")
        for day in pd.date_range(start, stop, freq="D"):
            lost = frame.loc[frame.date.eq(day) & frame.newly_missing_at_stage].sort_values("stage_order")
            final = frame.loc[frame.date.eq(day)].sort_values("stage_order").iloc[-1]
            cause = "retained_coverage" if final.tweet_count > 0 else (
                "no_raw_source_records" if raw.loc[day, "tweet_count"] == 0 else str(lost.iloc[0].stage))
            attribution.append({"policy": policy, "date_basis": basis, "date": str(day.date()),
                                "first_coverage_loss": cause, "final_tweet_count": int(final.tweet_count)})
    return stage_totals, pd.DataFrame(attribution)
