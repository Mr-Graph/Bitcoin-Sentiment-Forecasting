"""Labels, target-date partitions and contiguous sequence indices."""
import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)


def make_targets(close):
    following = close.shift(-1)
    # Compare prices directly so a numerical return rounding to zero cannot change a label.
    target = following.gt(close).astype("Int8").where(following.notna())
    date = close.index.to_series()
    return pd.DataFrame({
        "decision_cutoff_utc": date + DAY,
        "target_date": (date + DAY).where(following.notna()),
        "target_available_at_utc": (date + 2 * DAY).where(following.notna()),
        "target": target,
        "next_day_realized_return": following / close - 1,
    })


def make_index(targets, market, covered, years):
    index = targets[["decision_cutoff_utc", "target_date"]].copy()
    index["row_position"] = np.arange(len(index))
    index["split"] = targets.target_date.dt.year.map({year: split for split, year in years.items()}).astype("string")
    index["market_ready"] = market.notna().all(axis=1)
    index["supervised_eligible"] = index.market_ready & targets.target.notna() & index.split.notna()
    for name, mask in covered.items():
        index[f"covered_{name}"] = mask
        index[f"matched_{name}_eligible"] = index.supervised_eligible & mask
    common = pd.DataFrame(covered).all(axis=1)
    index["matched_both_eligible"] = index.supervised_eligible & common
    return index


def make_sequences(index, lengths):
    tables = []
    for length in lengths:
        # Selection happens after rolling over the complete calendar, including empty tweet days.
        history_ready = index.market_ready.rolling(length, min_periods=length).sum().eq(length)
        ends = index.loc[index.supervised_eligible & history_ready]
        start = ends.row_position - length + 1
        table = pd.DataFrame({
            "window_days": length, "start_position": start, "end_position": ends.row_position,
            "window_start_date": index.index.take(start.to_numpy()),
            "window_end_date": ends.index, "decision_cutoff_utc": ends.decision_cutoff_utc,
            "target_date": ends.target_date, "split": ends.split,
        })
        matched = ends.filter(regex=r"^matched_.*_eligible$")
        tables.append(table.join(matched).reset_index(drop=True))
    return pd.concat(tables, ignore_index=True)


def make_folds(index, targets, ranges, lengths):
    """Return fold membership by target date with an explicit information boundary."""
    rows = []
    for number, (start, end) in enumerate(ranges, 1):
        start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
        if start.year != 2023 or end.year != 2023 or start > end:
            raise ValueError("Expanding validation ranges must be ordered intervals in 2023")
        validation = index.supervised_eligible & index.target_date.between(start, end)
        first_cutoff = index.loc[validation, "decision_cutoff_utc"].min()
        train = (index.supervised_eligible & index.target_date.lt(start)
                 & targets.target_available_at_utc.le(first_cutoff))
        if not train.any() or not validation.any():
            raise ValueError("Every expanding fold needs nonempty training and validation sets")
        for role, mask in (("train", train), ("validation", validation)):
            columns = ["row_position", "decision_cutoff_utc", "target_date"]
            part = index.loc[mask, columns].reset_index()
            part["fold"] = number
            part["role"] = role
            for length in lengths:
                valid_ends = index.market_ready.rolling(length, min_periods=length).sum().eq(length)
                part[f"sequence_{length}d_eligible"] = valid_ends.loc[mask].to_numpy()
            rows.append(part)
    return pd.concat(rows, ignore_index=True)


def split_counts(index):
    return {str(split): len(group) for split, group in index.groupby("split", sort=False)}
