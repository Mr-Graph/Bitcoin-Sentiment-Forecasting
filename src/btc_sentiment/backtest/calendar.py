"""Translate a forecast target date into a dated market-price interval."""
import numpy as np
import pandas as pd

from ..forecasting.data import DAY

SCENARIOS = ("idealized_close", "delayed_open", "immediate_open")
SCENARIO_LABELS = {
    "idealized_close": "Theoretical close-to-close",
    "delayed_open": "Delayed open (+1 day)",
    "immediate_open": "Immediate open (zero latency)",
}


def build_calendars(market, targets):
    candidates = {}
    for scenario in SCENARIOS:
        if scenario == "idealized_close":
            entry, mark, field = targets - DAY, targets, "close"
            execution, marking = entry + DAY, mark + DAY
        else:
            entry = targets + (DAY if scenario == "delayed_open" else pd.Timedelta(0))
            mark, field = entry + DAY, "open"
            execution, marking = entry, mark
        frame = pd.DataFrame({
            "target_date": targets, "feature_bar_date": targets - DAY,
            "decision_date": targets, "decision_cutoff_utc": targets,
            "execution_bar_date": entry, "mark_bar_date": mark,
            "execution_date": execution, "mark_date": marking, "price_field": field,
            "execution_price": market[field].reindex(entry).to_numpy(dtype=float),
            "mark_price": market[field].reindex(mark).to_numpy(dtype=float),
        })
        candidates[scenario] = frame
    open_common = set(candidates["delayed_open"].dropna(subset=["execution_price", "mark_price"]).execution_date)
    open_common &= set(candidates["immediate_open"].dropna(subset=["execution_price", "mark_price"]).execution_date)
    outputs, audit = {}, {}
    for scenario, frame in candidates.items():
        missing_entry, missing_mark = frame.execution_price.isna(), frame.mark_price.isna()
        missing = missing_entry | missing_mark
        trimmed = ~missing & ~frame.execution_date.isin(open_common) if scenario != "idealized_close" else missing & False
        retained = frame.loc[~(missing | trimmed)].reset_index(drop=True)
        if retained.empty or not np.array_equal(retained.execution_date.iloc[1:], retained.mark_date.iloc[:-1]):
            raise ValueError(f"{scenario} calendar has a gap or no realizable prices")
        if scenario == "delayed_open" and not retained.execution_date.gt(retained.decision_cutoff_utc).all():
            raise ValueError("Delayed execution must strictly follow the forecast cutoff")
        if not (retained.mark_date - retained.execution_date).eq(DAY).all():
            raise ValueError("Every holding interval must last one calendar day")
        if not np.isfinite(retained[["execution_price", "mark_price"]]).all().all() or not retained[["execution_price", "mark_price"]].gt(0).all().all():
            raise ValueError("Invalid market execution or mark price")
        exclusions = []
        for i in frame.index[missing | trimmed]:
            row = frame.loc[i]
            reasons = (["missing_execution_price"] if missing_entry[i] else []) + (["missing_end_price"] if missing_mark[i] else [])
            if trimmed[i]:
                reasons.append("outside_common_open_execution_calendar")
            exclusions.append({"target_date": str(row.target_date.date()), "execution_date": str(row.execution_date.date()),
                               "mark_date": str(row.mark_date.date()), "reasons": reasons})
        audit[scenario] = {
            "candidate_signals": len(frame), "intervals": len(retained), "excluded": exclusions,
            "first_execution_utc": retained.execution_date.iloc[0].isoformat(),
            "last_mark_utc": retained.mark_date.iloc[-1].isoformat(),
            "first_target": str(retained.target_date.iloc[0].date()),
            "last_target": str(retained.target_date.iloc[-1].date()),
        }
        outputs[scenario] = retained
    a, b = outputs["delayed_open"], outputs["immediate_open"]
    columns = ["execution_date", "mark_date", "execution_price", "mark_price"]
    pd.testing.assert_frame_equal(a[columns], b[columns])
    return outputs, audit
