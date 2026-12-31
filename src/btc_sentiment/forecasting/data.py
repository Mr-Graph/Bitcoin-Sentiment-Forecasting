"""Consume Phase 3 manifests and expose only labels dated before 2024."""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..io import sha256

BOUNDARY = pd.Timestamp("2024-01-01", tz="UTC")
DAY = pd.Timedelta(days=1)
GROUPS = {"market_only": 10, "market_plus_coverage": 21, "market_plus_vader": 29,
          "market_plus_finbert": 29, "market_plus_cryptobert": 29}
FORBIDDEN = {"target", "target_date", "target_available_at_utc", "next_day_realized_return",
             "decision_cutoff_utc", "date", "split", "row_position"}


def read_json(path):
    return json.loads(path.read_text())


def verify_previous(root):
    baseline = root / "results/phase4a_preservation.json"
    files = read_json(baseline)["files"]
    for name, expected in files.items():
        if sha256(root / name) != expected:
            raise ValueError(f"Accepted prior artifact has changed: {name}")
    return {"files_checked": len(files), "passed": True, "baseline_sha256": sha256(baseline)}


def load_pre2024_targets(path):
    file = pq.ParquetFile(path)
    columns = ["date", "target_date", "target_available_at_utc", "decision_cutoff_utc"]
    metadata = file.read(columns=columns, use_pandas_metadata=False).to_pandas(ignore_metadata=True)
    date = metadata.date
    if not date.is_monotonic_increasing or not date.is_unique:
        raise ValueError("Target metadata must be sorted and unique")
    labeled = metadata.target_date.notna()
    if (metadata.loc[labeled, "target_date"] != date.loc[labeled] + DAY).any():
        raise ValueError("Target dates do not match next calendar days")
    inside = metadata.target_date.lt(BOUNDARY)
    size = int(inside.sum())
    if size == 0 or not inside.iloc[:size].all() or inside.iloc[size:].any():
        raise ValueError("Pre-2024 labels must form a contiguous leading prefix")
    # Only the first batch is materialized, with a single outcome column.
    # The parquet decoder can read containing storage pages internally.
    batches = file.iter_batches(batch_size=size, columns=["target"], use_threads=False)
    values = next(batches).column(0).to_pylist()
    if len(values) != size or any(value not in (0, 1) for value in values):
        raise ValueError("Invalid binary labels within the permitted prefix")
    result = metadata.iloc[:size].set_index("date").copy()
    result["target"] = np.asarray(values, dtype=np.int8)
    if not result.target_date.lt(BOUNDARY).all():
        raise ValueError("Held-out target boundary violated")
    return result


def validate_allowlists(manifest, dictionary):
    groups = manifest["groups"]
    if set(groups) != set(GROUPS):
        raise ValueError("Unexpected experiment groups")
    by_kind = {kind: {name for name, value in dictionary["predictors"].items() if value["group"] == kind}
               for kind in ("market", "coverage_control", "semantic_sentiment")}
    expected = by_kind["market"]
    for group, width in GROUPS.items():
        columns = groups[group]["predictor_columns"]
        if len(columns) != width or len(set(columns)) != width or FORBIDDEN.intersection(columns):
            raise ValueError(f"Invalid predictor allowlist: {group}")
        kinds = expected.copy()
        if group != "market_only":
            kinds |= by_kind["coverage_control"]
        if group not in ("market_only", "market_plus_coverage"):
            kinds |= by_kind["semantic_sentiment"]
        if set(columns) != kinds:
            raise ValueError(f"Predictors do not match feature dictionary: {group}")


class StudyData:
    def __init__(self, root):
        self.root = root
        results = root / "results/phase3"
        if read_json(results / "feature_audit.json")["status"] != "completed":
            raise ValueError("Phase 3 must be complete")
        self.manifests = {policy: read_json(results / f"experiment_manifest_{policy}.json")
                          for policy in ("strict", "retrospective")}
        strict = self.manifests["strict"]
        dictionary = read_json(results / "feature_dictionary.json")
        for policy, manifest in self.manifests.items():
            validate_allowlists(manifest, dictionary)
            if manifest["timestamp_policy"] != policy:
                raise ValueError("Wrong timestamp policy in manifest")
            for field in ("index_path", "target_path", "sequence_index_path", "expanding_folds_path"):
                if manifest[field] != strict[field]:
                    raise ValueError(f"Policies use different {field}")
        self.targets = load_pre2024_targets(root / strict["target_path"])
        index = pd.read_parquet(root / strict["index_path"], filters=[("target_date", "<", BOUNDARY)])
        self.index = index.loc[self.targets.index]
        self.folds = pd.read_parquet(root / strict["expanding_folds_path"])
        if not self.folds.target_date.lt(BOUNDARY).all():
            raise ValueError("Fold contains a held-out target date")
        self.windows = pd.read_parquet(root / strict["sequence_index_path"], filters=[("target_date", "<", BOUNDARY)])
        self._tables = {}
        self.check_alignment()

    def check_alignment(self):
        data = self.folds
        joined = self.targets.loc[data.date]
        if not (np.array_equal(data.target_date, joined.target_date)
                and np.array_equal(data.decision_cutoff_utc, joined.decision_cutoff_utc)
                and np.array_equal(data.row_position, self.index.loc[data.date, "row_position"])):
            raise ValueError("Accepted fold metadata and target prefix disagree")
        if not data.role.isin(["train", "validation"]).all() or data.duplicated(["fold", "date"]).any():
            raise ValueError("Fold members are duplicated or have an invalid role")
        previous = set()
        quarters = zip(range(1, 5), ("01-01", "04-01", "07-01", "10-01"),
                       ("03-31", "06-30", "09-30", "12-31"))
        for fold, start, end in quarters:
            train, val = self.members(fold)
            expected = pd.date_range(f"2023-{start}", f"2023-{end}", tz="UTC")
            if not pd.DatetimeIndex(val.target_date).equals(expected) or not previous < set(train.date):
                raise ValueError("Unexpected validation dates or nonexpanding history")
            if train.target_date.max() >= val.target_date.min():
                raise ValueError("Train/validation target overlap")
            if self.targets.loc[train.date, "target_available_at_utc"].max() > val.decision_cutoff_utc.min():
                raise ValueError("Training labels unavailable at first validation cutoff")
            previous = set(train.date)
        if set(data.fold) != {1, 2, 3, 4}:
            raise ValueError("Expected exactly four accepted validation folds")
        w = self.windows
        if not w.target_date.lt(BOUNDARY).all() or w.duplicated(["window_days", "window_end_date"]).any():
            raise ValueError("Invalid sequence index")
        if not (w.window_end_date.add(DAY).eq(w.target_date).all()
                and w.window_end_date.add(DAY).eq(w.decision_cutoff_utc).all()
                and (w.window_end_date - w.window_start_date).dt.days.eq(w.window_days - 1).all()
                and (w.end_position - w.start_position + 1).eq(w.window_days).all()
                and np.array_equal(self.index.index.take(w.start_position), w.window_start_date)
                and np.array_equal(self.index.index.take(w.end_position), w.window_end_date)):
            raise ValueError("Sequence window is misaligned")

    def members(self, fold):
        rows = self.folds.loc[self.folds.fold.eq(fold)].sort_values("target_date")
        return rows.loc[rows.role.eq("train")], rows.loc[rows.role.eq("validation")]

    def predictors(self, policy, group, treatment):
        key = policy, group, treatment
        if key not in self._tables:
            spec = self.manifests[policy]["groups"][group]
            path = spec["path"] if "path" in spec else spec["paths_by_treatment"][treatment]
            columns = spec["predictor_columns"]
            frame = pd.read_parquet(self.root / path, columns=columns,
                                    filters=[("date", "<", BOUNDARY - DAY)])
            if not frame.index.equals(self.targets.index) or list(frame.columns) != columns:
                raise ValueError("Predictors do not match the accepted date prefix and allowlist")
            self._tables[key] = frame
        return self._tables[key]

    def sequences(self, frame, dates, length):
        rows = self.windows.loc[self.windows.window_days.eq(length)].set_index("window_end_date").loc[dates]
        cells = rows.start_position.to_numpy()[:, None] + np.arange(length)
        if not np.array_equal(cells[:, -1], rows.end_position):
            raise ValueError("Sequence length is inconsistent with accepted offsets")
        return frame.to_numpy()[cells], np.unique(cells)
