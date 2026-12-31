"""Verify the frozen experiment and derive the exact Phase 3 refit populations."""
from hashlib import sha256 as digest
from importlib.metadata import version
import json

import numpy as np
import pandas as pd

from ..forecasting.data import BOUNDARY, DAY, GROUPS, load_pre2024_targets, read_json, validate_allowlists
from ..io import sha256

END = pd.Timestamp("2025-01-01", tz="UTC")
FROZEN = "results/phase4a/selected_configs.json"
TEST_DATES = pd.date_range(BOUNDARY, END - DAY, freq="D")


def identity(record):
    return digest(json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verify_previous(root):
    baseline = root / "results/phase4b_preservation.json"
    files = read_json(baseline)["files"]
    for name, expected in files.items():
        if sha256(root / name) != expected:
            raise ValueError(f"Accepted artifact changed: {name}")
    if FROZEN not in files:
        raise ValueError("Preservation baseline must protect the frozen selection")
    return {"passed": True, "files_checked": len(files), "baseline_sha256": sha256(baseline),
            "phase4a_selection_sha256": files[FROZEN]}


def load_frozen(root):
    frozen = read_json(root / FROZEN)
    audit = read_json(root / "results/phase4a/training_audit.json")
    if (audit["status"] != "completed" or not frozen["frozen_for_phase4b"]
            or sha256(root / FROZEN) != audit["output_sha256"][FROZEN]
            or frozen["config_sha256"] != sha256(root / "config/phase4a.yaml")
            or frozen["threshold"] != .5):
        raise ValueError("Phase 4A selection, settings or threshold failed verification")
    if any(version(name) != expected for name, expected in frozen["libraries"].items()):
        raise ValueError("Run refit and scoring in the accepted Phase 4A environment")
    primary = frozen["primary_comparison"]
    if (primary["policy"], primary["family"], primary["group"], primary["reference"],
        primary["cohort"], primary["additional_locked_cohort"]) != (
        "strict", "logistic", "market_plus_finbert", "market_plus_coverage", "common", "matched_strict"
    ):
        raise ValueError("Primary comparison differs from the prespecified experiment")
    return frozen, audit


def specifications(root, frozen):
    root3 = root / "results/phase3"
    dictionary = read_json(root3 / "feature_dictionary.json")
    manifests = {p: read_json(root3 / f"experiment_manifest_{p}.json") for p in ("strict", "retrospective")}
    for manifest in manifests.values():
        validate_allowlists(manifest, dictionary)
    phase3_hashes = read_json(root3 / "feature_audit.json")["artifacts"]
    specs, aliases = {}, {}

    def store(branch, family, group, entry):
        policy = entry["policy"]
        source = manifests[policy]["groups"][group]
        columns = entry["predictor_columns"]
        treatment = entry["treatment"]
        if columns != source["predictor_columns"]:
            raise ValueError("Frozen feature allowlist and Phase 3 order differ")
        path = source["path"] if treatment == "none" else source["paths_by_treatment"][treatment]
        payload = {
            "model": family, "policy": policy, "group": group, "threshold": frozen["threshold"],
            "parameters": entry["parameters"], "seeds": entry["seeds"], "treatment": treatment,
            "predictor_columns": columns, "predictor_path": path, "predictor_sha256": phase3_hashes[path],
            "training_target_sha256": phase3_hashes[manifests["strict"]["target_path"]],
            "refit_protocol": frozen["final_refit"],
        }
        key = identity(payload)
        specs.setdefault(key, payload)
        aliases[f"{branch}/{family}/{group}"] = {
            "configuration_id": key, "phase4a_run_id": entry["run_id"],
            "experiment": branch, "model": family, "group": group, "policy": policy,
        }

    for branch in ("independent", "controlled", "retrospective"):
        for family, groups in frozen[branch].items():
            expected = set(GROUPS) - ({"market_only"} if branch == "retrospective" else set())
            if set(groups) != expected:
                raise ValueError("Frozen configuration set is incomplete")
            for group, entry in groups.items():
                if entry["policy"] != ("retrospective" if branch == "retrospective" else "strict"):
                    raise ValueError("Unexpected policy in frozen experiment")
                store(branch, family, group, entry)
    validation = pd.read_csv(root / "results/phase4a/validation_model_comparison.csv")
    for family, rule in frozen["baselines"].items():
        rows = validation.loc[validation.model.eq(family) & validation.cohort.eq("common")]
        if len(rows) != 1:
            raise ValueError("Missing accepted baseline OOF identity")
        store("baseline", family, "market_only", {
            "policy": "strict", "treatment": "none", "parameters": {"rule": rule}, "seeds": [],
            "predictor_columns": manifests["strict"]["groups"]["market_only"]["predictor_columns"],
            "run_id": rows.run_id.item(),
        })
    return specs, aliases, manifests["strict"]


class RefitInputs:
    def __init__(self, root, phase3, protocol):
        self.root = root
        index = pd.read_parquet(root / phase3["index_path"])
        eligible = index.loc[index.supervised_eligible]
        self.train = eligible.loc[eligible.target_date.lt(BOUNDARY)]
        self.test = eligible.loc[eligible.target_date.ge(BOUNDARY) & eligible.target_date.lt(END)]
        if (not index.index.is_unique or not index.index.is_monotonic_increasing
                or not np.array_equal(index.row_position, np.arange(len(index)))
                or not pd.DatetimeIndex(self.test.target_date).equals(TEST_DATES)
                or not self.test.index.to_series().add(DAY).eq(self.test.target_date).all()
                or not self.test.decision_cutoff_utc.eq(self.test.target_date).all()
                or not self.test.split.eq("test").all()
                or self.test.matched_strict_eligible.sum() != 242):
            raise ValueError("Accepted held-out dates, masks or position indices differ")
        self.index = index.loc[:self.test.index[-1]]
        self.labels = load_pre2024_targets(root / phase3["target_path"]).loc[self.train.index]
        if (len(self.train) != protocol["tabular_training_rows_expected"]
                or not self.labels.target_date.eq(self.train.target_date).all()
                or not self.labels.target_available_at_utc.le(self.test.decision_cutoff_utc.iloc[0]).all()):
            raise ValueError("Final refit labels violate eligibility or cutoff")
        all_windows = pd.read_parquet(root / phase3["sequence_index_path"])
        self.windows = {length: table.set_index("window_end_date", verify_integrity=True)
                        for length, table in all_windows.groupby("window_days")}
        self.train_gru = self.train.loc[self.train.index.isin(self.windows[30].index)]
        if len(self.train_gru) != protocol["gru_training_rows_expected"]:
            raise ValueError("Unexpected common GRU training population")

    def predictors(self, spec):
        columns = spec["predictor_columns"]
        path = self.root / spec["predictor_path"]
        if sha256(path) != spec["predictor_sha256"]:
            raise ValueError("Predictor file differs from Phase 3")
        frame = pd.read_parquet(path, columns=columns, filters=[("date", "<", END - DAY)])
        if list(frame.columns) != columns or not frame.index.equals(self.index.index):
            raise ValueError("Phase 3 predictors are out of order or have the wrong dates")
        return frame

    def sequences(self, frame, members, length):
        windows = self.windows[length].loc[members.index]
        start = windows.start_position.to_numpy()
        stop = windows.end_position.to_numpy()
        if (not np.array_equal(stop, members.row_position)
                or not np.array_equal(members.index, frame.index.take(stop))
                or not np.array_equal(windows.window_start_date, frame.index.take(start))
                or not np.all(stop - start + 1 == length)
                or not windows.target_date.eq(members.target_date).all()
                or not windows.decision_cutoff_utc.eq(members.decision_cutoff_utc).all()):
            raise ValueError("Sequence index does not end at the decision date")
        cells = start[:, None] + np.arange(length)
        return frame.to_numpy()[cells], np.unique(cells)

    def arrays(self, spec):
        frame = self.predictors(spec)
        if spec["model"] == "gru":
            train, used = self.sequences(frame, self.train_gru, spec["parameters"]["length"])
            heldout, _ = self.sequences(frame, self.test, spec["parameters"]["length"])
            fit = frame.iloc[used]
            labels = self.labels.loc[self.train_gru.index, "target"]
        else:
            fit = frame.loc[self.train.index]
            train, heldout = fit.to_numpy(), frame.loc[self.test.index].to_numpy()
            labels = self.labels.target
        if fit.index.max() >= self.test.index.min():
            raise ValueError("Scaler fit rows overlap held-out decision dates")
        return train, labels.to_numpy(), heldout, fit
