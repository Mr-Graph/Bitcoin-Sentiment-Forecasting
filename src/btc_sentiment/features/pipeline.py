"""Read accepted artifacts and export causal predictors, separate labels and audits."""
import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import yaml

from ..config import calendar
from ..io import sha256, utc_now, write_json
from ..validate import validate_market
from .dataset import make_folds, make_index, make_sequences, make_targets, split_counts
from .transforms import MARKET_FORMULAS, STRATEGIES, market_features, sentiment_features, sentiment_formulas, treat_missing

LOG = logging.getLogger(__name__)
POLICIES = ("strict", "retrospective")
METHODS = ("vader", "finbert", "cryptobert")


def verify_previous(root):
    path = root / "results/phase3_preservation.json"
    baseline = json.loads(path.read_text())["files"]
    for relative, digest in baseline.items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Accepted artifact changed: {relative}")
    return {"passed": True, "files_checked": len(baseline), "baseline_sha256": sha256(path)}


def read_settings(path):
    config = yaml.safe_load(path.read_text())
    if config["split_years"] != {"train": 2022, "validation": 2023, "test": 2024}:
        raise ValueError("Use the prescribed target-date split years")
    if (config["primary_policy"], config["primary_method"]) != ("strict", "finbert"):
        raise ValueError("Strict FinBERT is the prespecified primary sentiment experiment")
    missing = config["missing_data"]
    if set(missing["strategies"]) != set(STRATEGIES) or len(missing["strategies"]) != len(STRATEGIES):
        raise ValueError("Configure each of the four missing data treatments once")
    if type(missing["forward_fill_days"]) is not int or missing["forward_fill_days"] < 1 or missing["fallback_value"] != 0:
        raise ValueError("Use a positive forward fill limit and a zero fallback")
    windows = config["sentiment"]["rolling_days"]
    minimum = config["sentiment"]["rolling_min_observations"]
    if not windows or len(windows) != len(set(windows)) or not 1 <= minimum <= min(windows):
        raise ValueError("Invalid trailing sentiment windows")
    if config["sequence_lengths"] != [7, 14, 30]:
        raise ValueError("Use the prescribed sequence lengths")
    ranges = config["validation_folds"]
    if not ranges or any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:])):
        raise ValueError("Validation folds must be in chronological order and disjoint")
    return config


def read_inputs(root, config):
    expected = calendar(config)
    audit = json.loads((root / "results/sentiment_audit.json").read_text())
    if audit["status"] != "completed":
        raise ValueError("Phase 2 audit must describe completed inference")
    accepted = {item["path"]: item["sha256"] for item in audit["artifacts"] + audit["input_artifacts"]}
    used = {}

    def load(relative):
        relative = Path(relative).as_posix()
        digest = sha256(root / relative)
        if accepted.get(relative) != digest:
            raise ValueError(f"Input does not match the accepted Phase 2 audit: {relative}")
        frame = pd.read_parquet(root / relative)
        if not frame.index.equals(expected):
            raise ValueError(f"Input is not the complete ordered UTC calendar: {relative}")
        used[relative] = digest
        return frame

    market = load(config["inputs"]["market"])
    if not validate_market(market, config)["passed"]:
        raise ValueError("Accepted market validation failed")
    daily = {}
    for policy in POLICIES:
        for method in METHODS:
            path = Path(config["inputs"]["daily_sentiment_dir"]) / policy / f"{method}_daily.parquet"
            frame = load(path)
            if not frame.timestamp_policy.eq(policy).all() or not frame.sentiment_method.eq(method).all():
                raise ValueError(f"Sentiment metadata mismatch: {path}")
            if not (frame.tweet_count.eq(frame.scored_tweet_count + frame.inference_failure_count).all()
                    and frame.sentiment_missing.eq(frame.mean_sentiment.isna()).all()
                    and frame.sentiment_missing.eq(frame.scored_tweet_count.eq(0)).all()
                    and frame.std_sentiment.isna().eq(frame.scored_tweet_count.lt(2)).all()):
                raise ValueError(f"Daily scoring counts and missingness disagree: {path}")
            daily[policy, method] = frame
    return market, daily, used


def check_prefix(market, daily, config):
    """Appended observations cannot change estimates built on any checked prefix."""
    stops = [market.index.get_loc(pd.Timestamp(value, tz="UTC")) + 1
             for value in ["2022-01-06", "2022-03-01", "2022-12-31", "2023-12-31"]]
    full_market = market_features(market)
    for stop in stops:
        pd.testing.assert_frame_equal(full_market.iloc[:stop], market_features(market.iloc[:stop]))
    comparisons = 0
    for frame in daily.values():
        full, full_controls = sentiment_features(frame, config["sentiment"])
        for stop in stops:
            prefix, prefix_controls = sentiment_features(frame.iloc[:stop], config["sentiment"])
            pd.testing.assert_frame_equal(full.iloc[:stop], prefix)
            pd.testing.assert_frame_equal(full_controls.iloc[:stop], prefix_controls)
            for strategy in STRATEGIES:
                expected = treat_missing(full, strategy, config["missing_data"])
                actual = treat_missing(prefix, strategy, config["missing_data"])
                for expected_frame, actual_frame in zip(expected, actual):
                    pd.testing.assert_frame_equal(expected_frame.iloc[:stop], actual_frame)
                comparisons += 1
    return {"passed": True, "prefix_end_dates": [str(market.index[stop - 1].date()) for stop in stops],
            "market_prefixes": len(stops), "sentiment_treatment_prefix_comparisons": comparisons}


def atomic_parquet(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary)
    temporary.replace(path)


def _counts(frame):
    return {str(column): int(count) for column, count in frame.sum().items()}


def build_predictors(root, output, config, market, daily):
    semantic_definitions, control_definitions = sentiment_formulas(config["sentiment"])
    missing_settings = config["missing_data"]
    market_columns = list(market.columns)
    control_columns = list(control_definitions)
    semantic_columns = list(semantic_definitions)
    controls_by_policy, manifests, comparison = {}, {}, {}
    for policy in POLICIES:
        manifest = {"timestamp_policy": policy, "primary_experiment": "market_plus_finbert" if policy == "strict" else None,
                    "target_path": (output / "targets.parquet").relative_to(root).as_posix(),
                    "index_path": (output / "decision_index.parquet").relative_to(root).as_posix(),
                    "sequence_index_path": (output / "sequence_windows.parquet").relative_to(root).as_posix(),
                    "expanding_folds_path": (output / "validation_folds.parquet").relative_to(root).as_posix(),
                    "evaluation_masks": {"common": "supervised_eligible", "matched_policy": f"matched_{policy}_eligible",
                                         "matched_cross_policy": "matched_both_eligible"},
                    "sequence_window_days": config["sequence_lengths"],
                    "sequence_slice": "Predictors.iloc[start_position:end_position + 1], chronological order, target joins on window_end_date",
                    "groups": {"market_only": {
                        "predictor_columns": market_columns, "path": (output / "market_features.parquet").relative_to(root).as_posix()}}}
        for method in METHODS:
            original = daily[policy, method]
            semantic, controls = sentiment_features(original, config["sentiment"])
            if policy in controls_by_policy:
                pd.testing.assert_frame_equal(controls_by_policy[policy], controls)
            else:
                controls_by_policy[policy] = controls
                path = output / policy / "market_plus_coverage.parquet"
                combined = market.join(controls)
                atomic_parquet(combined, path)
                manifest["groups"]["market_plus_coverage"] = {"predictor_columns": combined.columns.tolist(),
                                                              "path": path.relative_to(root).as_posix()}
            # Preserve the full Phase 2 frame, including original score columns and NaNs.
            canonical = original.join(semantic.drop(columns=list(original.columns.intersection(semantic.columns))))
            canonical = canonical.join(controls.drop(columns=list(canonical.columns.intersection(controls.columns))))
            base = output / policy / method
            atomic_parquet(canonical, base / "canonical_sentiment.parquet")
            table_paths = {}
            stats = {"calendar_days": len(original), "days_with_observed_sentiment": int(original.mean_sentiment.notna().sum()),
                     "days_with_observed_zero_mean": int(original.mean_sentiment.eq(0).sum()),
                     "days_with_observed_mean_but_missing_dispersion": int((original.mean_sentiment.notna() & original.std_sentiment.isna()).sum()),
                     "missing_by_predictor": _counts(semantic.isna()), "strategies": {}}
            for strategy in missing_settings["strategies"]:
                values, past, fallback = treat_missing(semantic, strategy, missing_settings)
                pd.testing.assert_frame_equal(values.where(semantic.notna()), semantic)
                if strategy != "native" and values.isna().any().any():
                    raise ValueError(f"{strategy} did not fill all missing sentiment predictors")
                if strategy == "native":
                    pd.testing.assert_frame_equal(values, semantic)
                else:
                    pd.testing.assert_frame_equal(past | fallback, semantic.isna())
                path = base / f"predictors_{strategy}.parquet"
                atomic_parquet(market.join(controls).join(values), path)
                table_paths[strategy] = path.relative_to(root).as_posix()
                stats["strategies"][strategy] = {"filled_from_history": _counts(past), "filled_by_fallback": _counts(fallback),
                                                 "remaining_missing": _counts(values.isna()), "observed_values_preserved": True}
            manifest["groups"][f"market_plus_{method}"] = {
                "predictor_columns": market_columns + control_columns + semantic_columns,
                "paths_by_treatment": table_paths,
                "canonical_sentiment_path": (base / "canonical_sentiment.parquet").relative_to(root).as_posix(),
            }
            comparison[f"{policy}/{method}"] = stats
        manifests[policy] = manifest
    return controls_by_policy, manifests, comparison


def feature_dictionary(config):
    semantic, controls = sentiment_formulas(config["sentiment"])
    timing = "Decision cutoff is [t+1] 00:00 UTC. The market bar for day t closes at that boundary."
    text_timing = "Phase 2 policy-alignment dates through t. Day t ends at the decision cutoff [t+1] 00:00 UTC."
    return {
        "predictors": {
            name: {"group": group, "formula": formula, "availability": available}
            for group, definitions, available in (
                ("market", MARKET_FORMULAS, timing), ("coverage_control", controls, text_timing),
                ("semantic_sentiment", semantic, text_timing))
            for name, formula in definitions.items()
        },
        "outcomes_in_separate_table": {
            "target": "1 when close[t+1] > close[t], otherwise 0, including ties. Null without a next close.",
            "next_day_realized_return": "close[t+1] / close[t] - 1. Close-to-close outcome measured in fractions.",
            "target_date": "UTC bar date of the next observed close. Null without a next bar.",
            "target_available_at_utc": "End of the target date, [t+2] 00:00 UTC.",
            "decision_cutoff_utc": timing,
        },
        "missing_controls": "Original observation masks are unchanged in every treatment. The masks for mean and class proportions coincide.",
    }


def run(root, config_path):
    results, output = root / "results/phase3", root / "data/processed/phase3"
    results.mkdir(parents=True, exist_ok=True)
    report_path = results / "feature_audit.json"
    report = {"phase": 3, "status": "running", "started_at_utc": utc_now()}
    write_json(report_path, report)
    try:
        config = read_settings(config_path)
        report["preservation_before"] = verify_previous(root)
        market, daily, inputs = read_inputs(root, config)
        report["input_sha256"] = inputs
        report["config_sha256"] = sha256(config_path)
        report["prefix_invariance"] = check_prefix(market, daily, config)
        LOG.info("Verified accepted inputs and causal prefixes for all six sentiment tables")
        features = market_features(market)
        targets = make_targets(market.close)
        atomic_parquet(features, output / "market_features.parquet")
        atomic_parquet(targets, output / "targets.parquet")
        controls, manifests, comparison = build_predictors(root, output, config, features, daily)
        covered = {policy: frame.sentiment_missing.eq(0) for policy, frame in controls.items()}
        index = make_index(targets, features, covered, config["split_years"])
        sequences = make_sequences(index, config["sequence_lengths"])
        folds = make_folds(index, targets, config["validation_folds"], config["sequence_lengths"])
        atomic_parquet(index, output / "decision_index.parquet")
        atomic_parquet(sequences, output / "sequence_windows.parquet")
        atomic_parquet(folds, output / "validation_folds.parquet")

        eligible = index.loc[index.supervised_eligible]
        report["rows"] = {"calendar": len(market), "available_targets": int(targets.target.notna().sum()),
                          "supervised_eligible": len(eligible), "unavailable_targets": int(targets.target.isna().sum())}
        first_ready = features.notna().all(axis=1).idxmax()
        report["market_warmup"] = {"initial_unusable_rows": int((market.index < first_ready).sum()),
                                   "first_complete_decision_date": str(first_ready.date()),
                                   "incomplete_rows_after_warmup": int((~index.market_ready & (index.index >= first_ready)).sum()),
                                   "missing_by_feature": _counts(features.isna())}
        report["feature_counts"] = {group: len(spec["predictor_columns"]) for group, spec in manifests["strict"]["groups"].items()}
        report["leakage_checks"] = {
            "physical_target_separation": True, "split_key": "target_date",
            "prefix_invariance_checked": True, "whole_day_cutoff": "[t+1] 00:00 UTC, including the close of bar t",
            "selection_scope": "Feature formulas, candidate treatments and fold boundaries fixed in code/config. No 2024 outcomes used for selection or summarized.",
            "phase4_preprocessing": "Fit scalers, encoders and other model preprocessing on the applicable training fold only.",
        }
        summary = {
            "split_years": config["split_years"], "raw_labeled_counts_before_warmup": split_counts(index),
            "eligible_common_counts": split_counts(eligible),
            "matched_counts": {column: split_counts(index.loc[index[column]]) for column in index.filter(regex=r"^matched_.*_eligible$")},
            "eligible_decision_target_ranges": {
                split: {"first_decision_date": str(part.index[0].date()), "last_decision_date": str(part.index[-1].date()),
                        "first_target_date": str(part.target_date.iloc[0].date()), "last_target_date": str(part.target_date.iloc[-1].date())}
                for split, part in eligible.groupby("split", sort=False)
            },
            "folds": [
                {"fold": int(fold), "role": role, "count": len(part),
                 "first_target_date": str(part.target_date.min().date()), "last_target_date": str(part.target_date.max().date()),
                 "sequence_eligible_counts": _counts(part.filter(regex=r"^sequence_"))}
                for (fold, role), part in folds.groupby(["fold", "role"], sort=False)
            ],
            "sequences": {str(length): {"common": split_counts(part), **{
                name: split_counts(part.loc[part[name]]) for name in index.filter(regex=r"^matched_.*_eligible$")
            }} for length, part in sequences.groupby("window_days", sort=False)},
        }
        write_json(results / "feature_dictionary.json", feature_dictionary(config))
        write_json(results / "missing_data_comparison.json", {
            "settings": config["missing_data"], "count_scope": "All calendar rows including warm-up and final unlabeled day. Predictor missingness only.",
            "variants": comparison,
        })
        write_json(results / "split_summary.json", summary)
        for policy, manifest in manifests.items():
            write_json(results / f"experiment_manifest_{policy}.json", manifest)

        from .plots import make_plots
        report["plots"] = make_plots(features, daily, config, results / "plots", root)
        report["preservation_after"] = verify_previous(root)
        report["artifacts"] = {path.relative_to(root).as_posix(): sha256(path)
                               for path in sorted(list(output.rglob("*.parquet")) + list(results.glob("*.json")) + list((results / "plots").glob("*.png")))
                               if path != report_path}
        report["status"] = "completed"
        LOG.info("Phase 3 prepared %d supervised decision dates", len(eligible))
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["finished_at_utc"] = utc_now()
        write_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(root, args.config or root / "config/phase3.yaml")
