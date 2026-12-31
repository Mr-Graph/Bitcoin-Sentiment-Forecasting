"""Open held-out labels only after verifying the prediction and fitted-model seal."""
import logging

import numpy as np
import pandas as pd

from ..forecasting.evaluate import COHORTS, cohort_frame, metrics, paired
from ..forecasting.data import GROUPS, read_json
from ..io import sha256, utc_now, write_json
from .inputs import BOUNDARY, END, TEST_DATES, identity, specifications
from .uncertainty import moving_block_indices, paired_intervals

LOG = logging.getLogger(__name__)
PERFORMANCE = ["accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]


def verify_seal(root, folder, frozen, plan):
    seal = read_json(folder / "prediction_seal.json")
    for path, spec in [(folder / "test_predictions.parquet", "prediction_sha256"),
                       (folder / "final_model_manifest.json", "model_manifest_sha256")]:
        if sha256(path) != seal[spec]:
            raise ValueError(f"Sealed artifact has changed: {path.name}")
    if (seal["target_labels_loaded_for_scoring"]
            or seal["frozen_manifest_sha256"] != sha256(root / "results/phase4a/selected_configs.json")
            or seal["bootstrap_plan_sha256"] != identity(plan)):
        raise ValueError("Sealed refit does not match the frozen selection and bootstrap plan")
    manifest = read_json(folder / "final_model_manifest.json")
    configs, aliases, phase3 = specifications(root, frozen)
    if (manifest["experiments"] != aliases or manifest["threshold"] != frozen["threshold"]
            or manifest["primary_comparison"] != frozen["primary_comparison"]
            or manifest["bootstrap_plan"] != plan or set(manifest["configurations"]) != set(configs)):
        raise ValueError("Sealed experiments differ from the frozen configuration list")
    for key, metadata in manifest["configurations"].items():
        if metadata["specification"] != configs[key]:
            raise ValueError("A fitted configuration differs from its frozen specification")
        items = metadata["fits"] + ([metadata["preprocessing"]] if metadata["preprocessing"] else [])
        for item in items:
            if sha256(root / item["path"]) != item["sha256"]:
                raise ValueError(f"Fitted model or scaler has changed: {item['path']}")
    return seal, manifest, phase3


def check_predictions(predictions, manifest, index):
    expected_columns = {"date", "target_date", "decision_cutoff_utc", "configuration_id", "seed",
                        "probability", "prediction", *index.filter(regex="^matched_").columns}
    if set(predictions.columns) != expected_columns:
        raise ValueError("Unexpected columns in sealed prediction table")
    if (predictions.duplicated(["configuration_id", "seed", "target_date"]).any()
            or not predictions.prediction.isin([0, 1]).all()
            or set(predictions.configuration_id) != set(manifest["configurations"])):
        raise ValueError("Unrecognized configuration, duplicate prediction or invalid class")
    frames = {}
    context = ["target_date", "decision_cutoff_utc", *index.filter(regex="^matched_").columns]
    for key, rows in predictions.groupby("configuration_id", sort=False):
        config = manifest["configurations"][key]
        spec = config["specification"]
        seeds = [str(seed) for seed in spec["seeds"]]
        if spec["model"] == "gru":
            seeds += ["ensemble"]
        elif not seeds:
            seeds = ["hard"]
        if set(rows.seed) != set(seeds):
            raise ValueError("Missing or unexpected seed predictions")
        for seed, part in rows.groupby("seed", sort=False):
            part = part.sort_values("target_date").reset_index(drop=True)
            if not pd.DatetimeIndex(part.target_date).equals(TEST_DATES):
                raise ValueError("Each frozen seed must predict all held-out dates")
            pd.testing.assert_frame_equal(part.set_index("date")[context], index[context])
            if seed == "hard":
                if not part.probability.isna().all():
                    raise ValueError("Hard baseline produced probabilities")
            elif not (part.probability.between(0, 1).all()
                      and part.prediction.eq(part.probability.ge(spec["threshold"]).astype(int)).all()):
                raise ValueError("Probability or classification threshold mismatch")
            frames[key, seed] = part
        if spec["model"] == "gru":
            average = np.mean([frames[key, seed].probability.to_numpy() for seed in seeds[:-1]], axis=0)
            np.testing.assert_allclose(frames[key, "ensemble"].probability, average, atol=1e-7, rtol=0)
    return frames


def load_heldout_labels(path):
    frame = pd.read_parquet(path, columns=["target", "target_date"],
                            filters=[("target_date", ">=", BOUNDARY), ("target_date", "<", END)])
    if not pd.DatetimeIndex(frame.target_date).equals(TEST_DATES) or not frame.target.isin([0, 1]).all():
        raise ValueError("Expected exactly 366 sorted binary held-out targets")
    return frame


def comparisons(manifest, scored):
    def output(name):
        key = manifest["experiments"][name]["configuration_id"]
        return scored[key, manifest["configurations"][key]["summary_seed"]]

    rows = []

    def compare(branch, model, group, other_branch, reference, cohorts, label):
        left_name, right_name = f"{branch}/{model}/{group}", f"{other_branch}/{model}/{reference}"
        for cohort in cohorts:
            rows.append({
                "experiment": label, "model": model, "group": group, "reference": reference,
                "left_experiment_id": left_name, "right_experiment_id": right_name, "cohort": cohort,
                **paired(cohort_frame(output(left_name), cohort), cohort_frame(output(right_name), cohort)),
            })

    for model in ("logistic", "xgboost", "gru"):
        for group in list(GROUPS)[1:]:
            references = ["market_only"] if group == "market_plus_coverage" else ["market_only", "market_plus_coverage"]
            for branch in ("independent", "controlled", "retrospective"):
                cohorts = ["common", "matched_retrospective" if branch == "retrospective" else "matched_strict",
                           "matched_cross_policy"]
                for reference in references:
                    other = "independent" if branch == "retrospective" and reference == "market_only" else branch
                    compare(branch, model, group, other, reference, cohorts, branch)
            compare("retrospective", model, group, "independent", group,
                    ["common", "matched_cross_policy"], "retrospective_minus_strict")
    return pd.DataFrame(rows), output


def make_statistics(output, primary, plan):
    analyses = []
    for block in plan["block_days"]:
        indices = moving_block_indices(len(TEST_DATES), block, plan["resamples"], plan["seed"])
        for branch in ("independent", "controlled"):
            left = output(f"{branch}/{primary['family']}/{primary['group']}")
            right = output(f"{branch}/{primary['family']}/{primary['reference']}")
            pd.testing.assert_frame_equal(left[["target_date", "target"]], right[["target_date", "target"]])
            for cohort in (primary["cohort"], primary["additional_locked_cohort"]):
                mask = np.ones(len(left), dtype=bool) if cohort == "common" else left[COHORTS[cohort]].to_numpy()
                result = paired_intervals(left.target, left.prediction, right.prediction, mask, indices, plan["confidence"])
                analyses.append({"comparison": branch, "cohort": cohort, "block_days": block, **result})
    return {
        "plan": plan, "primary": primary, "analyses": analyses,
        "method": ("Non-circular overlapping calendar blocks sampled uniformly with replacement. "
                   "Concatenate blocks and truncate to 366 dates. Apply the matched mask after sampling. "
                   "Use paired correctness differences and percentile quantiles. Accuracy excludes empty matched "
                   "samples. Balanced accuracy also excludes samples lacking either class."),
        "assumptions": ("Approximate intervals describe the fixed fitted predictions on this calendar and assume "
                        "dependence is captured sufficiently by the chosen block length. They do not incorporate "
                        "refit uncertainty, model selection uncertainty or regime changes. Non-circular blocks "
                        "weight edge dates less often. The 14-day result is a dependence sensitivity check."),
        "multiplicity": ("The independent common-cohort 7-day comparison is primary. The controlled and matched "
                         "comparisons and 14-day intervals are supporting diagnostics. Intervals are nominal and "
                         "unadjusted. Other comparisons are exploratory, with multiple comparisons and no replacement primary."),
    }


def score(root, folder, frozen, plan):
    seal, manifest, phase3 = verify_seal(root, folder, frozen, plan)
    predictions = pd.read_parquet(folder / "test_predictions.parquet")
    if len(predictions) != seal["prediction_rows"]:
        raise ValueError("Prediction count differs from the seal")
    index = pd.read_parquet(root / phase3["index_path"])
    index = index.loc[index.supervised_eligible & index.split.eq("test")]
    frames = check_predictions(predictions, manifest, index)
    LOG.info("Verified saved predictions and model hashes. Opening the held-out binary labels for scoring.")
    opened_at = utc_now()
    labels = load_heldout_labels(root / phase3["target_path"])
    for key, frame in frames.items():
        scored = frame.merge(labels[["target"]], left_on="date", right_index=True, validate="one_to_one", how="left")
        if scored.target.isna().any():
            raise ValueError("Prediction and outcome dates differ")
        frames[key] = scored.assign(fold=scored.target_date.dt.quarter)
    validation = pd.read_csv(root / "results/phase4a/validation_model_comparison.csv")
    main_rows, quarterly, sides, seed_rows = [], [], [], []
    for name, alias in manifest["experiments"].items():
        key = alias["configuration_id"]
        config = manifest["configurations"][key]
        meta = {"experiment_id": name, **alias, "treatment": config["specification"]["treatment"],
                "seed": config["summary_seed"], "train_rows": config["train_rows"],
                "parameter_count_per_fit": config["fits"][0]["parameter_count"],
                "parameter_count_total": sum(fit["parameter_count"] for fit in config["fits"]),
                "train_seconds": sum(fit["train_seconds"] for fit in config["fits"]),
                "inference_seconds": sum(fit["inference_seconds"] for fit in config["fits"]),
                "scaler_preparation_seconds": config["scaler_seconds"], "device": config["device"]}
        frame = frames[key, config["summary_seed"]]
        for cohort in COHORTS:
            subset = cohort_frame(frame, cohort)
            observed = metrics(subset)
            main_rows.append({**meta, "cohort": cohort, **observed})
            prior = validation.loc[validation.run_id.eq(alias["phase4a_run_id"]) & validation.cohort.eq(cohort)]
            if len(prior) != 1:
                raise ValueError("Accepted validation metrics have no unique run/cohort match")
            old = prior.iloc[0]
            changes = {f"delta_{m}": observed[m] - old[m] if observed[m] is not None and pd.notna(old[m]) else None
                       for m in PERFORMANCE}
            for name_metric in [*PERFORMANCE, "rows", "negative", "positive", "tn", "fp", "fn", "tp"]:
                changes[f"validation_{name_metric}"] = old[name_metric]
                changes[f"test_{name_metric}"] = observed[name_metric]
            sides.append({**meta, "cohort": cohort, **changes})
            for quarter, rows in subset.groupby("fold"):
                quarterly.append({**meta, "cohort": cohort, "quarter": f"2024Q{quarter}", **metrics(rows)})
            if alias["model"] == "gru":
                per_seed = []
                for seed in config["specification"]["seeds"]:
                    result = metrics(cohort_frame(frames[key, str(seed)], cohort))
                    per_seed.append(result)
                    seed_rows.append({**meta, "seed": str(seed), "cohort": cohort, **result})
                dispersion = pd.DataFrame(per_seed)[PERFORMANCE].std(ddof=1)
                seed_rows.append({**meta, "seed": "sample_seed_std", "cohort": cohort, **dispersion.to_dict()})
    main, comparison, quarter = pd.DataFrame(main_rows), pd.DataFrame(sides), pd.DataFrame(quarterly)
    ablations, output = comparisons(manifest, frames)
    statistics = make_statistics(output, frozen["primary_comparison"], plan)
    main.to_csv(folder / "test_model_comparison.csv", index=False)
    comparison.to_csv(folder / "validation_vs_test.csv", index=False)
    quarter.to_csv(folder / "quarterly_test_metrics.csv", index=False)
    ablations.to_csv(folder / "test_ablation_results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(folder / "gru_test_seed_metrics.csv", index=False)
    write_json(folder / "statistical_analysis.json", statistics)
    from .plots import make_plots
    make_plots(folder, main, comparison, quarter, ablations, statistics, output)
    return {
        "refit_seal": seal, "heldout_labels_opened_at_utc": opened_at,
        "test_class_counts": {"0": int(labels.target.eq(0).sum()), "1": int(labels.target.eq(1).sum())},
        "test_rows": len(labels), "matched_strict_test_rows": int(index.matched_strict_eligible.sum()),
        "matched_retrospective_test_rows": int(index.matched_retrospective_eligible.sum()),
        "trained_members": sum(len(entry["fits"]) for entry in manifest["configurations"].values()),
        "probability_threshold": frozen["threshold"],
        "output_sha256": {str(p.relative_to(root)): sha256(p) for p in sorted(folder.rglob("*"))
                          if p.is_file() and p.name not in {"test_audit.json", "pytest_results.xml"}},
    }
