"""Validation-only reports and the Phase 4B selection contract."""
import json

import pandas as pd

from ..io import write_json
from .data import GROUPS
from .evaluate import COHORTS, cohort_frame, metrics, paired
from .search import MODELS


def save_reports(folder, evaluator, selections):
    independent, controlled, retrospective = selections
    summary_rows, fold_rows, imputation_rows, ablations, seed_rows = [], [], [], [], []
    fit_records = pd.DataFrame(evaluator.fit_records)
    predictions = []
    for run in evaluator.runs.values():
        run_id = run["run_id"]
        frame = evaluator.frames[run_id]
        tags = {key: run[key] for key in ("run_id", "policy", "model", "group", "treatment")}
        tags["stages"] = "|".join(run["stages"])
        tags["parameters"] = json.dumps(run["parameters"], sort_keys=True)
        predictions.append(frame.assign(**tags))
        times = fit_records.loc[fit_records.run_id.eq(run_id)]
        main = evaluator.output(run)
        for cohort in COHORTS:
            part = cohort_frame(main, cohort)
            row = {**tags, "cohort": cohort, "seed": run["summary_seed"], **metrics(part),
                   "train_seconds_total_all_folds_and_seeds": times.train_seconds.sum(),
                   "inference_seconds_total_all_folds_and_seeds": times.inference_seconds.sum()}
            summary_rows.append(row)
            if cohort == "common" and run["policy"] == "strict" and (
                "treatment_screen" in run["stages"] or "treatment_reference" in run["stages"]
            ):
                imputation_rows.append(row)
        seed_scores = []
        for seed, items in frame.groupby("seed", sort=False):
            for cohort in COHORTS:
                for fold, part in cohort_frame(items, cohort).groupby("fold", sort=False):
                    timing = times.loc[times.fold.eq(fold)]
                    if seed != "ensemble":
                        timing = timing.loc[timing.seed.eq(int(seed))]
                    fold_rows.append({**tags, "seed": seed, "cohort": cohort, "fold": fold, **metrics(part),
                                      "train_seconds": timing.train_seconds.sum(),
                                      "inference_seconds": timing.inference_seconds.sum()})
            if len(run["seeds"]) > 1 and seed != "ensemble":
                seed_result = metrics(items)
                seed_scores.append(seed_result["balanced_accuracy"])
                seed_rows.append({**tags, "seed": seed, **seed_result})
        if seed_scores:
            series = pd.Series(seed_scores)
            seed_rows.append({**tags, "seed": "seed_summary", "balanced_accuracy": series.mean(),
                              "balanced_accuracy_seed_std": series.std(ddof=1),
                              "balanced_accuracy_seed_min": series.min(), "balanced_accuracy_seed_max": series.max(),
                              "ensemble_balanced_accuracy": run["balanced_accuracy"]})

    def add_pair(model, group, left, right, comparison, cohorts):
        for cohort in cohorts:
            ablations.append({
                "comparison": comparison, "model": model, "group": group, "cohort": cohort,
                "left_run": left["run_id"], "right_run": right["run_id"],
                "left_policy": left["policy"], "right_policy": right["policy"],
                "right_group": right["group"],
                **paired(cohort_frame(evaluator.output(left), cohort), cohort_frame(evaluator.output(right), cohort)),
            })

    for model in MODELS:
        for group in list(GROUPS)[2:]:
            for baseline in ("market_only", "market_plus_coverage"):
                for name, runs in (("independent", independent), ("shared", controlled)):
                    add_pair(model, group, runs[model, group], runs[model, baseline], name,
                             ["common", "matched_strict", "matched_cross_policy"])
                control = retrospective.get((model, baseline), independent[model, baseline])
                add_pair(model, group, retrospective[model, group], control, "retrospective_ablation",
                         ["common", "matched_retrospective", "matched_cross_policy"])
        for group in list(GROUPS)[1:]:
            add_pair(model, group, retrospective[model, group], independent[model, group], "retrospective_minus_strict",
                     ["common", "matched_cross_policy"])
        for name, runs in (("independent", independent), ("shared", controlled)):
            add_pair(model, "market_plus_coverage", runs[model, "market_plus_coverage"], runs[model, "market_only"], name,
                     ["common", "matched_strict", "matched_cross_policy"])

    summary = pd.DataFrame(summary_rows)
    ablation_table = pd.DataFrame(ablations)
    curves = pd.DataFrame(evaluator.curves)
    summary.to_csv(folder / "validation_model_comparison.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(folder / "validation_fold_metrics.csv", index=False)
    pd.DataFrame(imputation_rows).to_csv(folder / "imputation_validation_comparison.csv", index=False)
    ablation_table.to_csv(folder / "ablation_results.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(folder / "gru_seed_metrics.csv", index=False)
    curves.to_csv(folder / "gru_training_curves.csv", index=False)
    fit_records.to_csv(folder / "fit_records.csv", index=False)
    dated = pd.concat(predictions, ignore_index=True)
    dated.to_parquet(folder / "oof_predictions.parquet", index=False)
    return ablation_table, curves, fit_records, len(dated)


def freeze(folder, evaluator, selections, config_sha, library_versions):
    independent, controlled, retrospective = selections

    def pack(runs):
        return {model: {group: {**{key: run[key] for key in (
            "run_id", "policy", "parameters", "treatment", "seeds", "balanced_accuracy")},
            "predictor_columns": evaluator.study.manifests[run["policy"]]["groups"][group]["predictor_columns"]}
            for (family, group), run in runs.items() if family == model}
            for model in MODELS}

    primary_family = min(MODELS, key=lambda m: (-independent[m, "market_plus_finbert"]["balanced_accuracy"], m))
    manifest = {
        "phase": "4A", "frozen_for_phase4b": True, "config_sha256": config_sha, "libraries": library_versions,
        "threshold": evaluator.config["threshold"], "selection_metric": "pooled 2023 OOF balanced accuracy",
        "selection_detail": "Within-group staged screens choose pooled balanced accuracy. Ties sort by canonical JSON. Shortlisted GRUs are evaluated by three-seed mean probabilities with no second architecture search. The primary FinBERT family is the best shortlisted strict FinBERT by pooled balanced accuracy, with alphabetical family ties.",
        "primary_comparison": {"policy": "strict", "family": primary_family, "group": "market_plus_finbert",
                               "reference": "market_plus_coverage", "cohort": "common",
                               "additional_locked_cohort": "matched_strict", "controlled_comparison": "shared market-only hyperparameters"},
        "independent": pack(independent), "controlled": pack(controlled), "retrospective": pack(retrospective),
        "baselines": {"majority": "Majority on final training labels, ties predict 0",
                      "persistence": "1 when market return_1d is positive, otherwise 0. Both baselines emit class predictions only."},
        "final_refit": {
            "training_target_dates": "Eligible Phase 3 targets through 2023-12-31, inclusive",
            "label_availability": "Every refit label must be available at the first held-out cutoff, 2024-01-01 00:00 UTC",
            "tabular_training_rows_expected": 709, "gru_training_rows_expected": 680,
            "preprocessing": "Use frozen Phase 3 predictor allowlists and treatment. Fit StandardScaler anew on final training rows for Logistic Regression and unique feature days of final training windows for GRU. XGBoost uses original predictor scales.",
            "gru": "Restrict training endpoints to Phase 3 eligibility for 30-day windows for every selected length. Use the frozen epochs and each listed seed independently, chronological batches, and average sigmoid probabilities before thresholding.",
            "test_scoring": "Freeze models, scalers, threshold, feature groups and comparisons before opening 2024 outcomes. Use target-date split masks and common dates. Apply covered-day masks to the same predictions. No retuning, rolling model refits or test-fitted parameters.",
            "policy_sensitivity": "Use selected strict model hyperparameters and treatment with retrospective predictors. Market-only and hard baselines are policy invariant.",
        },
        "validation_interpretation": "Reuse of the 2023 validation folds for search makes these selection estimates. Final held-out performance remains unknown.",
    }
    write_json(folder / "selected_configs.json", manifest)
    return manifest


def plots(folder, evaluator, selections, ablations, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = folder / "plots"
    plot_dir.mkdir(exist_ok=True)
    independent = selections[0]
    labels = ["Market", "Coverage", "VADER", "FinBERT", "CryptoBERT"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, model in zip(axes, MODELS):
        values = [independent[model, group]["balanced_accuracy"] for group in GROUPS]
        ax.bar(labels, values, color=["#45627a", "#658590", "#b6a265", "#197c71", "#b6a265"])
        ax.axhline(.5, color="gray", ls="--", lw=1)
        ax.set_title(model.upper() if model != "logistic" else "Logistic regression")
        ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(0.35, max(.65, max(values) + .03))
    axes[0].set_ylabel("Pooled balanced accuracy")
    fig.suptitle("Selected configurations on 2023 expanding validation folds")
    fig.tight_layout()
    fig.savefig(plot_dir / "validation_balanced_accuracy.png", dpi=150)
    plt.close(fig)

    subset = ablations.loc[ablations.cohort.eq("common") & ablations.right_group.eq("market_plus_coverage")
                           & ablations.comparison.isin(["independent", "shared"])].copy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for model, ax in zip(MODELS, axes):
        for j, comparison in enumerate(["independent", "shared"]):
            values = subset.loc[subset.model.eq(model) & subset.comparison.eq(comparison), "delta_balanced_accuracy"]
            ax.bar([i + .32 * j for i in range(3)], values, width=.3, label=comparison.title())
        ax.axhline(0, color="black", lw=.8)
        ax.set_xticks([.16, 1.16, 2.16], ["VADER", "FinBERT", "CryptoBERT"])
        ax.set_title(model)
    axes[0].set_ylabel("Balanced accuracy difference")
    axes[-1].legend()
    fig.suptitle("Sentiment minus coverage-only on identical 2023 dates")
    fig.tight_layout()
    fig.savefig(plot_dir / "paired_sentiment_deltas.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    run = independent["gru", "market_plus_finbert"]["run_id"]
    for fold, ax in enumerate(axes.flat, start=1):
        for seed, points in curves.loc[curves.run_id.eq(run) & curves.fold.eq(fold)].groupby("seed"):
            ax.plot(points.epoch, points.training_loss, label=str(seed))
        ax.set_title(f"Fold {fold}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Training BCE")
    axes.flat[0].legend(title="Seed")
    fig.suptitle("Selected strict FinBERT GRU training curves")
    fig.tight_layout()
    fig.savefig(plot_dir / "gru_training_curves.png", dpi=150)
    plt.close(fig)
