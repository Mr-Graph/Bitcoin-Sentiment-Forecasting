"""Figures for the frozen 2023 validation and 2024 test comparisons."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve


FAMILIES = ["logistic", "xgboost", "gru"]
GROUP_LABELS = ["Market", "Coverage", "VADER", "FinBERT", "CryptoBERT"]
COLORS = ["#516681", "#8e91a9", "#bc8035", "#177c76", "#80577c"]


def make_plots(folder, main, comparison, quarter, ablations, statistics, output):
    path = folder / "plots"
    path.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(path / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    selected = comparison.loc[comparison.experiment.eq("independent") & comparison.cohort.eq("common")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        runs = selected.loc[selected.model.eq(family)]
        x = np.arange(len(runs))
        ax.bar(x - .18, runs.validation_balanced_accuracy, .36, label="2023 validation", color="#90a1b2")
        ax.bar(x + .18, runs.test_balanced_accuracy, .36, label="2024 held-out", color="#177c76")
        ax.set_xticks(x, GROUP_LABELS, rotation=30)
        ax.set_title(family)
        ax.axhline(.5, ls=":", color="black", lw=.8)
    axes[0].set_ylabel("Balanced accuracy")
    axes[-1].legend()
    fig.suptitle("Strict independently selected configurations")
    save(fig, "validation_vs_test")

    baselines = main.loc[main.experiment.eq("baseline") & main.cohort.eq("common")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, family in zip(axes, FAMILIES):
        runs = selected.loc[selected.model.eq(family)]
        ax.bar(GROUP_LABELS, runs.test_balanced_accuracy, color=COLORS)
        for value, color, name in zip(baselines.balanced_accuracy, ["#393939", "#b34b3c"], baselines.model):
            ax.axhline(value, color=color, ls="--", lw=1, label=name.title())
        ax.tick_params(axis="x", rotation=30)
        ax.set_title(family)
    axes[0].set_ylabel("Balanced accuracy")
    axes[-1].legend()
    fig.suptitle("2024 held-out model comparison with hard baselines")
    save(fig, "heldout_model_comparison")

    primary = statistics["primary"]
    codes = [f"independent/{primary['family']}/{primary[k]}" for k in ("group", "reference")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, name, label in zip(axes, codes, ["FinBERT-enhanced", "Coverage-only"]):
        row = main.loc[main.experiment_id.eq(name) & main.cohort.eq("common")].iloc[0]
        values = [[row.tn, row.fp], [row.fn, row.tp]]
        ax.imshow(values, cmap="Blues", vmin=0, vmax=row[["negative", "positive"]].max())
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(values[i][j]), ha="center", va="center")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="Actual class", title=label)
    fig.suptitle("2024 strict logistic regression confusion matrices")
    save(fig, "primary_confusion_matrices")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for family, ax in zip(FAMILIES, axes):
        for (_, row), label, color in zip(selected.loc[selected.model.eq(family)].iterrows(), GROUP_LABELS, COLORS):
            frame = output(row.experiment_id)
            fpr, tpr, _ = roc_curve(frame.target, frame.probability)
            ax.plot(fpr, tpr, color=color, lw=1.2, label=f"{label} ({row.test_roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], ls=":", color="gray")
        ax.set(title=family, xlabel="False positive rate")
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("2024 held-out ROC curves · strict probabilistic models")
    save(fig, "heldout_roc")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    rows = ablations.loc[ablations.reference.eq("market_plus_coverage") & ablations.cohort.eq("common")]
    for family, ax in zip(FAMILIES, axes):
        for i, branch in enumerate(["independent", "controlled", "retrospective"]):
            values = rows.loc[rows.experiment.eq(branch) & rows.model.eq(family), "delta_balanced_accuracy"]
            ax.bar(np.arange(3) + .25 * i, values * 100, width=.24, label=branch.title())
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_xticks(np.arange(3) + .25, GROUP_LABELS[2:])
        ax.set_title(family)
    axes[0].set_ylabel("Balanced accuracy difference (pp)")
    axes[-1].legend(fontsize=8)
    fig.suptitle("2024 sentiment feature ablations versus coverage-only")
    save(fig, "heldout_ablation")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    points = statistics["analyses"]
    names = [f"{i['comparison'].title()} / {i['cohort'].replace('_', ' ')} / {i['block_days']}d" for i in points]
    for ax, metric in zip(axes, ["accuracy", "balanced_accuracy"]):
        for y, record in enumerate(points):
            result = record[metric]
            if result["interval"] is not None:
                lo, hi = result["interval"]
                ax.hlines(y, 100 * lo, 100 * hi, color="#177c76")
                ax.scatter(100 * result["observed_difference"], y, color="#177c76", s=24)
        ax.axvline(0, color="black", ls=":", lw=.8)
        ax.set(title=metric.replace("_", " ").title(), xlabel="FinBERT minus coverage (pp)")
    axes[0].set_yticks(range(len(points)), names, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("2024 paired improvements and nominal 95% calendar-block intervals")
    save(fig, "paired_confidence_intervals")

    fig, ax = plt.subplots(figsize=(9, 4))
    for branch, style in [("independent", "-"), ("controlled", "--")]:
        for key, color in [("group", "#177c76"), ("reference", "#516681")]:
            name = f"{branch}/{primary['family']}/{primary[key]}"
            table = quarter.loc[quarter.experiment_id.eq(name) & quarter.cohort.eq("common")]
            label = "FinBERT" if key == "group" else "Coverage"
            ax.plot(table.quarter, table.balanced_accuracy, color=color, ls=style, marker="o",
                    label=f"{label} / {branch}")
    ax.axhline(.5, color="gray", ls=":", lw=.8)
    ax.set(title="2024 strict logistic regression by quarter · descriptive only", ylabel="Balanced accuracy")
    ax.legend(ncol=2, fontsize=8)
    save(fig, "quarterly_performance")
