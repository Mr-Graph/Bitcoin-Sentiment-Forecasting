"""Descriptive score/class distributions and unfilled daily sentiment series."""
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


def comparison_plots(policy, tweet_tables, daily_tables, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    palette = {"vader": "#247b91", "finbert": "#db8242", "cryptobert": "#7160aa"}
    saved = []

    def save(fig, suffix):
        path = folder / (policy + "_" + suffix + ".png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    fig, ax = plt.subplots(figsize=(10, 4))
    for method, frame in tweet_tables.items():
        good = frame.loc[frame.prediction_status.eq("success")]
        ax.hist(good.sentiment_score, bins=np.linspace(-1, 1, 51), density=True,
                histtype="step", linewidth=1.6, label=method, color=palette[method])
    ax.set(title=policy.title() + ": tweet sentiment distributions", xlabel="Continuous score (VADER compound; neural P(positive)-P(negative))", ylabel="Density")
    ax.legend()
    save(fig, "score_distributions")

    classes = []
    for method, frame in tweet_tables.items():
        good = frame.loc[frame.prediction_status.eq("success")]
        for label in ["negative", "neutral", "positive"]:
            classes.append({"method": method, "class": label,
                            "proportion": float(good.predicted_class.eq(label).mean()) if len(good) else np.nan})
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=pd.DataFrame(classes), x="class", y="proportion", hue="method", palette=palette, ax=ax)
    ax.set(title=policy.title() + ": canonical class proportions", xlabel="Negative/bearish, neutral, positive/bullish", ylabel="Proportion of successfully scored tweets", ylim=(0, 1))
    save(fig, "class_distributions")

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True, sharey=True)
    for ax, (method, daily) in zip(axes, daily_tables.items()):
        # Missing dates stay NaN, so lines stop at gaps; no smoothing or interpolation.
        ax.plot(daily.index, daily.mean_sentiment, color=palette[method], lw=0.8)
        ax.axhline(0, color="gray", lw=0.6)
        ax.set(title=policy.title() + " / " + method, ylabel="Daily mean", ylim=(-1.05, 1.05))
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("UTC policy-alignment day; gaps have no valid sentiment")
    save(fig, "daily_sentiment")

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (left, right) in zip(axes, combinations(tweet_tables, 2)):
        a = daily_tables[left].mean_sentiment
        b = daily_tables[right].mean_sentiment
        common = pd.concat([a.rename(left), b.rename(right)], axis=1).dropna()
        ax.scatter(common[left], common[right], s=8, alpha=0.45, color=palette[left])
        ax.plot([-1, 1], [-1, 1], color="gray", lw=0.7)
        ax.set(xlabel=left, ylabel=right, xlim=(-1, 1), ylim=(-1, 1), title=f"{len(common)} common days")
    fig.suptitle(policy.title() + ": daily mean agreement (not accuracy)")
    save(fig, "daily_pairwise_scores")
    return saved
