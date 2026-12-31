"""Static figures for policy coverage, uncertainty and gap attribution."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import seaborn as sns


def comparison_plots(strict_daily, retro_daily, stage_monthly, gap_totals, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    paths = []

    def save(fig, name):
        fig.savefig(folder / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(folder / name))

    fig, axes = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    for ax, (label, daily) in zip(axes, [("Strict primary", strict_daily), ("Retrospective sensitivity", retro_daily)]):
        ax.plot(daily.index, daily.tweet_count, lw=0.8, color="#196985")
        ax.fill_between(daily.index, 0, daily.collection_uncertain_tweet_count, color="#de9043", alpha=0.7,
                        label="Collection time uncertain")
        ax.set(title=label, ylabel="Retained tweets")
        ax.legend(loc="upper right")
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axes[-1].set_xlabel("UTC alignment day (retrospective may assume publication day)")
    save(fig, "daily_policy_comparison.png")

    rows = []
    for policy, daily in [("strict", strict_daily), ("retrospective", retro_daily)]:
        for year, group in daily.groupby(daily.index.year):
            rows.append({"policy": policy, "year": str(year),
                         "days_with_text": int(group.tweet_count.gt(0).sum()),
                         "uncertain_only_days": int(group.coverage_relies_entirely_on_uncertain_collection.sum())})
    annual = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=annual, x="year", y="days_with_text", hue="policy", ax=ax,
                palette={"strict": "#196985", "retrospective": "#de9043"})
    ax.set(title="Annual text coverage under each timestamp policy", xlabel="UTC year", ylabel="Days with retained text", ylim=(0, 370))
    save(fig, "annual_coverage_comparison.png")

    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    for ax, policy in zip(axes, ["strict", "retrospective"]):
        selected = stage_monthly.loc[stage_monthly.policy.eq(policy) & stage_monthly.date_basis.eq("alignment")]
        pivot = selected.pivot(index="stage_order", columns="month", values="days_with_tweets")
        labels = selected[["stage_order", "stage"]].drop_duplicates().sort_values("stage_order").stage.str.replace("_", " ")
        sns.heatmap(pivot, ax=ax, vmin=0, vmax=31, cmap="YlGnBu", yticklabels=labels,
                    cbar_kws={"label": "Covered days per month"})
        ax.set(title=policy.title() + ": monthly coverage after each filter", xlabel="UTC month", ylabel="Cumulative filter stage")
    axes[-1].tick_params(axis="x", rotation=60)
    save(fig, "per_stage_monthly_coverage.png")

    selected = gap_totals.loc[gap_totals.date_basis.eq("alignment")]
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(data=selected, y="stage", x="days_with_tweets", hue="policy", orient="h", ax=ax,
                palette={"strict": "#196985", "retrospective": "#de9043"})
    ax.set(title="Coverage within the original 132-day strict gap", xlabel="Covered days within 2022-01-07 to 2022-05-18", ylabel="Cumulative filter stage")
    save(fig, "strict_gap_filter_attribution.png")
    return paths
