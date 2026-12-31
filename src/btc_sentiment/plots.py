"""Readable static plots; all use the complete UTC research calendar."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns


def create_plots(daily, monthly, yearly, stages, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved = []

    def save(fig, name):
        fig.savefig(folder / name, dpi=160, bbox_inches="tight")
        plt.close(fig)
        saved.append(name)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(daily.index, daily.tweet_count, lw=0.8, color="#196985")
    ax.scatter(daily.index[daily.sentiment_missing], [0] * int(daily.sentiment_missing.sum()),
               s=7, color="#ba3a36", label="No retained text")
    ax.set(title="Bitcoin tweets by UTC availability day", ylabel="Retained tweets", xlabel="UTC date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.legend()
    save(fig, "daily_tweet_counts.png")

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.bar(monthly.index.strftime("%Y-%m"), monthly.tweet_count, color="#196985")
    ax.tick_params(axis="x", rotation=60)
    ax.set(title="Monthly retained Bitcoin tweets", ylabel="Tweets", xlabel="UTC month")
    save(fig, "monthly_tweet_counts.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(yearly.index.year.astype(str), yearly.tweet_count, color="#196985")
    axes[0].set(title="Yearly retained tweets", xlabel="UTC year", ylabel="Tweets")
    axes[1].bar(yearly.index.year.astype(str), yearly.days_with_tweets, label="With text", color="#196985")
    axes[1].bar(yearly.index.year.astype(str), yearly.days_missing_tweets,
                bottom=yearly.days_with_tweets, label="Missing text", color="#ba3a36")
    axes[1].set(title="Calendar coverage", xlabel="UTC year", ylabel="Days")
    axes[1].legend()
    save(fig, "yearly_tweets_and_coverage.png")

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(daily.tweet_count, bins=40, ax=ax, color="#196985")
    ax.set(title="Daily tweet counts, including zero-coverage days", xlabel="Tweets per UTC day", ylabel="Days")
    save(fig, "daily_count_distribution.png")

    heat = daily.assign(year=daily.index.year, month=daily.index.month).groupby(["year", "month"]).sentiment_missing.mean().unstack() * 100
    fig, ax = plt.subplots(figsize=(12, 3))
    sns.heatmap(heat, annot=True, fmt=".0f", vmin=0, vmax=100, cmap="YlOrRd",
                cbar_kws={"label": "Days without retained text (%)"}, ax=ax)
    ax.set(title="Missing-text coverage by UTC month", xlabel="Month", ylabel="Year")
    save(fig, "missing_text_heatmap.png")

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([s["stage"].replace("_", " ") for s in stages][::-1],
            [s["remaining"] for s in stages][::-1], color="#196985")
    ax.set(title="Preprocessing retention after each stage", xlabel="Records remaining")
    save(fig, "preprocessing_counts.png")
    return saved
