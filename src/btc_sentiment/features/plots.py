"""Descriptive predictor plots restricted to 2022 and 2023."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .transforms import treat_missing


def make_plots(market, daily, config, folder, root):
    folder.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig, name):
        path = folder / name
        fig.tight_layout()
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(path.relative_to(root).as_posix())

    market = market.loc[market.index.year < 2024]
    fig, axes = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    for ax, (column, label) in zip(axes, [
        ("return_1d", "Daily return (%)"), ("return_volatility_20d", "20-day return volatility (%)"),
        ("rsi_14d", "14-day RSI"),
    ]):
        ax.plot(market.index, market[column] * (1 if column == "rsi_14d" else 100), lw=0.8, color="#196a7c")
        ax.set_ylabel(label)
        ax.grid(alpha=0.25)
    axes[0].set_title("BTC-USD market predictors, 2022–2023 UTC")
    save(fig, "market_indicators_pre2024.png")

    fig, ax = plt.subplots(figsize=(11, 4))
    for policy, color in [("strict", "#196a7c"), ("retrospective", "#b86a28")]:
        frame = daily[policy, "finbert"]
        missing = frame.loc[frame.index.year < 2024, "sentiment_missing"].resample("MS").mean()
        ax.plot(missing.index, missing * 100, label=policy.title(), marker="o", ms=3, color=color)
    ax.set(title="Days with missing FinBERT sentiment by month, 2022–2023 UTC", ylabel="Missing days (%)", ylim=(-3, 103))
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "monthly_sentiment_missingness_pre2024.png")

    frame = daily["strict", "finbert"]
    score = frame.loc[frame.index.year < 2024, ["mean_sentiment"]]
    fig, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, sharey=True)
    for ax, strategy in zip(axes, config["missing_data"]["strategies"]):
        values, history, fallback = treat_missing(score, strategy, config["missing_data"])
        for mask, label, color in [(score.mean_sentiment.notna(), "Observed", "#196a7c"),
                                   (history.mean_sentiment, "Historical fill", "#b86a28"),
                                   (fallback.mean_sentiment, "Fallback", "#727272")]:
            ax.scatter(score.index[mask], values.loc[mask, "mean_sentiment"], s=9, label=label, color=color)
        ax.set_title(strategy.replace("_", " ").title(), loc="left", fontsize=10)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper right", ncol=3)
    axes[0].set_xlim(pd.Timestamp("2022-01-01", tz="UTC"), pd.Timestamp("2022-06-15", tz="UTC"))
    fig.suptitle("Strict FinBERT daily mean around the early-2022 coverage gap")
    fig.supylabel("Sentiment score")
    save(fig, "strict_finbert_fill_example.png")
    return paths
