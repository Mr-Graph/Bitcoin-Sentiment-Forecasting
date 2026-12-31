"""Static plots with the theoretical diagnostic kept separate from open fills."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .calendar import SCENARIO_LABELS
from .inputs import CANONICAL

PALETTE = ["#197b71", "#5a6a9c", "#b78246", "#8f587d", "#667937", "#222c38", "#969696"]


def make_plots(folder, config, summary, daily, trades):
    output = folder / "plots"
    output.mkdir(exist_ok=True)
    primary = config["primary_experiment"]
    fee = config["primary_cost_bps"]
    scenario = config["primary_scenario"]
    one = daily.loc[daily.scenario.eq(scenario) & daily.cost_bps.eq(fee)]
    focus = [primary, "independent/logistic/market_only", "independent/logistic/market_plus_coverage", "buy_and_hold"]
    colors = dict(zip(CANONICAL, PALETTE))

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / (name + ".png"), dpi=145, bbox_inches="tight")
        plt.close(fig)

    def dates(ax):
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(alpha=.22)
        ax.set_xlabel("2024 UTC")

    def series(ax, source, strategies, column, scale=1):
        for name in strategies:
            values = source.loc[source.strategy.eq(name)]
            marks, numbers = values.mark_date.tolist(), (values[column] * scale).tolist()
            if column == "equity_usd":
                marks.insert(0, values.execution_date.iloc[0])
                numbers.insert(0, config["initial_equity_usd"])
            ax.plot(marks, numbers, color=colors[name], label=CANONICAL[name],
                    lw=1.6 if name in (primary, "buy_and_hold") else 1.05)

    fig, ax = plt.subplots(figsize=(11, 4.8))
    series(ax, one, focus, "equity_usd")
    dates(ax)
    ax.set(title="Delayed open · simulated net equity at 10 bps", ylabel="Portfolio equity (USD)")
    ax.legend(ncol=2)
    save(fig, "equity_delayed_open")

    fig, ax = plt.subplots(figsize=(11, 4.4))
    series(ax, one, focus, "drawdown", 100)
    dates(ax)
    ax.set(title="Delayed open · drawdown from prior net equity peak at 10 bps", ylabel="Drawdown (%)")
    ax.legend(ncol=2)
    save(fig, "drawdowns_delayed_open")

    fig, axes = plt.subplots(2, 1, figsize=(11, 5.4), sharex=True, sharey=True)
    for ax, strategy in zip(axes, [primary, "buy_and_hold"]):
        data = one.loc[one.strategy.eq(strategy)]
        values = data.net_daily_return * 100
        ax.bar(data.mark_date, values, width=.85, color=np.where(values.ge(0), "#197b71", "#a45152"))
        ax.set_title(CANONICAL[strategy], loc="left", fontsize=10)
        ax.set_ylabel("Net return (%)")
        ax.grid(axis="y", alpha=.22)
    dates(axes[-1])
    fig.suptitle("Delayed open · net daily returns at 10 bps, including cash intervals")
    save(fig, "daily_returns_delayed_open")

    fig, ax = plt.subplots(figsize=(11, 4.3))
    for offset, strategy in enumerate([primary, "buy_and_hold"]):
        data = one.loc[one.strategy.eq(strategy)].copy()
        periods = (data.mark_date - pd.Timedelta(nanoseconds=1)).dt.strftime("%b")
        monthly = (1 + data.net_daily_return).groupby(periods, sort=False).prod() - 1
        ax.bar(np.arange(len(monthly)) + (.35 * offset - .175), monthly * 100, width=.35,
               color=colors[strategy], label=CANONICAL[strategy])
    ax.set_xticks(np.arange(len(monthly)), monthly.index)
    ax.axhline(0, color="#353535", lw=.7)
    ax.set(title="Delayed open · compounded monthly returns at 10 bps", ylabel="Net monthly return (%)")
    ax.legend()
    save(fig, "monthly_returns_delayed_open")

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for key in CANONICAL:
        subset = summary.loc[summary.scenario.eq(scenario) & summary.strategy.eq(key)].sort_values("cost_bps")
        ax.plot(subset.cost_bps, subset.cumulative_net_return * 100, marker="o", ms=4,
                color=colors[key], label=CANONICAL[key])
    ax.axvline(fee, color="gray", ls=":", lw=1)
    ax.set(title="Delayed open · sensitivity to one-way cost assumptions", xlabel="Trading cost (bps per side)",
           ylabel="Cumulative net return (%)")
    ax.set_xticks(config["costs_bps"])
    ax.grid(alpha=.22)
    ax.legend(ncol=2, fontsize=9)
    save(fig, "transaction_cost_sensitivity")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    timing = summary.loc[summary.cost_bps.eq(fee)]
    labels = [CANONICAL[key] for key in focus]
    for i, timing_scenario in enumerate(["delayed_open", "immediate_open"]):
        values = timing.loc[timing.scenario.eq(timing_scenario)].set_index("strategy").loc[focus].cumulative_net_return
        axes[0].barh(np.arange(len(focus)) + (i - .5)*.35, values * 100, height=.32,
                     label=SCENARIO_LABELS[timing_scenario], color=["#197b71", "#8594a4"][i])
    axes[0].legend(fontsize=8)
    axes[0].set_title("Same realizable open-price calendar")
    values = timing.loc[timing.scenario.eq("idealized_close")].set_index("strategy").loc[focus].cumulative_net_return
    axes[1].barh(np.arange(len(focus)), values * 100, height=.55, color="#97744b")
    axes[1].set_title("Theoretical diagnostic · full close calendar")
    for ax in axes:
        ax.set_yticks(np.arange(len(focus)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color="gray", lw=.7)
        ax.set_xlabel("Cumulative net return at 10 bps (%)")
    save(fig, "execution_timing_sensitivity")

    fig, ax = plt.subplots(figsize=(9, 5))
    risk = timing.loc[timing.scenario.eq(scenario)]
    other = risk.loc[~risk.strategy.isin(CANONICAL)]
    ax.scatter(other.annualized_volatility * 100, other.annualized_geometric_return * 100, s=14,
               color="#c8cbd0", label="Other frozen configurations")
    for key in CANONICAL:
        row = risk.loc[risk.strategy.eq(key)].iloc[0]
        ax.scatter(row.annualized_volatility * 100, row.annualized_geometric_return * 100, s=46,
                   color=colors[key], label=CANONICAL[key])
    ax.set(title="Delayed open · annualized risk and return at 10 bps",
           xlabel="Sample volatility, annualized (%)", ylabel="Geometric net return, annualized (%)")
    ax.grid(alpha=.22)
    ax.legend(ncol=2, fontsize=8)
    save(fig, "risk_return_delayed_open")

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    data = one.loc[one.strategy.eq(primary)]
    events = trades.loc[trades.scenario.eq(scenario) & trades.strategy.eq(primary) & trades.cost_bps.eq(fee)]
    axes[0].plot(data.execution_date, data.execution_price, color="#566476", lw=1, label="BTC open")
    axes[0].scatter(events.entry_date, events.entry_price, s=17, marker="^", color="#197b71", label="Entry")
    axes[0].scatter(events.exit_date, events.exit_price, s=17, marker="v", color="#a45152", label="Exit incl. final liquidation")
    axes[0].set_ylabel("BTC price (USD)")
    axes[0].legend(ncol=3)
    positions = pd.concat([data.set_index("execution_date").position_after_execution, pd.Series(
        [0], index=pd.DatetimeIndex([data.mark_date.iloc[-1]]))])
    axes[1].step(positions.index, positions.values, where="post", color="#197b71")
    axes[1].set_yticks([0, 1], ["Cash", "BTC"])
    dates(axes[1])
    fig.suptitle("Strict FinBERT logistic · delayed-open positions and executions at 10 bps")
    save(fig, "positions_and_trade_markers")
