"""Financial statistics over all daily holding intervals, including cash days."""
import numpy as np


FORMULAS = {
    "market_exposure": "Share of all holding intervals whose position after scheduled execution is long. Initial and terminal trades have no separate day.",
    "cumulative_gross_return": "Product of (1 + gross daily return) minus 1. Gross daily return equals mark/execution price minus 1 while long or zero in cash.",
    "cumulative_net_return": "Ending equity / initial equity - 1. Equivalent to compounding all net daily returns, including fees.",
    "annualized_geometric_return": "(Ending equity / initial equity)^(365/N) - 1, with N the number of calendar holding intervals.",
    "annualized_volatility": "Sample standard deviation (ddof=1) of all N net interval returns times sqrt(365). Undefined for fewer than two intervals.",
    "annualized_sharpe": "Arithmetic mean net daily return / sample standard deviation times sqrt(365). Zero risk-free rate. Undefined when volatility is zero or unavailable.",
    "annualized_sortino": "Mean net daily return / sqrt(mean(min(return, 0)^2)) times sqrt(365). Downside second moment uses all intervals, including cash days and nonnegative excess returns. Zero target. Undefined with no negative returns.",
    "max_drawdown": "Most negative value of net equity/running maximum equity - 1, including initial capital at the first execution timestamp. End-of-interval marks only.",
    "drawdown_peak_date": "Latest observed peak before or at the first worst trough. UTC timestamp. Null when no drawdown occurs.",
    "drawdown_trough_date": "UTC end-of-interval timestamp of the first worst drawdown. Null when no drawdown occurs.",
    "drawdown_recovery_date": "First subsequent UTC mark with equity at least the peak equity, or null if unrecovered or no drawdown.",
    "calmar": "Annualized geometric net return / absolute maximum drawdown. Undefined when drawdown is zero.",
    "completed_trade_win_rate": "Number of closed entry/exit pairs with positive net USD P&L divided by all completed trades, including terminal exits and breakeven trades. Undefined with no completed trades.",
    "profitable_invested_day_rate": "Share of long holding intervals with positive net portfolio return. Includes net entry or last liquidation fee when charged on an invested interval. A signal-driven exit to cash is a cash interval. Undefined with no long intervals.",
    "entries": "Number of transitions from cash to BTC, including the starting entry when applicable.",
    "exits": "Number of transitions from BTC to cash, including forced terminal liquidation when applicable.",
    "completed_trades": "Number of matched BTC entry and exit pairs.",
    "average_holding_days": "Mean UTC calendar day duration from entry to exit across completed trades. Undefined with no completed trades.",
    "profit_factor": "Sum of positive completed-trade net USD P&L divided by absolute sum of negative trade P&L. Undefined with no losing trades.",
    "cumulative_turnover": "Sum over all trades of fee-exclusive USD notional / marked portfolio equity immediately before that execution. Includes entry and terminal liquidation. Unit: multiples of pre-trade equity.",
    "total_traded_notional_usd": "Sum of fee-exclusive USD purchase and sale notionals, including terminal liquidation.",
    "total_transaction_costs_usd": "Sum of one-way proportional fees on all position changes and the terminal liquidation.",
    "ending_portfolio_value_usd": "Net end-of-interval equity after final liquidation. Initial capital is 10,000 USD.",
    "net_minus_buy_and_hold_pp": "100 × (strategy net cumulative return - matched-horizon buy-and-hold net cumulative return). Percentage points, without risk adjustment.",
    "net_minus_cash_pp": "100 × (strategy net cumulative return - matched-horizon cash net cumulative return). Percentage points, without risk adjustment.",
}


def financial_metrics(daily, trades, initial, annual_days=365):
    n = len(daily)
    returns = daily.net_daily_return.to_numpy(dtype=float)
    annual = float((daily.equity_usd.iloc[-1] / initial) ** (annual_days / n) - 1)
    volatility = float(returns.std(ddof=1)) if n > 1 else None
    downside = float(np.sqrt(np.mean(np.minimum(returns, 0) ** 2)))
    trough = int(daily.drawdown.to_numpy().argmin())
    drawdown = float(daily.drawdown.iloc[trough])
    peak_date = trough_date = recovery = None
    if drawdown < 0:
        peak_value = daily.running_max_equity_usd.iloc[trough]
        candidates = daily.iloc[:trough + 1].loc[lambda f: f.equity_usd.eq(peak_value)]
        peak_date = (candidates.mark_date.iloc[-1] if len(candidates) else daily.execution_date.iloc[0]).isoformat()
        trough_date = daily.mark_date.iloc[trough].isoformat()
        later = daily.iloc[trough + 1:].loc[lambda f: f.equity_usd.ge(peak_value)]
        recovery = later.mark_date.iloc[0].isoformat() if len(later) else None
    invested = daily.position_after_execution.eq(1)
    pnl = trades.net_pnl_usd
    losses = -pnl[pnl.lt(0)].sum()
    return {
        "intervals": n, "market_exposure": float(invested.mean()),
        "cumulative_gross_return": float(daily.gross_equity_usd.iloc[-1] / initial - 1),
        "cumulative_net_return": float(daily.equity_usd.iloc[-1] / initial - 1),
        "annualized_geometric_return": annual,
        "annualized_volatility": volatility * np.sqrt(annual_days) if volatility is not None else None,
        "annualized_sharpe": float(returns.mean() / volatility * np.sqrt(annual_days)) if volatility else None,
        "annualized_sortino": float(returns.mean() / downside * np.sqrt(annual_days)) if downside else None,
        "max_drawdown": drawdown, "drawdown_peak_date": peak_date,
        "drawdown_trough_date": trough_date, "drawdown_recovery_date": recovery,
        "calmar": annual / abs(drawdown) if drawdown else None,
        "completed_trade_win_rate": float(pnl.gt(0).mean()) if len(trades) else None,
        "profitable_invested_day_rate": float(daily.net_daily_return.loc[invested].gt(0).mean()) if invested.any() else None,
        "entries": int(daily.entry.sum()), "exits": int(daily.signal_exit.sum() + daily.terminal_liquidation.sum()),
        "completed_trades": len(trades), "average_holding_days": float(trades.holding_days.mean()) if len(trades) else None,
        "profit_factor": float(pnl[pnl.gt(0)].sum() / losses) if losses > 0 else None,
        "cumulative_turnover": float(daily.cumulative_turnover.iloc[-1]),
        "total_traded_notional_usd": float(daily.traded_notional_usd.sum()),
        "total_transaction_costs_usd": float(daily.trading_cost_usd.sum()),
        "ending_portfolio_value_usd": float(daily.equity_usd.iloc[-1]),
    }
