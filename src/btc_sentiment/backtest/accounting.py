"""Self-financing long/cash simulation with proportional one-way cost."""
import math

import numpy as np
import pandas as pd

TRADE_FIELDS = [
    "trade_id", "entry_target_date", "exit_signal_target_date", "entry_date", "exit_date",
    "entry_price", "exit_price", "btc_quantity", "entry_notional_usd", "exit_notional_usd",
    "entry_fee_usd", "exit_fee_usd", "entry_cash_spent_usd", "net_sale_proceeds_usd",
    "net_pnl_usd", "gross_trade_return", "net_trade_return", "holding_days", "exit_reason",
]


def simulate(intervals, initial, cost_bps):
    if initial <= 0 or not 0 <= cost_bps < 10_000 or intervals.empty:
        raise ValueError("Invalid initial equity, cost or empty calendar")
    if not intervals.desired_position.isin([0, 1]).all():
        raise ValueError("Long/cash simulation requires a binary desired position")
    if (not np.array_equal(intervals.execution_price.iloc[1:], intervals.mark_price.iloc[:-1])
            or not np.array_equal(intervals.execution_date.iloc[1:], intervals.mark_date.iloc[:-1])):
        raise ValueError("Each interval must start at the prior interval's mark")
    cost = cost_bps / 10_000
    cash, quantity, old_equity, gross_equity, peak = initial, 0., initial, initial, initial
    accumulated_turnover = 0.
    active_trade = None
    ledger, daily = [], []

    def exit_trade(price, date, target, reason):
        nonlocal cash, quantity, active_trade
        notional = quantity * price
        fee = notional * cost
        cash = notional - fee
        spend = active_trade["entry_cash_spent_usd"]
        ledger.append({
            **active_trade, "exit_signal_target_date": target, "exit_date": date,
            "exit_price": price, "exit_notional_usd": notional, "exit_fee_usd": fee,
            "net_sale_proceeds_usd": cash, "net_pnl_usd": cash - spend,
            "gross_trade_return": price / active_trade["entry_price"] - 1,
            "net_trade_return": cash / spend - 1,
            "holding_days": (date - active_trade["entry_date"]).days,
            "exit_reason": reason,
        })
        active_trade, quantity = None, 0.
        return notional, fee

    for step, row in enumerate(intervals.itertuples(index=False)):
        price, mark, desired = row.execution_price, row.mark_price, row.desired_position
        before = int(quantity > 0)
        step_fee = terminal_fee = trade_notional = liquidation_notional = 0.
        entered = exited = liquidated = False
        start_equity = cash + quantity * price
        if not math.isclose(start_equity, old_equity, rel_tol=1e-12):
            raise ValueError("Starting portfolio value differs from previous end-of-day equity")
        completed_trade_id = None
        completed_trade_return = np.nan
        completed_trade_gross_return = np.nan
        if desired > before:
            trade_notional = cash / (1 + cost)
            step_fee = trade_notional * cost
            quantity = trade_notional / price
            active_trade = {
                "trade_id": len(ledger) + 1, "entry_target_date": row.target_date,
                "entry_date": row.execution_date, "entry_price": price, "btc_quantity": quantity,
                "entry_notional_usd": trade_notional, "entry_fee_usd": step_fee, "entry_cash_spent_usd": cash,
            }
            cash = 0.
            entered = True
        elif desired < before:
            trade_notional, step_fee = exit_trade(price, row.execution_date, row.target_date, "signal_exit")
            exited = True
        quantity_during_hold = quantity
        cash_after_execution = cash
        pre_liquidation_equity = cash + quantity * mark
        if step == len(intervals) - 1 and quantity > 0:
            liquidation_notional, terminal_fee = exit_trade(mark, row.mark_date, pd.NaT, "terminal_liquidation")
            liquidated = True
        if exited or liquidated:
            completed_trade_id = ledger[-1]["trade_id"]
            completed_trade_return = ledger[-1]["net_trade_return"]
            completed_trade_gross_return = ledger[-1]["gross_trade_return"]
        equity = cash + quantity * mark
        gross_return = mark / price - 1 if desired else 0.
        gross_equity *= 1 + gross_return
        net_return = equity / old_equity - 1
        peak = max(peak, equity)
        turnover = trade_notional / start_equity + liquidation_notional / pre_liquidation_equity
        accumulated_turnover += turnover
        daily.append({
            **row._asdict(), "position_before_execution": before, "position_after_execution": desired,
            "position_at_mark": int(quantity > 0), "btc_quantity_during_hold": quantity_during_hold,
            "cash_after_execution_usd": cash_after_execution,
            "btc_holding_quantity": quantity, "cash_balance_usd": cash,
            "starting_equity_usd": start_equity, "equity_usd": equity, "gross_equity_usd": gross_equity,
            "gross_daily_return": gross_return, "net_daily_return": net_return, "running_max_equity_usd": peak,
            "drawdown": equity / peak - 1, "execution_fee_usd": step_fee, "liquidation_fee_usd": terminal_fee,
            "trading_cost_usd": step_fee + terminal_fee, "execution_notional_usd": trade_notional,
            "liquidation_notional_usd": liquidation_notional, "traded_notional_usd": trade_notional + liquidation_notional,
            "turnover": turnover, "cumulative_turnover": accumulated_turnover,
            "entry": entered, "signal_exit": exited, "terminal_liquidation": liquidated,
            "completed_trade_id": completed_trade_id, "completed_trade_net_return": completed_trade_return,
            "completed_trade_gross_return": completed_trade_gross_return,
        })
        old_equity = equity
    results = pd.DataFrame(daily)
    if "prediction" in results:
        results["prediction"] = results.prediction.astype("Int8")
    results["completed_trade_id"] = results.completed_trade_id.astype("Int64")
    return results, pd.DataFrame(ledger, columns=TRADE_FIELDS)
