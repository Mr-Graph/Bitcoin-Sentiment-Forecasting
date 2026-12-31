"""Run the fixed Phase 5 backtest using local, immutable forecast and market artifacts."""
import argparse
import logging
from pathlib import Path
import time

import numpy as np
import pandas as pd
import yaml

from ..holdout.inputs import TEST_DATES
from ..io import sha256, utc_now, write_json
from .accounting import simulate
from .calendar import build_calendars
from .inputs import attach_signal, load_inputs, verify_previous
from .metrics import FORMULAS, financial_metrics

LOG = logging.getLogger(__name__)
LOCKED = {
    "initial_equity_usd": 10_000, "annualization_days": 365, "risk_free_rate": 0, "cash_yield": 0,
    "costs_bps": [0, 5, 10, 25, 50], "primary_cost_bps": 10, "primary_scenario": "delayed_open",
    "primary_experiment": "independent/logistic/market_plus_finbert", "signal_rule": "frozen_binary_long_cash",
}


def check_accounting(daily, trades, initial):
    expected = initial * (1 + daily.net_daily_return).cumprod()
    np.testing.assert_allclose(daily.equity_usd, expected, rtol=1e-12)
    np.testing.assert_allclose(daily.equity_usd, daily.cash_balance_usd + daily.btc_holding_quantity * daily.mark_price, rtol=1e-12)
    if (daily.iloc[-1].btc_holding_quantity != 0
            or len(trades) != daily.entry.sum()
            or len(trades) != daily.signal_exit.sum() + daily.terminal_liquidation.sum()
            or daily.loc[~(daily.entry | daily.signal_exit), "execution_fee_usd"].ne(0).any()):
        raise ValueError("Position, fee or terminal liquidation accounting is inconsistent")
    np.testing.assert_allclose(trades.entry_fee_usd.sum() + trades.exit_fee_usd.sum(), daily.trading_cost_usd.sum(), atol=1e-9)
    np.testing.assert_allclose(trades.net_pnl_usd.sum(), daily.equity_usd.iloc[-1] - initial, atol=1e-8)


def compare_benchmarks(summary):
    keys = ["scenario", "cost_bps"]
    for benchmark, name in [("buy_and_hold", "net_minus_buy_and_hold_pp"), ("always_cash", "net_minus_cash_pp")]:
        baselines = summary.loc[summary.strategy.eq(benchmark), keys + ["cumulative_net_return", "intervals"]]
        baselines = baselines.rename(columns={"cumulative_net_return": "_reference", "intervals": "_intervals"})
        summary = summary.merge(baselines, on=keys, how="left", validate="many_to_one")
        if not summary.intervals.eq(summary._intervals).all():
            raise ValueError("Benchmark horizon mismatch")
        summary[name] = 100 * (summary.cumulative_net_return - summary._reference)
        summary = summary.drop(columns=["_reference", "_intervals"])
    return summary


def save_tables(folder, settings, summary, daily, trades):
    summary = compare_benchmarks(summary)
    primary_cost = summary.loc[summary.cost_bps.eq(settings["primary_cost_bps"])]
    primary_cost.to_csv(folder / "backtest_summary.csv", index=False)
    summary.to_csv(folder / "transaction_cost_sensitivity.csv", index=False)
    timing = primary_cost.copy()
    timing["timing_comparison_horizon"] = timing.scenario.map({
        "delayed_open": "common_open_intervals", "immediate_open": "common_open_intervals",
        "idealized_close": "theoretical_full_forecast_calendar",
    })
    delayed = primary_cost.loc[primary_cost.scenario.eq("delayed_open")].set_index("strategy").cumulative_net_return
    timing["net_minus_delayed_on_common_open_horizon_pp"] = (
        100 * (timing.cumulative_net_return - timing.strategy.map(delayed))
    ).where(timing.scenario.ne("idealized_close"))
    timing.to_csv(folder / "execution_sensitivity.csv", index=False)
    daily.to_parquet(folder / "daily_portfolio_results.parquet", index=False)
    trades.to_csv(folder / "trade_ledger.csv", index=False)
    write_json(folder / "financial_metric_dictionary.json", {
        "formulas": FORMULAS,
        "daily": {
            "execution_clock": "Open at UTC bar date midnight. Close of a bar is labeled with the following UTC midnight.",
            "buy": "Spend previous cash V. Buy notional V/(1+c), pay c times notional, receive notional / execution price BTC.",
            "sell": "Sell BTC quantity times execution price, receive gross proceeds times (1-c), hold zero BTC.",
            "terminal": "At last mark, sell any remaining BTC and charge the same one-way fee. Include terminal fee in the final interval return.",
            "gross": "Counterfactual no-fee return of the same held position. Gross equity compounds these returns independently.",
            "net": "End marked equity divided by prior equity minus 1. Equity is cash plus BTC quantity times mark after applicable fees.",
            "units": "Return, risk, exposure, win rates and drawdown use decimal fractions unless a field ends in _pp. Money and notionals are USD. Holding duration uses calendar days.",
            "benchmark": "Both benchmarks start with the same capital and on the same prices and dates as the modeled strategies for each scenario.",
            "zero_or_undefined": "Undefined ratios and unavailable dates are blank in CSV. An actual zero return or fee is represented as 0.",
        },
        "annualization_and_cost_assumptions": settings,
    })
    return summary


def run(root):
    folder = root / "results/phase5"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "backtest_audit.json"
    started = time.perf_counter()
    audit = {"phase": 5, "status": "running", "started_at_utc": utc_now()}
    write_json(path, audit)
    try:
        config = root / "config/phase5.yaml"
        settings = yaml.safe_load(config.read_text())
        if settings != LOCKED:
            raise ValueError("Phase 5 settings do not match the prespecified protocol")
        audit["configuration"] = settings
        audit["config_sha256"] = sha256(config)
        audit["preservation_before"] = verify_previous(root)
        market, signals, definitions, provenance = load_inputs(root, settings["primary_experiment"])
        calendars, excluded = build_calendars(market, TEST_DATES)
        audit["inputs"], audit["calendars"], audit["strategies"] = provenance, excluded, definitions
        LOG.info("Verified %d strategies and common execution horizons", len(definitions))
        summaries, daily_tables, trade_tables = [], [], []
        for scenario, intervals in calendars.items():
            for strategy, signal in signals.items():
                definition = definitions[strategy]
                panel = attach_signal(intervals, signal, definition.get("position"))
                tags = {"scenario": scenario, "strategy": strategy, **definition}
                for cost in settings["costs_bps"]:
                    daily, trades = simulate(panel, settings["initial_equity_usd"], cost)
                    check_accounting(daily, trades, settings["initial_equity_usd"])
                    meta = {**tags, "cost_bps": cost}
                    summaries.append({
                        **meta, "first_execution_utc": excluded[scenario]["first_execution_utc"],
                        "last_mark_utc": excluded[scenario]["last_mark_utc"],
                        **financial_metrics(daily, trades, settings["initial_equity_usd"], settings["annualization_days"]),
                    })
                    daily_tables.append(daily.assign(**meta))
                    if len(trades):
                        trade_tables.append(trades.assign(**meta))
        daily = pd.concat(daily_tables, ignore_index=True)
        trades = pd.concat(trade_tables, ignore_index=True)
        summary = save_tables(folder, settings, pd.DataFrame(summaries), daily, trades)
        from .plots import make_plots
        make_plots(folder, settings, summary, daily, trades)
        audit["simulations"] = len(summary)
        audit["rows"] = {"daily_portfolio": len(daily), "completed_trades": len(trades)}
        audit["accounting_checks"] = {"compound_equity": True, "fee_and_trade_reconciliation": True,
                                      "holdings_and_cash_reconcile": True, "terminal_flat": True,
                                      "identical_open_to_open_benchmark_horizons": True}
        audit["limitations"] = [
            "The idealized close-to-close result assumes access to an already observed close and is only a theoretical diagnostic.",
            "Immediate open assumes zero decision-to-fill latency at the UTC boundary.",
            "Delayed open holds a shifted interval, one day after the forecast target opens.",
            "Daily vendor bars are execution proxies. Costs are illustrative and do not measure fees, spreads, slippage, market impact or capacity.",
            "This retrospective trading analysis reuses the 2024 classification holdout and is not independent evidence of live profitability.",
            "No forecasts were refit, and the frozen directional class was used directly without return-based selection.",
        ]
        audit["preservation_after"] = verify_previous(root)
        if audit["preservation_before"] != audit["preservation_after"]:
            raise ValueError("Prior artifact preservation mismatch")
        audit["output_sha256"] = {str(file.relative_to(root)): sha256(file) for file in sorted(folder.rglob("*"))
                                  if file.is_file() and file.name not in {"backtest_audit.json", "pytest_results.xml"}}
        audit["status"] = "completed"
        LOG.info("Completed %d simulations and wrote %d daily rows", len(summary), len(daily))
    except Exception as exc:
        audit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        audit["finished_at_utc"] = utc_now()
        audit["elapsed_seconds"] = time.perf_counter() - started
        write_json(path, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.root.resolve())
