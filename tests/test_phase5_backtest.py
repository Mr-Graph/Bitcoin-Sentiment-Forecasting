"""Phase 5 timeline and independently calculated financial accounting checks."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from btc_sentiment.backtest.accounting import simulate
from btc_sentiment.backtest.calendar import build_calendars
from btc_sentiment.backtest.inputs import attach_signal, verify_previous
from btc_sentiment.backtest.metrics import financial_metrics
from btc_sentiment.forecasting.data import DAY, read_json
from btc_sentiment.holdout.inputs import TEST_DATES
from btc_sentiment.io import sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase5"


def _intervals(prices, positions):
    times = pd.date_range("2024-01-01", periods=len(prices), tz="UTC")
    return pd.DataFrame({"execution_date": times[:-1], "mark_date": times[1:],
                         "target_date": times[:-1] - DAY, "execution_price": prices[:-1],
                         "mark_price": prices[1:], "desired_position": positions})


def test_execution_timing_common_open_calendars_and_boundary_exclusions():
    dates = pd.date_range("2023-12-31", "2024-01-05", tz="UTC")
    market = pd.DataFrame({"open": [300, 310, 320, 330, 340, 350], "close": [100, 101, 102, 103, 104, 105]}, index=dates)
    targets = dates[1:]
    calendars, audit = build_calendars(market, targets)
    close, delayed, immediate = [calendars[n] for n in ["idealized_close", "delayed_open", "immediate_open"]]
    assert close.execution_price.tolist() == [100, 101, 102, 103, 104]
    assert close.mark_price.tolist() == [101, 102, 103, 104, 105]
    assert close.execution_date.eq(close.decision_cutoff_utc).all()
    assert delayed.execution_date.eq(delayed.decision_cutoff_utc + DAY).all()
    assert immediate.execution_date.eq(immediate.decision_cutoff_utc).all()
    assert delayed.execution_price.tolist() == immediate.execution_price.tolist() == [320, 330, 340]
    assert delayed.mark_price.tolist() == immediate.mark_price.tolist() == [330, 340, 350]
    assert delayed.target_date.tolist() == targets[:3].tolist()
    assert immediate.target_date.tolist() == targets[1:4].tolist()
    assert audit["idealized_close"]["excluded"] == []
    assert [row["target_date"] for row in audit["delayed_open"]["excluded"]] == ["2024-01-04", "2024-01-05"]
    assert audit["delayed_open"]["excluded"][1]["reasons"] == ["missing_execution_price", "missing_end_price"]
    assert audit["immediate_open"]["excluded"][0]["reasons"] == ["outside_common_open_execution_calendar"]
    broken = market.drop(dates[3])
    with pytest.raises(ValueError, match="gap"):
        build_calendars(broken, targets)


def test_frozen_signal_does_not_respond_to_execution_or_future_prices():
    from btc_sentiment.backtest.inputs import attach_signal
    base = pd.DataFrame({"target_date": TEST_DATES[:3], "execution_price": [100, 110, 105],
                         "mark_price": [110, 105, 200]})
    predictions = pd.DataFrame({"prediction": np.arange(len(TEST_DATES)) % 2,
                                "probability": .8, "feature_bar_date": TEST_DATES - DAY,
                                "decision_cutoff_utc": TEST_DATES}, index=TEST_DATES)
    changed = base.assign(execution_price=[200, 550, 10], mark_price=[550, 10, 2])
    assert attach_signal(base, predictions).desired_position.tolist() == [0, 1, 0]
    pd.testing.assert_series_equal(attach_signal(base, predictions).desired_position,
                                   attach_signal(changed, predictions).desired_position)
    with pytest.raises(ValueError, match="dates"):
        attach_signal(base, predictions.assign(decision_cutoff_utc=TEST_DATES + DAY))


def test_self_financing_entry_exit_and_unchanged_positions_no_second_fee():
    # A large toy cost makes the arithmetic independently auditable.
    daily, trades = simulate(_intervals([100., 120., 110., 115.], [1, 1, 0]), 1100., 1000)
    assert daily.btc_quantity_during_hold.tolist() == pytest.approx([10., 10., 0.])
    assert daily.trading_cost_usd.tolist() == pytest.approx([100., 0., 110.])
    assert daily.cash_balance_usd.tolist() == pytest.approx([0., 0., 990.])
    assert daily.equity_usd.tolist() == pytest.approx([1200., 1100., 990.])
    assert daily.cumulative_turnover.iloc[-1] == pytest.approx(1000 / 1100 + 1)
    assert trades.iloc[0].net_trade_return == pytest.approx(-.1)
    assert trades.iloc[0].holding_days == 2
    assert trades.iloc[0].entry_notional_usd + trades.iloc[0].entry_fee_usd == pytest.approx(1100.)
    assert trades.iloc[0].exit_reason == "signal_exit"


def test_buy_and_hold_pays_entry_and_terminal_fees_only():
    daily, trades = simulate(_intervals([100., 120., 110.], [1, 1]), 1100., 1000)
    assert daily.execution_fee_usd.tolist() == pytest.approx([100., 0.])
    assert daily.liquidation_fee_usd.tolist() == pytest.approx([0., 110.])
    assert trades.iloc[0].exit_reason == "terminal_liquidation"
    assert pd.isna(trades.iloc[0].exit_signal_target_date)
    assert daily.iloc[-1].btc_holding_quantity == 0.
    assert daily.iloc[-1].equity_usd == pytest.approx(1100 * (110 / 100) * (1 - .1) / (1 + .1))
    assert daily.iloc[-1].gross_equity_usd == pytest.approx(1210.)


def test_compounded_returns_sharpe_sortino_drawdown_and_annualization():
    daily, trades = simulate(_intervals([100., 120., 90., 99.], [1, 1, 1]), 1000., 0)
    stats = financial_metrics(daily, trades, 1000.)
    returns = np.array([.2, -.25, .1])
    assert daily.equity_usd.tolist() == [1200., 900., 990.]
    assert stats["cumulative_net_return"] == pytest.approx(-.01)
    assert stats["cumulative_net_return"] != pytest.approx(returns.sum())
    assert stats["annualized_geometric_return"] == pytest.approx(.99 ** (365 / 3) - 1)
    assert stats["annualized_volatility"] == pytest.approx(returns.std(ddof=1) * np.sqrt(365))
    assert stats["annualized_sharpe"] == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(365))
    assert stats["annualized_sortino"] == pytest.approx(returns.mean() / (.25 / np.sqrt(3)) * np.sqrt(365))
    assert stats["max_drawdown"] == pytest.approx(-.25)
    assert stats["drawdown_peak_date"] == pd.Timestamp("2024-01-02", tz="UTC").isoformat()
    assert stats["drawdown_trough_date"] == pd.Timestamp("2024-01-03", tz="UTC").isoformat()
    assert stats["drawdown_recovery_date"] is None
    assert stats["calmar"] == pytest.approx(stats["annualized_geometric_return"] / .25)
    assert stats["profitable_invested_day_rate"] == pytest.approx(2 / 3)


def test_win_rate_profit_factor_and_cash_day_denominator():
    daily, trades = simulate(_intervals([100., 110., 100., 80., 100.], [1, 0, 1, 0]), 1000., 0)
    metrics = financial_metrics(daily, trades, 1000.)
    assert trades.net_pnl_usd.tolist() == [100., -220.]
    assert metrics["profit_factor"] == pytest.approx(100 / 220)
    assert metrics["completed_trade_win_rate"] == .5
    assert metrics["market_exposure"] == .5
    assert metrics["average_holding_days"] == 1
    assert metrics["entries"] == metrics["exits"] == metrics["completed_trades"] == 2


def test_cash_undefined_ratios_and_break_even_trade():
    prices = [100., 100., 100.]
    daily, trades = simulate(_intervals(prices, [0, 0]), 1000., 50)
    metrics = financial_metrics(daily, trades, 1000.)
    assert metrics["annualized_volatility"] == metrics["cumulative_net_return"] == metrics["max_drawdown"] == 0
    for name in ["annualized_sharpe", "annualized_sortino", "calmar", "profit_factor",
                 "completed_trade_win_rate", "profitable_invested_day_rate", "drawdown_trough_date"]:
        assert metrics[name] is None
    daily, trades = simulate(_intervals(prices, [1, 1]), 1000., 0)
    metrics = financial_metrics(daily, trades, 1000.)
    assert metrics["completed_trade_win_rate"] == 0
    assert metrics["profit_factor"] is None


@pytest.fixture(scope="module")
def results():
    audit = RESULTS / "backtest_audit.json"
    if not audit.exists():
        pytest.skip("Run Phase 5 to verify accepted-data outputs")
    result = read_json(audit)
    assert result["status"] == "completed"
    return result


def test_actual_common_open_intervals_and_benchmarks(results):
    audit = results["calendars"]
    assert audit["idealized_close"]["intervals"] == 366
    assert audit["delayed_open"]["intervals"] == audit["immediate_open"]["intervals"] == 364
    path = RESULTS / "transaction_cost_sensitivity.csv"
    summary = pd.read_csv(path)
    assert len(summary) == 690
    cash = summary.loc[summary.strategy.eq("always_cash")]
    assert cash.cumulative_net_return.eq(0).all() and cash.total_transaction_costs_usd.eq(0).all()
    hold = summary.loc[summary.strategy.eq("buy_and_hold")]
    assert hold.entries.eq(1).all() and hold.exits.eq(1).all()
    pivot = hold.pivot(index="cost_bps", columns="scenario", values="cumulative_net_return")
    pd.testing.assert_series_equal(pivot.delayed_open, pivot.immediate_open, check_names=False)
    assert pivot.delayed_open.is_monotonic_decreasing
    assert hold.net_minus_buy_and_hold_pp.eq(0).all()


def test_actual_simulation_input_hashes_positions_and_preservation(results):
    assert verify_previous(ROOT) == results["preservation_before"] == results["preservation_after"]
    for name, checksum in results["output_sha256"].items():
        assert sha256(ROOT / name) == checksum
    primary = results["configuration"]["primary_experiment"]
    frame = pd.read_parquet(RESULTS / "daily_portfolio_results.parquet", filters=[
        ("strategy", "==", primary), ("scenario", "==", "delayed_open"), ("cost_bps", "==", 10)])
    prediction_file = ROOT / results["inputs"]["predictions_path"]
    assert sha256(prediction_file) == results["inputs"]["predictions_sha256"]
    definition = results["strategies"][primary]
    saved = pd.read_parquet(prediction_file, filters=[
        ("configuration_id", "==", definition["configuration_id"]), ("seed", "==", definition["sealed_seed"])])
    expected = saved.set_index("target_date").loc[frame.target_date, "prediction"].to_numpy()
    np.testing.assert_array_equal(frame.position_after_execution, expected)
    assert frame.feature_bar_date.add(DAY).eq(frame.decision_date).all()
    assert frame.decision_date.eq(frame.target_date).all()
    assert frame.execution_date.gt(frame.decision_cutoff_utc).all()
    assert frame.execution_date.iloc[0] == pd.Timestamp("2024-01-02", tz="UTC")
    assert frame.mark_date.iloc[-1] == pd.Timestamp("2024-12-31", tz="UTC")
