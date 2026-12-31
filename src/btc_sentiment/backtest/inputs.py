"""Verify accepted data and expose only frozen prediction classes to the strategy."""
import pandas as pd

from ..forecasting.data import DAY, read_json
from ..holdout.inputs import TEST_DATES, load_frozen
from ..holdout.scoring import check_predictions, verify_seal
from ..io import sha256

PREDICTIONS = "results/phase4b/test_predictions.parquet"
MARKET = "data/processed/btc_usd_ohlcv.parquet"
CANONICAL = {
    "independent/logistic/market_plus_finbert": "FinBERT logistic",
    "independent/logistic/market_only": "Market-only logistic",
    "independent/logistic/market_plus_coverage": "Coverage-only logistic",
    "independent/xgboost/market_plus_finbert": "FinBERT XGBoost",
    "independent/gru/market_plus_finbert": "FinBERT GRU",
    "buy_and_hold": "BTC buy-and-hold",
    "always_cash": "Always cash",
}


def verify_previous(root):
    path = root / "results/phase5_preservation.json"
    expected = read_json(path)["files"]
    for name, checksum in expected.items():
        if sha256(root / name) != checksum:
            raise ValueError(f"Accepted artifact changed: {name}")
    return {"files_checked": len(expected), "passed": True, "baseline_sha256": sha256(path)}


def load_inputs(root, primary):
    directory = root / "results/phase4b"
    accepted = read_json(directory / "test_audit.json")
    if accepted["status"] != "completed":
        raise ValueError("Expected a completed Phase 4B evaluation")
    frozen, _ = load_frozen(root)
    # Verify against the protocol saved before the held-out labels were scored.
    plan = read_json(directory / "final_model_manifest.json")["bootstrap_plan"]
    seal, manifest, phase3 = verify_seal(root, directory, frozen, plan)
    rule = frozen["primary_comparison"]
    if primary != f"independent/{rule['family']}/{rule['group']}" or rule["policy"] != "strict":
        raise ValueError("Primary strategy differs from the frozen Phase 4A/4B selection")
    index = pd.read_parquet(root / phase3["index_path"])
    index = index.loc[index.supervised_eligible & index.split.eq("test")]
    data = pd.read_parquet(root / PREDICTIONS)
    if len(data) != seal["prediction_rows"]:
        raise ValueError("Prediction row count differs from the seal")
    frames = check_predictions(data, manifest, index)
    signals, definitions = {}, {}
    for alias, meta in manifest["experiments"].items():
        key = meta["configuration_id"]
        seed = manifest["configurations"][key]["summary_seed"]
        frame = frames[key, seed].set_index("target_date")
        signals[alias] = frame[["date", "decision_cutoff_utc", "prediction", "probability"]].rename(
            columns={"date": "feature_bar_date"}
        )
        definitions[alias] = {
            "role": "primary" if alias == primary else "comparison" if alias in CANONICAL else "exploratory",
            "label": CANONICAL.get(alias, alias), "configuration_id": key,
            "phase4a_run_id": meta["phase4a_run_id"], "sealed_seed": seed, "policy": meta["policy"],
        }
    # Benchmark holdings are constants. They have no forecast or forecast probability.
    for alias, position in [("buy_and_hold", 1), ("always_cash", 0)]:
        signals[alias] = None
        definitions[alias] = {"role": "benchmark", "label": CANONICAL[alias], "configuration_id": None,
                              "phase4a_run_id": None, "sealed_seed": None, "policy": None, "position": position}
    market = pd.read_parquet(root / MARKET)
    expected = pd.date_range("2022-01-01", "2024-12-31", tz="UTC", name="date")
    if not market.index.equals(expected) or not market[["open", "close"]].gt(0).all().all():
        raise ValueError("Market snapshot does not have a full, positive UTC price calendar")
    protected = {item["path"]: item["sha256"] for item in read_json(root / "results/data_audit.json")["artifacts"]}
    if sha256(root / MARKET) != protected[MARKET]:
        raise ValueError("Market snapshot differs from the accepted Phase 1 price file")
    stat = read_json(directory / "statistical_analysis.json")
    provenance = {"market_path": MARKET, "market_sha256": sha256(root / MARKET),
                  "predictions_path": PREDICTIONS, "predictions_sha256": seal["prediction_sha256"],
                  "phase4b_manifest_sha256": seal["model_manifest_sha256"],
                  "prediction_seal_sha256": sha256(directory / "prediction_seal.json"),
                  "forecast_classification_analysis_sha256": sha256(directory / "statistical_analysis.json"),
                  "classification_primary": stat["primary"],
                  "positions_source": "Saved binary prediction only. No labels, performance ranking or prices used to choose signals."}
    return market, signals, definitions, provenance


def attach_signal(intervals, signal, benchmark_position=None):
    result = intervals.copy()
    if signal is None:
        result["prediction"] = pd.array([None] * len(result), dtype="Int8")
        result["probability"] = float("nan")
        result["desired_position"] = benchmark_position
        return result
    dates = pd.DatetimeIndex(result.target_date)
    if not signal.index.equals(TEST_DATES.rename(signal.index.name)):
        raise ValueError("Signal dates differ from the sealed forecast calendar")
    selected = signal.loc[dates].reset_index(drop=True)
    if (not selected.prediction.isin([0, 1]).all()
            or not selected.decision_cutoff_utc.eq(result.target_date).all()
            or not (selected.feature_bar_date + DAY).eq(result.target_date).all()):
        raise ValueError("Frozen prediction dates or inputs are inconsistent")
    result[["prediction", "probability"]] = selected[["prediction", "probability"]]
    result["prediction"] = result.prediction.astype("Int8")
    result["desired_position"] = selected.prediction.astype(int)
    return result
