"""Complete Phase 2: cached pretrained inference, aggregation and descriptive audit."""
import argparse
import importlib.metadata
import json
import logging
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from ..io import sha256, utc_now, write_json
from ..validate import validate_market
from .aggregate import aggregate_daily, attach_predictions
from .comparison import compare_policy
from .inference import run_inference, verify_previous_artifacts
from .settings import load_settings
from .validation import validate_daily, validate_predictions, validate_tweet_alignment

LOG = logging.getLogger(__name__)
METHODS = ["vader", "finbert", "cryptobert"]


def truncation_summary(frame, method):
    counts = frame.raw_token_count.dropna()
    return {"applies": method != "vader", "inputs": len(frame),
            "truncated_inputs": int(frame.truncated.fillna(False).astype(bool).sum()),
            "truncation_percent": float(frame.truncated.fillna(False).astype(bool).mean() * 100),
            "maximum_untruncated_token_count": int(counts.max()) if len(counts) else None,
            "mean_untruncated_token_count": float(counts.mean()) if len(counts) else None,
            "definition": "Tokenizer length including special tokens > configured max_length; VADER uses complete text with no token truncation"}


def run(root, config_path=None):
    root = Path(root).resolve()
    config_path = Path(config_path or root / "config/phase2.yaml").resolve()
    output = root / "data/processed/phase2"
    results = root / "results/phase2"
    for path in [output, results, root / "logs"]:
        path.mkdir(parents=True, exist_ok=True)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, force=True, format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(root / "logs/phase2.log")])
    started = time.perf_counter()
    report_path = root / "results/sentiment_audit.json"
    report = {"phase": 2, "status": "running", "started_at_utc": utc_now(), "errors": [],
              "python": platform.python_version(), "platform": platform.platform(),
              "packages": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "tokenizers", "safetensors", "vaderSentiment", "pandas", "numpy", "scipy"]}}
    write_json(report_path, report)
    try:
        settings = load_settings(config_path)
        report["configuration"] = settings
        report["config_sha256"] = sha256(config_path)
        report["preservation_before"] = verify_previous_artifacts(root)
        report["input_artifacts"] = [{"policy": policy, "path": path, "sha256": sha256(root / path)}
                                     for policy, path in settings["inputs"].items()]
        market = pd.read_parquet(root / settings["inputs"]["market"])
        report["market_validation"] = validate_market(market, settings)
        if not report["market_validation"]["passed"]:
            raise ValueError("Market calendar validation failed")
        report["inference"] = run_inference(root, settings)
        report["models"] = {method: json.loads((results / "provenance" / method / "provenance.json").read_text()) for method in METHODS}
        predictions = {method: pd.read_parquet(output / "unique_text_predictions" / (method + ".parquet")) for method in METHODS}
        report["unique_text_prediction_validation"] = {method: validate_predictions(frame, method) for method, frame in predictions.items()}
        report["unique_text_truncation"] = {method: truncation_summary(frame, method) for method, frame in predictions.items()}
        report["variants"] = {}
        comparison = {"phase": 2, "status": "completed", "created_at_utc": utc_now(),
                      "interpretation": "Descriptive comparison and agreement only, not classification accuracy or forecasting performance.", "variants": {}}
        from .plots import comparison_plots
        plot_paths = []
        for policy in ["strict", "retrospective"]:
            source = pd.read_parquet(root / settings["inputs"][policy])
            tweet_tables, daily_tables = {}, {}
            report["variants"][policy] = {"source_tweets": len(source), "methods": {}}
            for method in METHODS:
                tweets = attach_predictions(source, predictions[method], policy, method)
                alignment_check = validate_tweet_alignment(source, tweets)
                prediction_check = validate_predictions(tweets, method)
                daily = aggregate_daily(tweets, settings)
                daily_check = validate_daily(daily, tweets, settings)
                method_folder = output / policy
                method_folder.mkdir(exist_ok=True)
                tweets.to_parquet(method_folder / (method + "_tweets.parquet"), index=False)
                daily.to_parquet(method_folder / (method + "_daily.parquet"))
                daily.to_csv(method_folder / (method + "_daily.csv"))
                tweet_tables[method], daily_tables[method] = tweets, daily
                report["variants"][policy]["methods"][method] = {
                    "tweet_alignment_validation": alignment_check, "prediction_validation": prediction_check,
                    "daily_validation": daily_check, "truncation": truncation_summary(tweets, method),
                    "collection_uncertain_tweets": int(tweets.collection_time_uncertain.sum()),
                    "device_used_counts": {key: int(value) for key, value in tweets.device_used.value_counts().items()},
                    "daily_score_summary": {"mean_of_covered_day_means": float(daily.mean_sentiment.mean()),
                                             "covered_days": int(daily.scored_tweet_count.gt(0).sum())}}
            comparisons = compare_policy(policy, tweet_tables, daily_tables, output / "examples")
            comparisons["disagreement_examples"]["path"] = str(Path(comparisons["disagreement_examples"]["path"]).relative_to(root))
            comparison["variants"][policy] = comparisons
            plot_paths.extend(comparison_plots(policy, tweet_tables, daily_tables, results / "plots"))
        report["plots"] = [str(path.relative_to(root)) for path in plot_paths]
        report["limitations"] = [
            "No independent sentiment labels: agreement/correlations do not measure accuracy or rank model quality.",
            "CryptoBERT documents domain training through mid-2022, overlapping the evaluation interval. Exact text contamination is unmeasured.",
            "FinBERT's documented historical corpora predate the study, but pinned checkpoint provenance does not certify an end-to-end training cutoff.",
            "VADER resource construction cutoff is not certified; rule scores are not neural classification probabilities.",
            "These pretrained-checkpoint experiments are retrospective, not fully point-in-time validated.",
            "Retrospective collection timestamps remain unknown where missing; the accepted policy-alignment assumption and uncertainty flags are unchanged.",
            "All accepted short and uncertain-language texts are scored without inventing context; ticker-only language, sarcasm and different domains can cause disagreement.",
            "No sentiment imputation, next-day target, technical indicator, forecasting model or backtest is created.",
        ]
        report["preservation_after"] = verify_previous_artifacts(root)
        comparison["audit_config_sha256"] = report["config_sha256"]
        write_json(root / "results/sentiment_model_comparison.json", comparison)
        report["comparison_path"] = "results/sentiment_model_comparison.json"
        report["comparison_sha256"] = sha256(root / report["comparison_path"])
        files = [path for path in output.rglob("*") if path.is_file()]
        files += [path for path in results.rglob("*") if path.is_file() and path.name != "pytest_results.xml"]
        report["artifacts"] = [{"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(files)]
        failures = sum(frame.prediction_status.eq("failed").sum() for frame in predictions.values())
        report["status"] = "completed" if failures == 0 else "completed_with_inference_failures"
        LOG.info("Phase 2 finished: %s unique inputs per method; %s unresolved failures", report["inference"]["unique_exact_texts"], failures)
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        LOG.exception("Phase 2 failed")
        raise
    finally:
        report["finished_at_utc"] = utc_now()
        report["elapsed_seconds_this_pipeline_invocation"] = time.perf_counter() - started
        write_json(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    run(args.root, args.config)
