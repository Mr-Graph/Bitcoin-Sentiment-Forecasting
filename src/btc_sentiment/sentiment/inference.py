"""Score the exact-text union once and persist caches, provenance and runtime history."""
import json

import pandas as pd

from ..io import sha256, write_json
from .cache import PredictionCache
from .engines import NeuralEngine, score_vader
from .provenance import prepare_models


def verify_previous_artifacts(root):
    baseline_path = root / "results/phase2_preservation.json"
    baseline = json.loads(baseline_path.read_text())
    for path, digest in baseline["files"].items():
        if sha256(root / path) != digest:
            raise ValueError(f"Accepted Phase 1/1.1 file changed: {path}")
    return {"passed": True, "protected_files": len(baseline["files"]),
            "baseline_path": str(baseline_path.relative_to(root)), "baseline_sha256": sha256(baseline_path)}


def run_inference(root, settings):
    verify_previous_artifacts(root)
    sources = {policy: pd.read_parquet(root / settings["inputs"][policy]) for policy in ["strict", "retrospective"]}
    texts = pd.concat([source.text_clean for source in sources.values()]).drop_duplicates().tolist()
    provenance = prepare_models(root, settings, offline=True)
    cache = PredictionCache(root / ".cache/phase2/predictions.sqlite3")
    output = root / "data/processed/phase2/unique_text_predictions"
    output.mkdir(parents=True, exist_ok=True)
    report = {"unique_exact_texts": len(texts), "input_tweet_rows_across_variants": sum(len(f) for f in sources.values()),
              "shared_text_scoring_savings_per_method": sum(len(f) for f in sources.values()) - len(texts),
              "methods": {}}
    device_counts = {}
    try:
        frame, identity, vader_record, runtime = score_vader(texts, settings, cache)
        frame.to_parquet(output / "vader.parquet", index=False)
        write_json(root / "results/phase2/provenance/vader/provenance.json", vader_record)
        write_json(root / "results/phase2/vader_runtime.json", runtime)
        write_json(root / "results/phase2/vader_cache_identity.json", identity)
        report["methods"]["vader"] = runtime
        device_counts["vader"] = {name: int(count) for name, count in frame.device_used.value_counts().items()}
        for method in settings["models"]:
            engine = NeuralEngine(method, settings, root, provenance[method])
            frame, identity, runtime = engine.score(texts, cache)
            frame.to_parquet(output / (method + ".parquet"), index=False)
            write_json(root / "results/phase2" / (method + "_runtime.json"), runtime)
            write_json(root / "results/phase2" / (method + "_cache_identity.json"), identity)
            report["methods"][method] = runtime
            device_counts[method] = {name: int(count) for name, count in frame.device_used.value_counts().items()}
        events = [{"method": method, "details": json.loads(details), "recorded_at_utc": recorded}
                  for method, details, recorded in cache.connection.execute(
                      "SELECT method,details_json,recorded_at_utc FROM runtime_events ORDER BY event_id")]
        write_json(root / "results/phase2/inference_runtime_history.json", events)
        report["runtime_events"] = events
        report["recorded_execution"] = {}
        for method in ["vader"] + list(settings["models"]):
            sessions = [event["details"] for event in events if event["method"] == method
                        and event["details"].get("event") == "inference_session"]
            scoring_sessions = [session for session in sessions if session["inputs_attempted"] > 0]
            validations = [event["details"] for event in events if event["method"] == method
                           and event["details"].get("event") == "device_validation"]
            report["recorded_execution"][method] = {
                "scoring_sessions": scoring_sessions,
                "scoring_session_elapsed_seconds": sum(session["elapsed_seconds"] for session in scoring_sessions),
                "neural_inference_loop_seconds": sum(session.get("inference_seconds", 0) for session in scoring_sessions),
                "inputs_attempted_across_scoring_sessions": sum(session["inputs_attempted"] for session in scoring_sessions),
                "cached_prediction_device_counts": device_counts[method],
                "device_validations": validations,
                "note": "Calibration CPU/MPS forward passes are additional validation work, not duplicate dataset-variant scoring. Warm-cache invocation times are reported separately.",
            }
        write_json(root / "results/phase2/recorded_execution_summary.json", report["recorded_execution"])
        verify_previous_artifacts(root)
        return report
    finally:
        cache.close()
