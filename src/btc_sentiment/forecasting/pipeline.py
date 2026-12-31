"""Run the Phase 4A search and freeze selections using 2023 validation only."""
import argparse
from collections import Counter
from importlib.metadata import version
import logging
from pathlib import Path
import platform
import time

from threadpoolctl import threadpool_limits
import torch
import yaml

from ..io import sha256, utc_now, write_json
from .data import BOUNDARY, StudyData, verify_previous
from .report import freeze, plots, save_reports
from .search import Evaluator, MODELS, candidates

LOG = logging.getLogger(__name__)


def run(root, config_path):
    folder = root / "results/phase4a"
    folder.mkdir(parents=True, exist_ok=True)
    audit_path = folder / "training_audit.json"
    started = time.perf_counter()
    audit = {"phase": "4A", "status": "running", "started_at_utc": utc_now()}
    write_json(audit_path, audit)
    try:
        config = yaml.safe_load(config_path.read_text())
        if (config["threshold"] != .5 or len(set(config["gru_seeds"])) != 3
                or config["gru_seeds"][0] != config["screen_seed"]
                or config["finite_treatments"] != ["zero", "limited_ffill", "expanding_mean"]
                or config["xgboost_extra_treatment"] != "native"
                or config["gru"]["sequence_lengths"] != [7, 14, 30]
                or len(config["gru"]["epoch_budgets"]) != 2
                or config["gru"]["num_layers"] != 1):
            raise ValueError("Phase 4A configuration violates the locked design")
        versions = {name: version(name) for name in ["pandas", "numpy", "pyarrow", "scikit-learn", "xgboost", "torch"]}
        config_sha = sha256(config_path)
        audit.update(config=config, config_sha256=config_sha, packages=versions,
                     python=platform.python_version(), platform=platform.platform(),
                     device={"actual": "cpu", "torch_threads": config["cpu_threads"], "xgboost_threads": 1,
                             "reason": "Short sequences and small batches are run on CPU for reproducibility. No accelerator benchmark."})
        audit["preservation_before"] = verify_previous(root)
        study = StudyData(root)
        audit["target_protection"] = {
            "excluded_target_dates_starting": str(BOUNDARY.date()),
            "label_rows_materialized": len(study.targets),
            "last_materialized_target_date": str(study.targets.target_date.max().date()),
            "method": "Validate sorted date metadata, then consume only the first bounded Parquet batch projected to the binary target column. Containing storage pages can be decoded internally. The modeling arrays contain only the permitted prefix.",
            "return_column_projected": False, "held_out_validation_rows": 0,
        }
        audit["search_design"] = {
            "architecture_candidates": {model: candidates(config, model) for model in MODELS},
            "stages": ["Screen on zero sentiment fill (or none for baselines) on all four folds",
                       "For GRU, compare the second epoch budget on the winning architecture at the screening seed",
                       "Keep the selected architecture/epochs fixed and compare treatments for sentiment groups",
                       "Evaluate selected GRUs and shared configurations with three seeds and mean probabilities",
                       "Repeat independently selected strict configurations for retrospective coverage and sentiment groups"],
            "screen_cap_per_group": {"logistic": {"market_or_coverage": 3, "sentiment": 5},
                                     "xgboost": {"market_or_coverage": 4, "sentiment": 7},
                                     "gru": {"market_or_coverage": 7, "sentiment": 9}},
            "outer_fold_usage": "Used for OOF selection/estimation only. Neither validation labels nor validation predictors reach optimizer updates, early stopping, or scaler fit.",
            "common_gru_training_endpoints": "Use 30-day eligibility for every window length to keep endpoint samples constant",
        }
        torch.set_num_threads(config["cpu_threads"])
        torch.use_deterministic_algorithms(True)
        LOG.info("Loaded %d permitted labels. Last target date %s", len(study.targets), study.targets.target_date.max().date())
        evaluator = Evaluator(study, config)
        with threadpool_limits(limits=config["cpu_threads"]):
            selections = evaluator.run_study()
        ablations, curves, fits, rows = save_reports(folder, evaluator, selections)
        manifest = freeze(folder, evaluator, selections, config_sha, versions)
        plots(folder, evaluator, selections, ablations, curves)
        audit["actual_runs"] = {
            "unique_runs": len(evaluator.runs), "fits_by_model": dict(Counter(
                run["model"] for run in evaluator.runs.values() for _ in range(4 * len(run["seeds"])))),
            "total_fold_seed_fits_including_baseline_executions": len(fits), "oof_prediction_rows": rows,
            "train_seconds_sum": float(fits.train_seconds.sum()), "inference_seconds_sum": float(fits.inference_seconds.sum()),
            "parameter_counts_by_width_and_architecture": sorted({
                (run["model"], run["group"], int(count))
                for run in evaluator.runs.values()
                for count in fits.loc[fits.run_id.eq(run["run_id"]), "parameter_count"].dropna().unique()
            }),
        }
        audit["primary_comparison"] = manifest["primary_comparison"]
        audit["preservation_after"] = verify_previous(root)
        audit["output_sha256"] = {str(p.relative_to(root)): sha256(p) for p in sorted(folder.rglob("*"))
                                  if p.is_file() and p.name not in {"training_audit.json", "pytest_results.xml"}}
        audit["status"] = "completed"
    except Exception as exc:
        audit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        audit["elapsed_seconds"] = time.perf_counter() - started
        audit["finished_at_utc"] = utc_now()
        write_json(audit_path, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(root, args.config or root / "config/phase4a.yaml")
