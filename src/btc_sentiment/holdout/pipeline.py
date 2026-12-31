"""Refit and score the frozen Phase 4B study in that order."""
import argparse
import logging
from pathlib import Path

import yaml

from ..io import utc_now, write_json
from .inputs import load_frozen, verify_previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "refit", "score"), default="all")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.root.resolve()
    folder = root / "results/phase4b"
    folder.mkdir(parents=True, exist_ok=True)
    audit_path = folder / "test_audit.json"
    audit = {"phase": "4B", "requested_stage": args.stage, "status": "running", "started_at_utc": utc_now()}
    write_json(audit_path, audit)
    try:
        previous = verify_previous(root)
        frozen, prior_audit = load_frozen(root)
        stats_config = yaml.safe_load((root / "config/phase4b.yaml").read_text())["bootstrap"]
        if stats_config != {"block_days": [7, 14], "resamples": 5000, "seed": 20241231, "confidence": .95}:
            raise ValueError("Bootstrap settings differ from the locked Phase 4B plan")
        audit["preservation_before"] = previous
        sealed = (folder / "prediction_seal.json").exists()
        if args.stage == "refit" and sealed:
            raise ValueError("Predictions are already sealed. Use --stage score to reproduce reports.")
        if args.stage in ("refit", "all") and not sealed:
            from .refit import run_refit
            audit["refit_seal"] = run_refit(root, folder, frozen, previous,
                                          prior_audit["device"]["torch_threads"], stats_config)
        if args.stage in ("all", "score"):
            from .scoring import score
            audit.update(score(root, folder, frozen, stats_config))
        audit["preservation_after"] = verify_previous(root)
        if audit["preservation_after"] != previous:
            raise ValueError("Accepted files changed during execution")
        audit["status"] = "refit_sealed" if args.stage == "refit" else "completed"
    except Exception as exc:
        audit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        audit["finished_at_utc"] = utc_now()
        write_json(audit_path, audit)
