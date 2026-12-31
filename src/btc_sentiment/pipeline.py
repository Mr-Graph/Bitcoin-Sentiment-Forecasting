"""Orchestrate Phase 1, writing actual results or a machine-readable failure."""
import argparse
import logging
import ssl
from pathlib import Path

from .acquire import acquire_market, acquire_tweets
from .audit import coverage
from .config import load_config
from .io import environment, sha256, utc_now, write_json
from .plots import create_plots
from .preprocess import preprocess_tweets
from .validate import validate_market, validate_tweets

LOG = logging.getLogger(__name__)


def run(config_path, root, refresh_market=False):
    root = Path(root).resolve()
    for directory in ["data/processed", "results/plots", "logs"]:
        (root / directory).mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(root / "logs/phase1.log")], force=True)
    import time
    logging.Formatter.converter = time.gmtime
    config_path = Path(config_path).resolve()
    audit_path = root / "results/data_audit.json"
    report = {"phase": 1, "status": "running", "started_at_utc": utc_now(),
              "environment": environment(), "config_sha256": sha256(config_path),
              "errors": [], "warnings": []}
    write_json(audit_path, report)
    try:
        config = load_config(config_path)
        report["configuration"] = config
        raw, provenance = acquire_tweets(config, root)
        report["tweet_provenance"] = provenance
        market, market_provenance = acquire_market(config, root, refresh=refresh_market)
        report["market_provenance"] = market_provenance
        cleaned, ledger, tweet_stats = preprocess_tweets(raw, config)
        report["tweets"] = tweet_stats
        report["market_validation"] = validate_market(market, config)
        report["tweet_validation"] = validate_tweets(cleaned, config)
        processed = root / "data/processed"
        cleaned.to_parquet(processed / "bitcoin_tweets.parquet", index=False)
        ledger.to_parquet(processed / "tweet_exclusion_ledger.parquet", index=False)
        market.to_parquet(processed / "btc_usd_ohlcv.parquet")
        market.to_csv(processed / "btc_usd_ohlcv.csv")
        # Do not silently deduplicate or discard invalid market rows to make a report pass.
        if not report["market_validation"]["passed"] or not report["tweet_validation"]["passed"]:
            raise ValueError("Data validation failed; inspect validation sections in data_audit.json")
        daily, monthly, yearly, aligned, coverage_stats = coverage(cleaned, market, config)
        report["coverage"] = coverage_stats
        daily.to_csv(processed / "daily_tweet_counts.csv")
        monthly.to_csv(processed / "monthly_tweet_counts.csv")
        yearly.to_csv(processed / "yearly_tweet_counts.csv")
        aligned.to_csv(processed / "market_calendar_with_text_coverage.csv")
        report["plots"] = create_plots(daily, monthly, yearly, tweet_stats["stages"], root / "results/plots")
        report["warnings"] = [
            "This influencer-selected third-party collection is not a representative sample of all Bitcoin discussion.",
            "first_posted_at is Discord bot posting time, an observed availability proxy rather than proof of original publication or historical text immutability.",
            "Language identification is heuristic; short or uncertain text remains flagged and may include non-English content.",
            "Exact normalized text duplicates are removed globally at earliest availability; near duplicates, spam and semantic relevance need further human review.",
            "Full-period data cleaning is for auditing; future modeling must fit any learned cleaning or vocabulary rules on training data only.",
            "The research-period final day has forecast_date outside the acquired market period; no target or model is constructed in Phase 1.",
        ]
        if ssl.OPENSSL_VERSION.startswith("LibreSSL"):
            report["warnings"].append(
                "This host uses " + ssl.OPENSSL_VERSION +
                "; urllib3 emits NotOpenSSLWarning although both source downloads completed.")
        report["artifacts"] = [{"path": str(p.relative_to(root)), "sha256": sha256(p),
                                 "bytes": p.stat().st_size}
                                for p in sorted(processed.iterdir()) if p.is_file()]
        report["status"] = "completed"
        LOG.info("Phase 1 complete: %s cleaned tweets; %s/%s days covered; market validation passed",
                 len(cleaned), coverage_stats["days_with_tweets"], coverage_stats["calendar_days"])
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        LOG.exception("Phase 1 failed")
        raise
    finally:
        report["finished_at_utc"] = utc_now()
        write_json(audit_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--root", type=Path, default=project_root)
    parser.add_argument("--config", type=Path, default=project_root / "config/phase1.yaml")
    parser.add_argument("--refresh-market", action="store_true",
                        help="Explicitly replace the local Yahoo snapshot with a new download")
    args = parser.parse_args()
    run(args.config, args.root, args.refresh_market)
