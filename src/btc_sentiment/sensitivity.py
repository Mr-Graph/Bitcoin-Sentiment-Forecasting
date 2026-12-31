"""Phase 1.1: reuse fixed source snapshots without rewriting Phase 1 artifacts."""
import argparse
import copy
import json
import logging
from pathlib import Path
import time

import pandas as pd

from .config import load_config
from .io import environment, sha256, utc_now, write_json
from .policy_comparison import compare_variants, variant_coverage
from .preprocess import preprocess_tweets
from .sensitivity_plots import comparison_plots
from .stage_coverage import investigate_gap, stage_coverage
from .timestamps import annotate_timestamp_policy, timestamp_policy
from .validate import validate_market, validate_tweets

LOG = logging.getLogger(__name__)


def verify_preservation(root):
    baseline = json.loads((root / "results/phase1_1_preservation.json").read_text())
    for relative, digest in baseline["files"].items():
        if sha256(root / relative) != digest:
            raise ValueError(f"Primary Phase 1 artifact changed: {relative}")
    return {"passed": True, "files_checked": len(baseline["files"]),
            "baseline_path": "results/phase1_1_preservation.json",
            "baseline_sha256": sha256(root / "results/phase1_1_preservation.json")}


def ensure_only_timestamp_policy_differs(strict, retrospective):
    expected = copy.deepcopy(strict)
    actual = copy.deepcopy(retrospective)
    for config in [expected, actual]:
        config["preprocessing"].pop("timestamp_policy", None)
    expected["preprocessing"]["require_first_posted_at"] = False
    if actual != expected:
        raise ValueError("The retrospective configuration changes rules beyond collection-time policy")
    if timestamp_policy(strict) != "strict" or timestamp_policy(retrospective) != "retrospective":
        raise ValueError("Expected one strict primary and one retrospective sensitivity policy")


def run(root, retrospective_config=None):
    root = Path(root).resolve()
    config_path = Path(retrospective_config or root / "config/phase1_1_retrospective.yaml").resolve()
    results = root / "results/phase1_1"
    processed = root / "data/processed/phase1_1"
    results.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    logging.Formatter.converter = time.gmtime
    logging.basicConfig(level=logging.INFO, force=True,
                        format="%(asctime)sZ %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(root / "logs/phase1_1.log")])
    comparison_path = root / "results/coverage_comparison.json"
    report = {"phase": "1.1", "status": "running", "started_at_utc": utc_now(),
              "errors": [], "environment": environment()}
    write_json(comparison_path, report)
    try:
        report["primary_preservation_before"] = verify_preservation(root)
        primary_path = root / "results/data_audit.json"
        primary = json.loads(primary_path.read_text())
        if primary["status"] != "completed":
            raise ValueError("Phase 1 must have a completed primary audit")
        strict_config = load_config(root / "config/phase1.yaml")
        retro_config = load_config(config_path)
        ensure_only_timestamp_policy_differs(strict_config, retro_config)
        if sha256(root / "config/phase1.yaml") != primary["config_sha256"]:
            raise ValueError("Strict configuration differs from the primary audit")
        for key in ["tweet_provenance", "market_provenance"]:
            source = primary[key]
            if sha256(root / source["snapshot_path"]) != source["snapshot_sha256"]:
                raise ValueError(f"Source checksum mismatch: {key}")
        raw = pd.read_parquet(root / primary["tweet_provenance"]["snapshot_path"])
        strict = pd.read_parquet(root / "data/processed/bitcoin_tweets.parquet")
        market = pd.read_parquet(root / "data/processed/btc_usd_ohlcv.parquet")
        saved_ledger = pd.read_parquet(root / "data/processed/tweet_exclusion_ledger.parquet")
        report["primary_audit_path"] = "results/data_audit.json"
        report["primary_audit_sha256"] = sha256(primary_path)
        report["retrospective_configuration"] = retro_config
        report["retrospective_config_sha256"] = sha256(config_path)
        report["market_validation"] = validate_market(market, strict_config)
        if not report["market_validation"]["passed"]:
            raise ValueError("Existing market snapshot failed validation")

        LOG.info("Reproducing strict preprocessing in memory; primary files will not be written")
        reproduced, strict_ledger, strict_stats = preprocess_tweets(raw, strict_config)
        pd.testing.assert_frame_equal(strict, reproduced)
        pd.testing.assert_frame_equal(saved_ledger, strict_ledger)
        if strict_stats != primary["tweets"]:
            raise ValueError("Strict preprocessing statistics do not reproduce the primary audit")
        report["strict_reproduction"] = {"tweets_identical": True, "ledger_identical": True,
                                         "statistics_identical": True}
        LOG.info("Generating separately named retrospective sensitivity outputs")
        retro, retro_ledger, retro_stats = preprocess_tweets(raw, retro_config)
        retro = annotate_timestamp_policy(retro, retro_config, raw)
        report["tweet_validation"] = {"strict": validate_tweets(strict, strict_config),
                                       "retrospective": validate_tweets(retro, retro_config)}
        if not all(check["passed"] for check in report["tweet_validation"].values()):
            raise ValueError("Policy-aware tweet validation failed")
        retro.to_parquet(processed / "bitcoin_tweets_retrospective.parquet", index=False)
        retro_ledger.to_parquet(processed / "tweet_exclusion_ledger_retrospective.parquet", index=False)

        frames, monthly_frames, stage_stats, daily_by_policy, variant_reports = [], [], [], {}, {}
        for policy, tweets, ledger, statistics, config in [
            ("strict", strict, strict_ledger, strict_stats, strict_config),
            ("retrospective", retro, retro_ledger, retro_stats, retro_config),
        ]:
            daily, monthly, yearly, aligned, summary = variant_coverage(tweets, market, config, policy)
            if len(aligned) != primary["coverage"]["calendar_days"] or aligned.market_missing.any():
                raise ValueError(f"Full market calendar was not preserved for {policy}")
            daily_by_policy[policy] = daily
            variant_reports[policy] = summary
            daily.to_csv(processed / f"daily_coverage_{policy}.csv")
            monthly.to_csv(processed / f"monthly_coverage_{policy}.csv")
            yearly.to_csv(processed / f"yearly_coverage_{policy}.csv")
            aligned.to_csv(processed / f"market_calendar_with_text_coverage_{policy}.csv")
            d, m, s = stage_coverage(ledger, statistics, raw, config, policy)
            # This joins row-level exclusion accounting to final calendar aggregation.
            final = d.loc[d.stage.eq(statistics["stages"][-1]["stage"]) & d.date_basis.eq("alignment")].set_index("date")
            if not final.tweet_count.equals(daily.tweet_count):
                raise ValueError(f"Stage and final daily coverage disagree for {policy}")
            frames.append(d)
            monthly_frames.append(m)
            stage_stats.extend(s)
        stages_daily = pd.concat(frames, ignore_index=True)
        stages_monthly = pd.concat(monthly_frames, ignore_index=True)
        stages_daily.to_csv(results / "per_stage_daily_coverage.csv", index=False)
        stages_monthly.to_csv(results / "per_stage_monthly_coverage.csv", index=False)
        write_json(results / "per_stage_coverage_summary.json", stage_stats)
        gap = primary["coverage"]["longest_consecutive_missing_period"]
        gap_totals, gap_dates = investigate_gap(stages_daily, gap)
        gap_totals.to_csv(results / "strict_gap_per_stage.csv", index=False)
        gap_dates.to_csv(results / "strict_gap_daily_attribution.csv", index=False)
        attribution_counts = gap_dates.groupby(["policy", "date_basis", "first_coverage_loss"]).size()
        gap_rows = gap_totals.to_dict(orient="records")
        report["original_strict_gap_investigation"] = {
            "interval": gap, "stage_counts": gap_rows,
            "first_coverage_loss_counts": [
                {"policy": policy, "date_basis": basis, "cause": cause, "days": int(count)}
                for (policy, basis, cause), count in attribution_counts.items()],
            "method": "Reconstruct every cumulative population from its first-exclusion ledger. Attribute each originally missing day to absent raw records or the first filter making that day empty. Attribution is conditional on the documented filter order, not an order-independent causal estimate. All-crypto stages are explicitly labeled; both creation and policy-alignment date bases are retained.",
        }
        report["variants"] = variant_reports
        report["difference"] = compare_variants(strict, retro, daily_by_policy["strict"], daily_by_policy["retrospective"])
        compared_daily = daily_by_policy["strict"].add_prefix("strict_").join(daily_by_policy["retrospective"].add_prefix("retrospective_"))
        compared_daily.to_csv(results / "daily_policy_comparison.csv")
        report["plots"] = [str(Path(path).relative_to(root)) for path in comparison_plots(
            daily_by_policy["strict"], daily_by_policy["retrospective"], stages_monthly,
            gap_totals, results / "plots")]
        report["assumptions_and_limitations"] = [
            "Strict remains the primary dataset. Publication-only alignment is a separate retrospective sensitivity assumption, not verified collection availability.",
            "The exact source revision, records, cleaning, language and deduplication rules are unchanged; only the missing-collection exclusion policy differs.",
            "Known later collection and edit timestamps are always respected, even for otherwise publication-aligned records. Missing collection timestamps remain null.",
            "An absent collection or edit observation cannot establish historical accessibility or rule out unobserved edits. Retrospective results cannot support a point-in-time or live-trading claim.",
            "Added earlier uncertain originals can displace later strict duplicate-text records under the existing global earliest-alignment rule; compare both source rows and text keys.",
            "First-loss gap attribution depends on filter order and the date basis. Pre-collection-filter alignment counts are hypothetical when collection time is unknown.",
            "Coverage recovery does not establish language accuracy, sample representativeness, sentiment quality or predictive utility. No sentiment, labels, models or backtests are produced.",
        ]
        report["primary_preservation_after"] = verify_preservation(root)
        report["artifacts"] = [{"path": str(path.relative_to(root)), "sha256": sha256(path), "bytes": path.stat().st_size}
                               for path in sorted(list(processed.glob("*")) + list(results.rglob("*"))) if path.is_file()]
        retrospective_report = {
            "phase": "1.1", "status": "completed", "timestamp_policy": "retrospective",
            "primary_dataset": False, "configuration": retro_config,
            "configuration_sha256": sha256(config_path), "primary_audit_sha256": sha256(primary_path),
            "tweet_provenance": primary["tweet_provenance"], "market_provenance": primary["market_provenance"],
            "tweets": retro_stats, "coverage": variant_reports["retrospective"],
            "tweet_validation": report["tweet_validation"]["retrospective"],
            "market_validation": report["market_validation"],
            "assumptions_and_limitations": report["assumptions_and_limitations"],
            "environment": report["environment"], "finished_at_utc": utc_now(),
            "artifacts": [item for item in report["artifacts"] if "/data/" in "/" + item["path"]],
        }
        write_json(root / "results/data_audit_retrospective.json", retrospective_report)
        report["retrospective_audit_path"] = "results/data_audit_retrospective.json"
        report["retrospective_audit_sha256"] = sha256(root / report["retrospective_audit_path"])
        report["status"] = "completed"
        LOG.info("Phase 1.1 complete: strict %s tweets/%s days; retrospective %s tweets/%s days",
                 len(strict), variant_reports["strict"]["days_with_tweets"], len(retro), variant_reports["retrospective"]["days_with_tweets"])
    except Exception as exc:
        report["status"] = "failed"
        report["errors"].append({"type": type(exc).__name__, "message": str(exc)})
        LOG.exception("Phase 1.1 failed")
        raise
    finally:
        report["finished_at_utc"] = utc_now()
        write_json(comparison_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--retrospective-config", type=Path)
    args = parser.parse_args()
    run(args.root, args.retrospective_config)
