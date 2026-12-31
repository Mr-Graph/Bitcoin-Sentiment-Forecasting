"""Frozen refit, prediction sealing and paired calendar resampling regression checks."""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from btc_sentiment.forecasting.data import read_json
from btc_sentiment.forecasting.evaluate import metrics
from btc_sentiment.forecasting.models import GRUClassifier, fit_predict, scale_from_training
from btc_sentiment.holdout import scoring
from btc_sentiment.holdout.inputs import RefitInputs, identity, load_frozen, specifications, verify_previous
from btc_sentiment.holdout.refit import fit_estimator, probabilities
from btc_sentiment.holdout.uncertainty import moving_block_indices, paired_intervals
from btc_sentiment.io import sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase4b"
PLAN = {"resamples": 5000, "block_days": [7, 14], "seed": 20241231, "confidence": .95}


@pytest.fixture(scope="module")
def frozen():
    if not (ROOT / "data/processed/phase3/targets.parquet").exists():
        pytest.skip("Accepted local artifacts required")
    return load_frozen(ROOT)[0]


@pytest.fixture(scope="module")
def completed(frozen):
    if not (RESULTS / "test_audit.json").exists() or not (RESULTS / "test_predictions.parquet").exists():
        pytest.skip("Run Phase 4B before checking actual outputs")
    report = read_json(RESULTS / "test_audit.json")
    assert report["status"] == "completed"
    return scoring.verify_seal(ROOT, RESULTS, frozen, PLAN), report


def test_frozen_aliases_deduplicate_preserving_every_experiment(frozen):
    specs, aliases, _ = specifications(ROOT, frozen)
    assert len(aliases) == 44 and len(specs) == 39
    for name, entry in aliases.items():
        branch, family, group = name.split("/")
        config = specs[entry["configuration_id"]]
        assert identity(config) == entry["configuration_id"]
        if branch == "baseline":
            continue
        old = frozen[branch][family][group]
        assert entry["phase4a_run_id"] == old["run_id"]
        for field in ("parameters", "treatment", "seeds", "predictor_columns", "policy"):
            assert config[field] == old[field]
    left = aliases["independent/logistic/market_plus_finbert"]["configuration_id"]
    right = aliases["controlled/logistic/market_plus_finbert"]["configuration_id"]
    assert left != right


def test_refit_uses_correct_labels_and_scaler_predictor_days(frozen, monkeypatch):
    specs, aliases, paths = specifications(ROOT, frozen)
    original_read = pd.read_parquet

    def read_guard(file, *args, **kwargs):
        assert not str(file).endswith("/targets.parquet"), "Refit cannot call the full/suffix outcome reader"
        return original_read(file, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", read_guard)
    inputs = RefitInputs(ROOT, paths, frozen["final_refit"])
    assert len(inputs.train) == 709 and len(inputs.train_gru) == 680
    assert inputs.labels.target_date.max().isoformat() == "2023-12-31T00:00:00+00:00"
    assert inputs.labels.target_available_at_utc.max() == inputs.test.decision_cutoff_utc.min()
    for model in ("logistic", "xgboost", "gru"):
        spec = specs[aliases[f"independent/{model}/market_plus_finbert"]["configuration_id"]]
        train, labels, future, fit = inputs.arrays(spec)
        assert len(labels) == len(train) == (680 if model == "gru" else 709)
        assert len(future) == 366
        assert fit.index.is_unique and fit.index.max() < inputs.test.index.min()
        frame = inputs.predictors(spec)
        expected = frame.loc[inputs.test.index].to_numpy()
        np.testing.assert_array_equal(future[:, -1] if model == "gru" else future, expected)


@pytest.mark.parametrize("model", ["logistic", "xgboost", "gru"])
def test_exportable_refit_matches_accepted_estimator_implementation(frozen, model):
    params = frozen["independent"][model]["market_plus_finbert"]["parameters"]
    rng = np.random.default_rng(777)
    train = rng.normal(size=(40, 7, 3) if model == "gru" else (40, 3))
    val = train[:8] / 3
    y = np.tile([1, 0], 20)
    fit_rows = train.reshape(-1, 3)
    import torch
    torch.set_num_threads(1)
    old, _, _ = fit_predict(model, params, 42, train, y, val, fit_rows)
    if model != "xgboost":
        train, val, _ = scale_from_training(train, val, fit_rows)
    estimator = fit_estimator(model, params, 42, train, y)
    np.testing.assert_array_equal(old, probabilities(model, estimator, val))


def test_missing_or_changed_seal_blocks_outcome_loader(tmp_path, frozen, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Evaluation must reject an unsealed prediction file before loading labels")

    monkeypatch.setattr(scoring, "load_heldout_labels", forbidden)
    with pytest.raises(FileNotFoundError):
        scoring.score(ROOT, tmp_path, frozen, PLAN)
    if (RESULTS / "prediction_seal.json").exists():
        shutil.copyfile(RESULTS / "prediction_seal.json", tmp_path / "prediction_seal.json")
        (tmp_path / "test_predictions.parquet").write_bytes(b"changed")
        with pytest.raises(ValueError, match="Sealed artifact has changed"):
            scoring.score(ROOT, tmp_path, frozen, PLAN)


def test_moving_blocks_are_reproducible_contiguous_and_non_circular():
    a = moving_block_indices(366, 7, 5000, 20241231)
    b = moving_block_indices(366, 7, 5000, 20241231)
    np.testing.assert_array_equal(a, b)
    assert a.shape == (5000, 366)
    assert a.min() == 0 and a.max() == 365
    within_blocks = np.arange(1, 366) % 7 != 0
    assert (np.diff(a, axis=1)[:, within_blocks] == 1).all()
    assert not np.array_equal(a, moving_block_indices(366, 14, 5000, 20241231))


def test_matched_mask_is_applied_after_calendar_resampling_and_invalid_samples_counted():
    # Sample 1 includes both matched rows with opposite correctness changes, 2 is empty,
    # 3 has only the successful positive row. Class definitions should not change.
    indices = np.array([[0, 1, 2, 3], [0, 1, 0, 1], [2, 2, 1, 0]])
    result = paired_intervals([0, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 0],
                              [False, False, True, True], indices, .95)
    assert result["observed_pairs"] == 2 and result["empty_resamples"] == 1
    assert result["accuracy"]["observed_difference"] == result["balanced_accuracy"]["observed_difference"] == 0
    assert result["accuracy"]["valid_resamples"] == 2
    assert result["accuracy"]["interval"] == pytest.approx([.025, .975])
    assert result["balanced_accuracy"]["valid_resamples"] == 1
    assert result["balanced_accuracy"]["interval"] == [0, 0]


def test_actual_predictions_complete_and_metrics_match_saved_report(completed):
    (seal, manifest, phase3), report = completed
    index = pd.read_parquet(ROOT / phase3["index_path"]).query("supervised_eligible and split == 'test'")
    predictions = pd.read_parquet(RESULTS / "test_predictions.parquet")
    assert seal["prediction_rows"] == len(predictions) == 28548
    assert seal["sealed_at_utc"] <= report["heldout_labels_opened_at_utc"]
    all_frames = scoring.check_predictions(predictions, manifest, index)
    primary = manifest["experiments"]["independent/logistic/market_plus_finbert"]["configuration_id"]
    frame = all_frames[primary, "42"]
    target = scoring.load_heldout_labels(ROOT / phase3["target_path"])
    scores = metrics(frame.merge(target[["target"]], left_on="date", right_index=True))
    saved = pd.read_csv(RESULTS / "test_model_comparison.csv").query(
        "experiment_id == 'independent/logistic/market_plus_finbert' and cohort == 'common'").iloc[0]
    for name, expected in scores.items():
        assert saved[name] == pytest.approx(expected)


@pytest.mark.parametrize("model", ["logistic", "xgboost", "gru"])
def test_saved_fits_reproduce_predictions_without_refitting(completed, frozen, model):
    (seal, manifest, phase3), _ = completed
    import joblib
    import torch
    from xgboost import XGBClassifier
    key = manifest["experiments"][f"independent/{model}/market_plus_finbert"]["configuration_id"]
    record = manifest["configurations"][key]
    spec = record["specification"]
    inputs = RefitInputs(ROOT, phase3, frozen["final_refit"])
    _, _, data, _ = inputs.arrays(spec)
    if record["preprocessing"]:
        scaler = joblib.load(ROOT / record["preprocessing"]["path"])
        assert scaler.n_samples_seen_ == record["scaler_rows"]
        data = scaler.transform(data.reshape(-1, data.shape[-1])).reshape(data.shape)
    member = record["fits"][0]
    path = ROOT / member["path"]
    if model == "gru":
        torch.set_num_threads(2)
        estimator = GRUClassifier(data.shape[-1], spec["parameters"])
        estimator.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    elif model == "xgboost":
        estimator = XGBClassifier(n_jobs=1)
        estimator.load_model(path)
    else:
        estimator = joblib.load(path)
    saved = pd.read_parquet(RESULTS / "test_predictions.parquet", filters=[
        ("configuration_id", "==", key), ("seed", "==", member["seed"])])
    np.testing.assert_allclose(probabilities(model, estimator, data), saved.probability, atol=1e-7, rtol=0)


def test_reported_intervals_and_prior_checksums(completed):
    _, audit = completed
    assert audit["preservation_before"] == audit["preservation_after"] == verify_previous(ROOT)
    for path, expected in audit["output_sha256"].items():
        assert sha256(ROOT / path) == expected
    stats = read_json(RESULTS / "statistical_analysis.json")
    assert len(stats["analyses"]) == 8 and stats["plan"] == PLAN
    for row in stats["analyses"]:
        assert row["observed_pairs"] == (366 if row["cohort"] == "common" else 242)
        for metric in ("accuracy", "balanced_accuracy"):
            counts = row[metric]
            assert counts["valid_resamples"] + counts["invalid_resamples"] == 5000
