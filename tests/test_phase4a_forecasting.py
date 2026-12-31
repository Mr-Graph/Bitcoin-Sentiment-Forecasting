"""Phase 4A checks for temporal boundaries, fitting, and reproducible comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

from btc_sentiment.forecasting import data
from btc_sentiment.forecasting.evaluate import metrics, paired
from btc_sentiment.forecasting.models import fit_predict, scale_from_training
from btc_sentiment.forecasting.search import choose
from btc_sentiment.io import sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/phase4a"


@pytest.fixture(scope="module")
def study():
    if not (ROOT / "data/processed/phase3/targets.parquet").exists():
        pytest.skip("Phase 3 datasets are required")
    return data.StudyData(ROOT)


def test_target_reader_never_materializes_heldout_labels(tmp_path, monkeypatch):
    dates = pd.date_range("2023-12-28", periods=7, name="date", tz="UTC")
    frame = pd.DataFrame({"target_date": dates + data.DAY, "decision_cutoff_utc": dates + data.DAY,
                          "target_available_at_utc": dates + 2 * data.DAY,
                          "target": [1, 0, 1, 999, 999, 999, 999],
                          "next_day_realized_return": 999.0}, index=dates)
    path = tmp_path / "targets.parquet"
    frame.to_parquet(path, row_group_size=2)
    original = data.pq.ParquetFile

    class CheckProjection:
        def __init__(self, target):
            self.file = original(target)

        def read(self, *, columns, **kwargs):
            assert "target" not in columns and "next_day_realized_return" not in columns
            return self.file.read(columns=columns, **kwargs)

        def iter_batches(self, *, batch_size, columns, **kwargs):
            assert batch_size == 3 and columns == ["target"]
            iterator = self.file.iter_batches(batch_size=batch_size, columns=columns, **kwargs)
            yield next(iterator)
            pytest.fail("Reader requested more batches after the permitted prefix")

    monkeypatch.setattr(data.pq, "ParquetFile", CheckProjection)
    actual = data.load_pre2024_targets(path)
    assert actual.target.tolist() == [1, 0, 1]
    assert actual.target_date.max() == pd.Timestamp("2023-12-31", tz="UTC")


def test_scaler_fits_only_training_rows():
    train = np.array([[0.], [2.]])
    a, b, fitted = scale_from_training(train, np.array([[100.]]), train)
    c, d, changed = scale_from_training(train, np.array([[-100.]]), train)
    np.testing.assert_array_equal(a, c)
    assert fitted.mean_[0] == changed.mean_[0] == 1
    assert fitted.n_samples_seen_ == 2
    assert b.item() == 99 and d.item() == -101
    with pytest.raises(ValueError, match="finite"):
        scale_from_training(train, np.array([[np.nan]]), train)


def test_gru_reproducibility_on_cpu():
    train = np.linspace(-1, 1, 36).reshape(6, 3, 2)
    kwargs = dict(model="gru", parameters={"hidden_size": 4, "dropout": .2, "num_layers": 1,
                  "learning_rate": .003, "weight_decay": .001, "epochs": 2, "batch_size": 3},
                  seed=42, train=train, validation=train[:2], y_train=np.array([0, 1] * 3),
                  scaler_rows=train.reshape(-1, 2))
    import torch
    torch.set_num_threads(1)
    a, _, losses_a = fit_predict(**kwargs)
    b, _, losses_b = fit_predict(**kwargs)
    np.testing.assert_array_equal(a, b)
    assert losses_a == losses_b


def test_deterministic_candidate_selection_and_tie_rule():
    runs = [{"balanced_accuracy": .51, "candidate_key": "a"},
            {"balanced_accuracy": .52, "candidate_key": "c"},
            {"balanced_accuracy": .52, "candidate_key": "b"}]
    assert choose(runs) == choose(list(reversed(runs))) == runs[2]


def test_metrics_and_hard_baseline_probability_exclusion():
    frame = pd.DataFrame({"target": [0, 0, 0, 1, 1], "prediction": [0, 1, 0, 1, 0],
                          "probability": [.2, .8, .3, .9, .4]})
    result = metrics(frame)
    assert result["balanced_accuracy"] == pytest.approx(7 / 12)
    assert result["accuracy"] == .6
    assert result["precision"] == result["recall"] == result["f1"] == .5
    assert result["roc_auc"] == pytest.approx(5 / 6)
    assert result["log_loss"] == pytest.approx(-np.log([.8, .2, .7, .9, .4]).mean())
    assert [result[k] for k in ("tn", "fp", "fn", "tp")] == [2, 1, 1, 1]
    hard = metrics(frame.assign(probability=np.nan))
    assert hard["roc_auc"] is None and hard["log_loss"] is None
    with pytest.raises(ValueError, match="partial"):
        metrics(frame.assign(probability=[.2, np.nan, .3, .9, .4]))


def test_paired_metrics_reject_nonmatching_dates():
    frame = pd.DataFrame({"date": [1, 2], "target_date": [2, 3], "target": [0, 1], "fold": 1,
                          "probability": np.nan, "prediction": [0, 1]})
    different = frame.assign(prediction=[1, 1])
    delta = paired(frame, different)
    assert delta["delta_balanced_accuracy"] == .5 and delta["left_only_correct"] == 1
    with pytest.raises(AssertionError):
        paired(frame, different.assign(date=[2, 3]))


def test_allowlist_rejects_target_and_coverage_controls_cannot_include_sentiment(study):
    dictionary = data.read_json(ROOT / "results/phase3/feature_dictionary.json")
    import copy
    manifest = copy.deepcopy(study.manifests["strict"])
    manifest["groups"]["market_only"]["predictor_columns"][0] = "target"
    with pytest.raises(ValueError, match="allowlist"):
        data.validate_allowlists(manifest, dictionary)
    manifest = copy.deepcopy(study.manifests["strict"])
    manifest["groups"]["market_plus_coverage"]["predictor_columns"][-1] = "mean_sentiment"
    with pytest.raises(ValueError, match="dictionary"):
        data.validate_allowlists(manifest, dictionary)


def test_actual_fold_alignment_and_sequence_scaler_dates(study):
    assert study.targets.target_date.lt(data.BOUNDARY).all()
    assert len(study.targets) == 729
    frame = study.predictors("strict", "market_only", "none")
    for fold in range(1, 5):
        train, validation = study.members(fold)
        assert train.date.max() < validation.date.min()
        assert study.targets.loc[train.date, "target_available_at_utc"].max() <= validation.decision_cutoff_utc.min()
        eligible = train.loc[train.sequence_30d_eligible, "date"]
        for length in [7, 14, 30]:
            window, fit_days = study.sequences(frame, eligible, length)
            np.testing.assert_array_equal(window[:, -1], frame.loc[eligible].to_numpy())
            assert frame.index[fit_days].max() == eligible.max()
            assert frame.index[fit_days].max() < validation.date.min()


@pytest.fixture(scope="module")
def finished():
    path = RESULTS / "training_audit.json"
    if not path.exists():
        pytest.skip("Run Phase 4A to check its completed outputs")
    result = data.read_json(path)
    assert result["status"] == "completed"
    return result


def test_actual_oof_same_dates_and_matched_predictions(finished):
    dated = pd.read_parquet(RESULTS / "oof_predictions.parquet")
    assert dated.target_date.dt.year.eq(2023).all()
    assert not dated.duplicated(["run_id", "seed", "target_date"]).any()
    assert dated.groupby(["run_id", "seed"]).size().eq(365).all()
    assert dated.groupby(["run_id", "seed"]).matched_strict_eligible.sum().eq(213).all()
    for _, run in dated.loc[dated.model.eq("gru")].groupby("run_id"):
        if not run.seed.eq("ensemble").any():
            continue
        seeds = run.loc[~run.seed.eq("ensemble")].groupby("target_date").probability.mean()
        ensemble = run.loc[run.seed.eq("ensemble")].set_index("target_date").probability.sort_index()
        np.testing.assert_allclose(seeds, ensemble, atol=1e-7)


def test_frozen_retro_configs_and_preserved_artifacts(finished):
    selection = data.read_json(RESULTS / "selected_configs.json")
    for model, groups in selection["retrospective"].items():
        for group, retro in groups.items():
            strict = selection["independent"][model][group]
            for field in ["parameters", "treatment", "seeds", "predictor_columns"]:
                assert retro[field] == strict[field]
    assert data.verify_previous(ROOT) == finished["preservation_before"] == finished["preservation_after"]
    for name, digest in finished["output_sha256"].items():
        assert sha256(ROOT / name) == digest
