"""Fit, save and predict before the scorer has access to 2024 labels."""
import logging
import tempfile
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from xgboost import XGBClassifier

from ..forecasting.models import GRUClassifier, scale_from_training
from ..io import sha256, utc_now, write_json
from .inputs import RefitInputs, identity, specifications, verify_previous

LOG = logging.getLogger(__name__)


def fit_estimator(model, params, seed, train, labels):
    """Phase 4A estimator and optimizer settings, returning the fitted estimator for export."""
    if model == "logistic":
        estimator = LogisticRegression(C=params["C"], penalty="l2", solver="lbfgs", max_iter=2000, random_state=seed)
        return estimator.fit(train, labels)
    if model == "xgboost":
        estimator = XGBClassifier(**params, objective="binary:logistic", eval_metric="logloss",
                                  tree_method="hist", n_jobs=1, random_state=seed, device="cpu")
        return estimator.fit(train, labels)
    if model != "gru":
        raise ValueError(f"Unknown frozen estimator: {model}")
    torch.manual_seed(seed)
    estimator = GRUClassifier(train.shape[-1], params)
    optimizer = torch.optim.Adam(estimator.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    loss_function = nn.BCEWithLogitsLoss()
    features = torch.as_tensor(train, dtype=torch.float32)
    targets = torch.as_tensor(labels, dtype=torch.float32)
    estimator.train()
    for _ in range(params["epochs"]):
        for start in range(0, len(targets), params["batch_size"]):
            stop = start + params["batch_size"]
            optimizer.zero_grad(set_to_none=True)
            loss_function(estimator(features[start:stop]), targets[start:stop]).backward()
            optimizer.step()
    estimator.eval()
    return estimator


def probabilities(model, estimator, array):
    if model == "gru":
        estimator.eval()
        with torch.inference_mode():
            return estimator(torch.as_tensor(array, dtype=torch.float32)).sigmoid().numpy()
    return estimator.predict_proba(array)[:, 1]


def save_model(model, estimator, folder, seed):
    if model == "gru":
        path = folder / f"seed_{seed}.pt"
        torch.save(estimator.state_dict(), path)
        return path, sum(p.numel() for p in estimator.parameters()), {}
    if model == "xgboost":
        path = folder / f"seed_{seed}.ubj"
        estimator.save_model(path)
        nodes = estimator.get_booster().trees_to_dataframe()
        leaves = int(nodes.Feature.eq("Leaf").sum())
        return path, leaves, {"trees": int(nodes.Tree.nunique()), "split_nodes": len(nodes) - leaves,
                              "parameter_count_definition": "Fitted leaf scores"}
    path = folder / f"seed_{seed}.joblib"
    joblib.dump(estimator, path)
    return path, int(estimator.coef_.size + estimator.intercept_.size), {}


def fit_configuration(inputs, spec, config_id, model_root):
    model, params = spec["model"], spec["parameters"]
    train, labels, heldout, fit = inputs.arrays(spec)
    folder = model_root / config_id
    folder.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    preprocessing = None
    scaler_seconds = 0.0
    if model in ("logistic", "gru"):
        train, heldout, scaler = scale_from_training(train, heldout, fit.to_numpy())
        preprocessing = folder / "scaler.joblib"
        joblib.dump(scaler, preprocessing)
        scaler_seconds = time.perf_counter() - started
    elif np.isinf(train).any() or np.isinf(heldout).any():
        raise ValueError("Infinite predictors in accepted data")
    table = inputs.test[["target_date", "decision_cutoff_utc", *inputs.test.filter(regex="^matched_").columns]]
    rows, fits = [], []

    def add(seed, probability, hard):
        rows.append(table.assign(configuration_id=config_id, seed=seed,
                                 probability=probability, prediction=hard).reset_index())

    if model in ("majority", "persistence"):
        majority = int(labels.mean() > .5) if model == "majority" else None
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        hard = (np.full(len(table), majority) if model == "majority" else
                (heldout[:, spec["predictor_columns"].index("return_1d")] > 0).astype(int))
        inference_seconds = time.perf_counter() - started
        path = folder / "rule.json"
        write_json(path, {"rule": params["rule"], "fitted_majority": majority,
                          "training_class_counts": {"0": int((labels == 0).sum()), "1": int((labels == 1).sum())}})
        fits.append({"seed": "hard", "path": path, "parameter_count": int(model == "majority"),
                     "train_seconds": train_seconds, "inference_seconds": inference_seconds})
        add("hard", np.nan, hard)
    else:
        estimates = []
        for seed in spec["seeds"]:
            start = time.perf_counter()
            estimator = fit_estimator(model, params, seed, train, labels)
            elapsed = time.perf_counter() - start
            # Save trained parameters before using this estimator on held-out predictors.
            path, count, details = save_model(model, estimator, folder, seed)
            start = time.perf_counter()
            probability = probabilities(model, estimator, heldout)
            inference_seconds = time.perf_counter() - start
            if not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
                raise ValueError("Invalid held-out probabilities")
            fits.append({"seed": str(seed), "path": path, "parameter_count": count, "train_seconds": elapsed,
                         "inference_seconds": inference_seconds, **details})
            estimates.append(probability)
            add(str(seed), probability, (probability >= spec["threshold"]).astype(int))
        if model == "gru":
            probability = np.mean(estimates, axis=0)
            add("ensemble", probability, (probability >= spec["threshold"]).astype(int))
    metadata = {
        "train_rows": len(labels), "fit_predictor_date_min": str(fit.index.min().date()),
        "fit_predictor_date_max": str(fit.index.max().date()),
        "scaler_rows": len(fit) if preprocessing else 0, "scaler_seconds": scaler_seconds,
        "preprocessing": preprocessing, "fits": fits, "device": "cpu",
        "summary_seed": "ensemble" if model == "gru" else fits[0]["seed"],
    }
    return pd.concat(rows, ignore_index=True), metadata


def run_refit(root, folder, frozen, previous, threads, stats_config):
    started = time.perf_counter()
    specs, aliases, phase3 = specifications(root, frozen)
    inputs = RefitInputs(root, phase3, frozen["final_refit"])
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    models = root / "data/processed/phase4b/models"
    models.mkdir(parents=True, exist_ok=True)
    manifest = {"frozen_manifest_sha256": previous["phase4a_selection_sha256"],
                "threshold": frozen["threshold"], "primary_comparison": frozen["primary_comparison"],
                "experiments": aliases, "configurations": {}, "test_target_dates": len(inputs.test),
                "bootstrap_plan": stats_config}
    frames = []
    with tempfile.TemporaryDirectory(prefix=".phase4b-", dir=models.parent) as temporary:
        from pathlib import Path
        staged = Path(temporary)
        with threadpool_limits(limits=threads):
            for key, spec in specs.items():
                frame, metadata = fit_configuration(inputs, spec, key, staged)
                frames.append(frame)
                for entry in metadata["fits"]:
                    path = entry["path"]
                    entry["sha256"] = sha256(path)
                    entry["path"] = str((models / path.relative_to(staged)).relative_to(root))
                path = metadata["preprocessing"]
                if path is not None:
                    metadata["preprocessing"] = {"path": str((models / path.relative_to(staged)).relative_to(root)),
                                                 "sha256": sha256(path)}
                manifest["configurations"][key] = {"specification": spec, **metadata}
        for path in staged.rglob("*"):
            if path.is_file():
                destination = models / path.relative_to(staged)
                destination.parent.mkdir(parents=True, exist_ok=True)
                path.replace(destination)
    predictions = pd.concat(frames, ignore_index=True)
    path = folder / "test_predictions.parquet"
    temporary_prediction = path.with_suffix(".parquet.tmp")
    predictions.to_parquet(temporary_prediction, index=False)
    temporary_prediction.replace(path)
    write_json(folder / "final_model_manifest.json", manifest)
    if verify_previous(root) != previous:
        raise ValueError("Prior artifacts changed during refit")
    seal = {
        "sealed_at_utc": utc_now(), "target_labels_loaded_for_scoring": False,
        "frozen_manifest_sha256": previous["phase4a_selection_sha256"], "bootstrap_plan_sha256": identity(stats_config),
        "prediction_sha256": sha256(path), "model_manifest_sha256": sha256(folder / "final_model_manifest.json"),
        "prediction_rows": len(predictions), "unique_configurations": len(specs),
        "experiment_identities": len(aliases),
        "last_training_target_date": str(inputs.labels.target_date.max().date()),
        "first_heldout_cutoff_utc": str(inputs.test.decision_cutoff_utc.min()),
        "refit_elapsed_seconds": time.perf_counter() - started,
    }
    write_json(folder / "prediction_seal.json", seal)
    LOG.info("Sealed %d predictions across %d configurations before scoring", len(predictions), len(specs))
    return seal
