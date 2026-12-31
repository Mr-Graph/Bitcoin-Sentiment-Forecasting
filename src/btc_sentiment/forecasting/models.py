"""CPU baselines, fold-local preprocessing and compact classifiers."""
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from xgboost import XGBClassifier


class GRUClassifier(nn.Module):
    def __init__(self, width, parameters):
        super().__init__()
        self.gru = nn.GRU(width, parameters["hidden_size"], num_layers=parameters["num_layers"], batch_first=True)
        self.head = nn.Sequential(nn.Dropout(parameters["dropout"]), nn.Linear(parameters["hidden_size"], 1))

    def forward(self, data):
        _, hidden = self.gru(data)
        return self.head(hidden[-1]).squeeze(-1)


def scale_from_training(train, validation, fit_rows):
    if not all(np.isfinite(values).all() for values in (train, validation, fit_rows)):
        raise ValueError("StandardScaler models require finite Phase 3 predictors")
    scaler = StandardScaler().fit(fit_rows)
    width = train.shape[-1]
    def transform(values):
        return scaler.transform(values.reshape(-1, width)).reshape(values.shape)
    return transform(train), transform(validation), scaler


def fit_predict(model, parameters, seed, train, y_train, validation, scaler_rows):
    """Validation predictors are used for inference after training completes."""
    started = time.perf_counter()
    curves, parameter_count, scaler = [], None, None
    if model in ("logistic", "gru"):
        train, validation, scaler = scale_from_training(train, validation, scaler_rows)
    elif np.isinf(train).any() or np.isinf(validation).any():
        raise ValueError("XGBoost permits missing predictors but requires finite observed values")
    if model == "logistic":
        estimator = LogisticRegression(C=parameters["C"], penalty="l2", solver="lbfgs",
                                       max_iter=2000, random_state=seed)
        estimator.fit(train, y_train)
        parameter_count = int(estimator.coef_.size + estimator.intercept_.size)
    elif model == "xgboost":
        estimator = XGBClassifier(**parameters, objective="binary:logistic", eval_metric="logloss",
                                  tree_method="hist", n_jobs=1, random_state=seed, device="cpu")
        estimator.fit(train, y_train)
    elif model == "gru":
        torch.manual_seed(seed)
        estimator = GRUClassifier(train.shape[-1], parameters)
        parameter_count = sum(p.numel() for p in estimator.parameters())
        optimizer = torch.optim.Adam(estimator.parameters(), lr=parameters["learning_rate"],
                                     weight_decay=parameters["weight_decay"])
        loss_function = nn.BCEWithLogitsLoss()
        features = torch.as_tensor(train, dtype=torch.float32)
        labels = torch.as_tensor(y_train, dtype=torch.float32)
        estimator.train()
        for epoch in range(1, parameters["epochs"] + 1):
            loss_total = 0.0
            for offset in range(0, len(labels), parameters["batch_size"]):
                stop = offset + parameters["batch_size"]
                batch = labels[offset:stop]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(estimator(features[offset:stop]), batch)
                loss.backward()
                optimizer.step()
                loss_total += float(loss.detach()) * len(batch)
            curves.append({"epoch": epoch, "training_loss": loss_total / len(labels)})
    else:
        raise ValueError(f"Unknown model {model}")
    train_seconds = time.perf_counter() - started
    started = time.perf_counter()
    if model == "gru":
        estimator.eval()
        with torch.inference_mode():
            probability = estimator(torch.as_tensor(validation, dtype=torch.float32)).sigmoid().numpy()
    else:
        probability = estimator.predict_proba(validation)[:, 1]
    inference_seconds = time.perf_counter() - started
    tree_structure = {}
    if model == "xgboost":
        booster = estimator.get_booster()
        nodes = booster.trees_to_dataframe()
        parameter_count = int(nodes.Feature.eq("Leaf").sum())
        tree_structure = {"trees": int(nodes.Tree.nunique()),
                          "split_nodes": len(nodes) - parameter_count,
                          "parameter_count_definition": "Learned leaf scores, excluding splits and base score"}
    return probability, {
        "train_seconds": train_seconds, "inference_seconds": inference_seconds,
        "scaler_rows": int(scaler.n_samples_seen_) if scaler is not None else 0,
        "scaler_mean": scaler.mean_.tolist() if scaler is not None else None,
        "parameter_count": parameter_count, "device": "cpu", **tree_structure,
    }, curves
