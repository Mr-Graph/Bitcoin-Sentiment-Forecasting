"""Bounded, staged search and shared-hyperparameter ablations."""
import json
import logging
import time

import numpy as np
import pandas as pd

from .data import GROUPS
from .evaluate import metrics
from .models import fit_predict

LOG = logging.getLogger(__name__)
MODELS = ("logistic", "xgboost", "gru")


def candidates(config, model):
    if model == "logistic":
        return [{"C": c} for c in config["logistic"]["C"]]
    if model == "xgboost":
        return [{**config["xgboost"]["fixed"], **entry} for entry in config["xgboost"]["candidates"]]
    options = config["gru"]
    fixed = {key: options[key] for key in ("num_layers", "batch_size", "learning_rate", "weight_decay", "dropout")}
    return [{**fixed, "length": length, "hidden_size": width, "epochs": options["epoch_budgets"][0]}
            for length in options["sequence_lengths"] for width in options["hidden_sizes"]]


def choose(runs):
    """Ties use lexicographic canonical config order, independent of submission order."""
    return min(runs, key=lambda run: (-run["balanced_accuracy"], run["candidate_key"]))


class Evaluator:
    def __init__(self, study, config):
        self.study, self.config = study, config
        self.runs, self.frames, self.fit_records, self.curves = {}, {}, [], []

    def evaluate(self, policy, group, model, treatment, parameters, seeds):
        key = json.dumps([policy, group, model, treatment, parameters, list(seeds)], sort_keys=True)
        if key in self.runs:
            return self.runs[key]
        run_id = f"run_{len(self.runs) + 1:03d}"
        rows = []
        predictors = self.study.predictors(policy, group, treatment)
        for fold in range(1, 5):
            train, val = self.study.members(fold)
            if model == "gru":
                # Keep training endpoints identical across GRU lengths.
                train = train.loc[train.sequence_30d_eligible]
                length = parameters["length"]
                if not val[f"sequence_{length}d_eligible"].all():
                    raise ValueError("Sequence run would drop validation dates")
                x_train, cells = self.study.sequences(predictors, train.date, length)
                x_val, _ = self.study.sequences(predictors, val.date, length)
                fit_rows = predictors.iloc[cells].to_numpy()
                if predictors.index[cells].max() > train.date.max():
                    raise ValueError("GRU scaler includes later predictors")
            else:
                x_train = predictors.loc[train.date].to_numpy()
                x_val = predictors.loc[val.date].to_numpy()
                fit_rows = x_train
            y_train = self.study.targets.loc[train.date, "target"].to_numpy()
            measurements = []
            for seed in seeds:
                if model in ("majority", "persistence"):
                    started = time.perf_counter()
                    majority = int(y_train.mean() > 0.5) if model == "majority" else None
                    elapsed = time.perf_counter() - started
                    started = time.perf_counter()
                    hard = (np.full(len(val), majority) if model == "majority"
                            else predictors.loc[val.date, "return_1d"].gt(0).astype(int).to_numpy())
                    predictions = np.full(len(val), np.nan)
                    timing = {"train_seconds": elapsed, "inference_seconds": time.perf_counter() - started,
                              "device": "cpu", "scaler_rows": 0, "parameter_count": None}
                    curves = []
                else:
                    predictions, timing, curves = fit_predict(
                        model, parameters, seed, x_train, y_train, x_val, fit_rows)
                self.fit_records.append({"run_id": run_id, "fold": fold, "seed": seed,
                                         "train_rows": len(train), "validation_rows": len(val),
                                         "last_train_target_date": str(train.target_date.max().date()),
                                         "first_validation_target_date": str(val.target_date.min().date()), **timing})
                self.curves.extend({"run_id": run_id, "fold": fold, "seed": seed, **point} for point in curves)
                measurements.append(predictions)
            base = val[["date", "target_date", "fold"]].copy()
            base["target"] = self.study.targets.loc[val.date, "target"].to_numpy()
            for column in self.study.index.filter(regex="^matched_").columns:
                base[column] = self.study.index.loc[val.date, column].to_numpy()

            def record(probability, seed):
                result = base.copy()
                result["probability"] = probability
                result["prediction"] = (hard if model in ("majority", "persistence")
                                        else (probability >= self.config["threshold"]).astype(int))
                result["seed"] = seed
                rows.append(result)

            if len(seeds) > 1:
                for probability, seed in zip(measurements, seeds):
                    record(probability, str(seed))
                record(np.mean(measurements, axis=0), "ensemble")
            else:
                record(measurements[0], str(seeds[0]))
        all_predictions = pd.concat(rows, ignore_index=True)
        primary_seed = "ensemble" if len(seeds) > 1 else str(seeds[0])
        primary = all_predictions.loc[all_predictions.seed.eq(primary_seed)]
        if len(primary) != 365 or not primary.target_date.is_unique:
            raise ValueError("Every candidate must predict the same 365 validation dates")
        run = {"run_id": run_id, "policy": policy, "group": group, "model": model, "treatment": treatment,
               "parameters": parameters, "seeds": list(seeds), "summary_seed": primary_seed,
               "balanced_accuracy": metrics(primary)["balanced_accuracy"], "candidate_key": key, "stages": []}
        self.runs[key] = run
        self.frames[run_id] = all_predictions
        return run

    def screen_group(self, model, group):
        treatment = "none" if group in ("market_only", "market_plus_coverage") else "zero"
        seed = [self.config["screen_seed"]]

        def test(parameters, fill, stage):
            run = self.evaluate("strict", group, model, fill, parameters, seed)
            run["stages"].append(stage)
            return run

        screened = [test(p, treatment, "architecture_screen") for p in candidates(self.config, model)]
        best = choose(screened)
        if model == "gru":
            longer = {**best["parameters"], "epochs": self.config["gru"]["epoch_budgets"][1]}
            best = choose([best, test(longer, treatment, "epoch_budget_screen")])
        if treatment == "zero":
            best["stages"].append("treatment_reference")
            fills = self.config["finite_treatments"][1:]
            if model == "xgboost":
                fills = fills + [self.config["xgboost_extra_treatment"]]
            best = choose([best] + [test(best["parameters"], fill, "treatment_screen") for fill in fills])
        return best

    def comparison(self, policy, model, group, specification, stage, treatment=None):
        seeds = self.config["gru_seeds"] if model == "gru" else [self.config["screen_seed"]]
        run = self.evaluate(policy, group, model, treatment or specification["treatment"],
                            specification["parameters"], seeds)
        run["stages"].append(stage)
        return run

    def run_study(self):
        for model in ("majority", "persistence"):
            self.evaluate("strict", "market_only", model, "none", {}, [self.config["screen_seed"]])["stages"].append("baseline")
        strict, controlled, retrospective = {}, {}, {}
        for model in MODELS:
            winners = {}
            for group in GROUPS:
                winners[group] = self.screen_group(model, group)
                LOG.info("%s %s screen completed", model, group)
            for group, winner in winners.items():
                key = (model, group)
                strict[key] = self.comparison("strict", model, group, winner, "independently_selected")
                fill = "none" if group in ("market_only", "market_plus_coverage") else "zero"
                controlled[key] = self.comparison("strict", model, group, winners["market_only"], "shared_market_hyperparameters", fill)
                if group != "market_only":
                    retrospective[key] = self.comparison("retrospective", model, group, winner, "retrospective_reuse")
        return strict, controlled, retrospective

    def output(self, run):
        frame = self.frames[run["run_id"]]
        return frame.loc[frame.seed.eq(run["summary_seed"])].reset_index(drop=True)
