from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from torch import Tensor
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_fscore_support,
)

from features import TAGS, Problem
from fusion import (
    fit_preprocessing,
    model_inputs,
    probabilities,
    thresholds,
    train_network,
    validation_split,
)


def evaluate(problems : list[Problem], vectors : tuple[Tensor, Tensor], y, out : Path, seeds : list[int], folds : int, epochs : int):
    method = "tfidf_only" if vectors is None else "fusion"
    splitter = MultilabelStratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = np.empty((len(seeds), len(problems), len(TAGS)), dtype=np.float32)
    predicted = np.zeros((len(seeds), len(problems), len(TAGS)), dtype=np.float32)
    test_fold = np.empty(len(problems), dtype=int)

    with (out / "thresholds.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["fold", "seed", *TAGS])

        # Cross validation
        for fold, (pool, test) in enumerate(splitter.split(y, y), 1):
            train_idx, val_idx = validation_split(y[pool], seed=42 + fold)
            train, val = pool[train_idx], pool[val_idx]
            prep = fit_preprocessing(problems, y, train)
            inputs = model_inputs(problems, vectors, *prep)
            test_fold[test] = fold
            for j, seed in enumerate(seeds):
                log_dir = out / "tensorboard" / f"fold-{fold}_seed-{seed}"
                net = train_network(inputs, y, train, seed, epochs, log_dir=log_dir, val=val)
                thlds = thresholds(y[val], probabilities(net, inputs, val))
                writer.writerow([fold, seed, *thlds.tolist()])
                scores[j, test] = probabilities(net, inputs, test)
                predicted[j, test] = scores[j, test] >= thlds
            print(f"Fold {fold}/{folds} completed ({len(test)} held-out problems).")

    per_seed = []
    per_tag = []
    with (out / "predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["filename", "fold", "seed", "true_tags", "predicted_tags", *TAGS, "method"])
        for j, seed in enumerate(seeds):
            precision, recall, f1, support = precision_recall_fscore_support(
                y, predicted[j], zero_division=0
            )
            ap = average_precision_score(y, scores[j], average=None)
            per_seed.append(
                {
                    "seed": seed,
                    "macro_f1": float(f1.mean()),
                    "micro_f1": float(f1_score(y, predicted[j], average="micro", zero_division=0)),
                    "macro_ap": float(ap.mean()),
                    "exact_match": float((y == predicted[j]).all(1).mean()),
                }
            )
            per_tag.append(np.stack((precision, recall, f1, ap), axis=1))
            for i, problem in enumerate(problems):
                true = "|".join(t for t, yes in zip(TAGS, y[i]) if yes)
                found = "|".join(t for t, yes in zip(TAGS, predicted[j, i]) if yes)
                writer.writerow([problem.filename, test_fold[i], seed, true, found, *scores[j, i].tolist(), method])

    metrics = {k: float(np.mean([r[k] for r in per_seed])) for k in per_seed[0] if k != "seed"}
    detail = {}
    for tag, n, values in zip(TAGS, support, np.mean(per_tag, axis=0)):
        detail[tag] = {
            "support": int(n),
            **dict(zip(("precision", "recall", "f1", "ap"), values.tolist())),
        }
    report = {"method": method, "problems": len(y), "folds": folds, "mean": metrics, "by_seed": per_seed, "by_tag": detail}
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Macro-F1 {metrics['macro_f1']:.4f}, micro-F1 {metrics['micro_f1']:.4f}.")

