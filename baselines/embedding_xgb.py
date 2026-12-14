import argparse
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier

from features import TAGS, embeddings, load_data
from fusion import thresholds, validation_split


def evaluate(x, y, folds, jobs):
    outer = MultilabelStratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    scores = np.empty(y.shape, dtype=np.float32)
    predicted = np.empty(y.shape, dtype=bool)

    for fold, (pool, test) in enumerate(outer.split(x, y), 1):
        tr, va = validation_split(y[pool], seed=42 + fold)
        train, val = pool[tr], pool[va]
        clf = OneVsRestClassifier(
            XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=jobs,
            ),
            n_jobs=1,
        )
        clf.fit(x[train], y[train])
        cutoffs = thresholds(y[val], clf.predict_proba(x[val]))
        scores[test] = clf.predict_proba(x[test])
        predicted[test] = scores[test] >= cutoffs
        print(f"Finished fold {fold}/{folds}", flush=True)

    f1 = f1_score(y, predicted, average=None, zero_division=0)
    ap = average_precision_score(y, scores, average=None)
    return {
        "n_problems": len(y),
        "embedding_dim": x.shape[1],
        "macro_f1": float(f1.mean()),
        "micro_f1": float(f1_score(y, predicted, average="micro", zero_division=0)),
        "macro_ap": float(ap.mean()),
        "by_tag": {
            tag: {"f1": float(f1[i]), "ap": float(ap[i]), "support": int(y[:, i].sum())}
            for i, tag in enumerate(TAGS)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory of problem JSON files.")
    parser.add_argument("--cache", type=Path, help="Embedding directory (default: DATA/embeddings).")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4, help="Threads per XGBoost model.")
    parser.add_argument("--out", type=Path, help="Optional metrics JSON file.")
    args = parser.parse_args()

    rows = load_data(args.data)
    notes, code = embeddings(rows, args.cache or args.data / "embeddings")
    x = np.concatenate((notes.numpy(), code.numpy()), axis=1)
    y = np.array([row.target for row in rows], dtype=np.int8)
    report = json.dumps(evaluate(x, y, args.folds, args.jobs), indent=2)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
