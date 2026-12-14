import argparse
import json
from pathlib import Path

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from scipy.sparse import hstack
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score
from sklearn.multiclass import OneVsRestClassifier
from xgboost import XGBClassifier

from features import TAGS, load_data
from fusion import thresholds, validation_split
from lexical import vectorizer


def sparse_features(documents, train, min_df):
    blocks = []
    widths = {}
    for field, texts in documents.items():
        vec = vectorizer(field).set_params(min_df=min_df)
        try:
            vec.fit([texts[i] for i in train])
        except ValueError as exc:
            if not any(
                msg in str(exc) for msg in ("empty vocabulary", "After pruning", "max_df corresponds")
            ):
                raise
            widths[field] = 0
            continue
        widths[field] = len(vec.vocabulary_)
        blocks.append(vec.transform(texts))
    if not blocks:
        raise ValueError(f"No terms survived min_df={min_df} in this training fold.")
    return hstack(blocks, format="csr"), widths


def evaluate(documents, y, splits, min_df):
    scores = np.empty(y.shape, dtype=np.float64)
    predicted = np.empty(y.shape, dtype=bool)
    widths = []
    for fold, (train, val, test) in enumerate(splits, 1):
        x, width = sparse_features(documents, train, min_df)
        clf = OneVsRestClassifier(XGBClassifier(
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_estimators=200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=4,
        ))
        clf.fit(x[train], y[train])
        cutoffs = thresholds(y[val], clf.predict_proba(x[val]))
        scores[test] = clf.predict_proba(x[test])
        predicted[test] = scores[test] >= cutoffs
        widths.append(width)
        print(
            f"min_df={min_df}  fold={fold}  statement={width['notes']}  code={width['code']}", flush=True
        )

    f1 = f1_score(y, predicted, average=None, zero_division=0)
    ap = average_precision_score(y, scores, average=None)
    return {
        "macro_f1": float(f1.mean()),
        "micro_f1": float(f1_score(y, predicted, average="micro", zero_division=0)),
        "macro_ap": float(ap.mean()),
        "by_tag": {
            tag: {"f1": float(f1[i]), "ap": float(ap[i]), "support": int(y[:, i].sum())}
            for i, tag in enumerate(TAGS)
        },
        "vocabulary_sizes_by_fold": widths,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="Directory with one problem per JSON file."
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", type=Path, help="Optional output JSON file.")
    args = parser.parse_args()

    rows = load_data(args.data)
    y = np.array([row.target for row in rows], dtype=np.int8)
    documents = {field: [getattr(row, field) for row in rows] for field in ("notes", "code")}

    # Match the neural evaluator's outer folds and inner validation rows.
    outer = MultilabelStratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    splits = []
    for fold, (pool, test) in enumerate(outer.split(y, y), 1):
        tr, va = validation_split(y[pool], seed=42 + fold)
        splits.append((pool[tr], pool[va], test))

    results = {str(df): evaluate(documents, y, splits, df) for df in (4, 2)}
    report = json.dumps(results, indent=2)
    print(report)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
