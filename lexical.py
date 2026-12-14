from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import chi2

from features import TAGS, Problem

PATTERNS = {
    "notes": r"(?u)\b\w+\b|<=|>=|!=|[≤≥≠√×≡%+*/^=<>-]",
    "code": r"(?u)\b\w+\b|\*\*|//|<<|>>|==|!=|<=|>=|[+*/%&|^~<>=-]",
}
TERMS_PER_TAG = {"notes": 64, "code": 32}


def vectorizer(field, terms=None):
    return TfidfVectorizer(
        token_pattern=PATTERNS[field],
        ngram_range=(1, 2),
        sublinear_tf=True,
        dtype=np.float32,
        vocabulary=terms,
        min_df=4 if terms is None else 1,
        max_df=0.98 if terms is None else 1.0,
    )


class TfidfFeatures:
    def __init__(self, blocks):
        self.blocks = blocks
        self.vectorizers = {}
        for field in PATTERNS:
            block = blocks[field]
            if block["terms"]:
                vec = vectorizer(field, block["terms"])
                vec.idf_ = np.asarray(block["idf"], dtype=np.float32)
                self.vectorizers[field] = vec

    @classmethod
    def fit(cls, train_problems : list[Problem], train_targets : np.ndarray):
        blocks = {}
        for field in PATTERNS:
            vec = vectorizer(field)
            try:
                x = vec.fit_transform([getattr(pb, field) for pb in train_problems])
            except ValueError as exc:
                if not any(
                    msg in str(exc)
                    for msg in ("empty vocabulary", "After pruning", "max_df corresponds")
                ):
                    raise
                blocks[field] = {"terms": [], "idf": []}
                continue
            chosen = set()
            for column in range(len(TAGS)):
                y = train_targets[:, column]
                if y.min() != y.max():
                    scores, _ = chi2(x, y)
                    top = np.argsort(-scores, kind="stable")[: TERMS_PER_TAG[field]]
                    chosen.update(i for i in top if np.isfinite(scores[i]) and scores[i] > 0)
            indices = sorted(chosen)
            blocks[field] = {
                "terms": vec.get_feature_names_out()[indices].tolist(),
                "idf": vec.idf_[indices].tolist(),
            }
        return cls(blocks)

    def transform(self, problems : list[Problem]):
        parts = [
            vec.transform([getattr(pb, field) for pb in problems]).toarray()
            for field, vec in self.vectorizers.items()
        ]
        return np.hstack(parts) if parts else np.empty((len(problems), 0), dtype=np.float32)
