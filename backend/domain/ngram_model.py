"""Classify frame edge direction with character n-grams and ink balance."""
from hashlib import sha256
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from core.errors import DomainError
from domain.trace_samples import Direction

VECTORIZER_KWARGS = dict(
    analyzer="char", ngram_range=(2, 4), lowercase=False, sublinear_tf=True
)
MODEL_KWARGS = dict(C=2, random_state=5817)


def fit_direction_model(rows):
    """Fit the shared 2–4 char n-gram TF-IDF + signed ink-balance model.

    ``rows`` are ``reading_exemplars`` dictionaries with ``glyph_trace``,
    ``ink_balance`` and ``orientation``. The hyper-parameters are fixed so the
    shift selection engine scores sheets with the exact same model surface as
    :func:`infer`.
    """
    chars = TfidfVectorizer(**VECTORIZER_KWARGS)
    x_matrix = chars.fit_transform([item["glyph_trace"] for item in rows]).toarray()
    validated = np.column_stack((x_matrix, [item["ink_balance"] for item in rows]))
    model = LogisticRegression(**MODEL_KWARGS).fit(
        validated, [item["orientation"] for item in rows]
    )
    return chars, model


def class_probabilities(chars, model, form):
    target = chars.transform([form["glyph_trace"]]).toarray()
    probabilities = model.predict_proba(
        np.column_stack((target, [form["ink_balance"]]))
    )[0]
    return {
        str(label): float(prob)
        for label, prob in zip(model.classes_, probabilities, strict=True)
    }


def direction_margins(chars, model, sheets):
    """Return ``{sheet_code: |P(forward) - P(mirrored)|}`` for many sheets."""
    sheets = list(sheets)
    if not sheets:
        return {}
    target = chars.transform([item["glyph_trace"] for item in sheets]).toarray()
    features = np.column_stack((target, [float(item["ink_balance"]) for item in sheets]))
    probabilities = model.predict_proba(features)
    classes = [str(label) for label in model.classes_]
    forward_index = classes.index(Direction.FORWARD.value)
    mirrored_index = classes.index(Direction.MIRRORED.value)
    return {
        item["code"]: float(
            abs(probabilities[i, forward_index] - probabilities[i, mirrored_index])
        )
        for i, item in enumerate(sheets)
    }


def teaching_digest(rows) -> str:
    """Stable digest of the current 教样 rows (matches edge_diagnostics)."""
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def infer(conn, form):
    rows = conn.execute("SELECT * FROM reading_exemplars ORDER BY code").fetchall()
    if any(sum(row["orientation"] == direction for row in rows) < 8 for direction in Direction):
        raise DomainError(409, "Eight witness examples per rubbing side are required")
    chars, model = fit_direction_model(rows)
    probability = class_probabilities(chars, model, form)
    return (
        probability,
        len(rows),
        len(chars.vocabulary_),
        teaching_digest(rows),
    )
