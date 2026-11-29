"""
DataNova Solutions - Automated document classification (final version).

Phase I used TF-IDF + Multinomial Naive Bayes. In the final phase we compare
four models with the same evaluation (see evaluation/evaluate_classification.py)
and the best one is used by classify_text():

    tfidf_nb           TF-IDF + Multinomial Naive Bayes (Phase I baseline)
    tfidf_logreg       TF-IDF (words + word pairs) + Logistic Regression
    tfidf_svm          TF-IDF (words + word pairs) + Linear SVM with calibrated probabilities
    embeddings_logreg  Sentence embeddings (all-MiniLM-L6-v2) + Logistic Regression

As in Phase I, only the body of the document (column "text") is used, because
the category must be inferred from the content.
"""

import importlib.util
import json
from functools import lru_cache

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.svm import LinearSVC

from km.data import PROJECT_ROOT, load_documents

RANDOM_STATE = 42
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
METRICS_PATH = PROJECT_ROOT / "evaluation" / "results" / "classification_metrics.json"
DEFAULT_MODEL = "tfidf_logreg"  # used when the evaluation has not been run yet

MODEL_DESCRIPTIONS = {
    "tfidf_nb": "TF-IDF + Naive Bayes (Phase I baseline)",
    "tfidf_logreg": "TF-IDF + Logistic Regression",
    "tfidf_svm": "TF-IDF + Linear SVM (calibrated)",
    "embeddings_logreg": "Sentence embeddings (all-MiniLM-L6-v2) + Logistic Regression",
}


# ---------------------------------------------------------------------------
# Sentence embeddings
# ---------------------------------------------------------------------------

def embeddings_available():
    """True if the sentence-transformers library is installed."""
    return importlib.util.find_spec("sentence_transformers") is not None


@lru_cache(maxsize=1)
def _local_embedding_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")


def _embed(texts):
    """Turn a list of texts into normalized sentence embeddings.

    It uses km.embeddings (Person 2's module) when it exists, so the whole system
    shares one model in memory; otherwise it loads the same model locally.
    """
    texts = [str(text) for text in texts]
    try:
        from km.embeddings import embed_texts
        return np.asarray(embed_texts(texts))
    except ImportError:
        return _local_embedding_model().encode(texts, normalize_embeddings=True)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _tfidf():
    # Words and pairs of words, English stop words removed, sublinear term frequency
    return TfidfVectorizer(lowercase=True, stop_words="english",
                           ngram_range=(1, 2), sublinear_tf=True)


def build_model(name):
    """Return an untrained scikit-learn pipeline for the given model name."""
    if name == "tfidf_nb":
        # Exactly the Phase I configuration
        return make_pipeline(TfidfVectorizer(lowercase=True, stop_words="english"),
                             MultinomialNB(alpha=0.1))
    if name == "tfidf_logreg":
        return make_pipeline(_tfidf(),
                             LogisticRegression(C=20, max_iter=2000, random_state=RANDOM_STATE))
    if name == "tfidf_svm":
        # LinearSVC has no probabilities, so it is calibrated with an internal 3-fold CV
        return make_pipeline(_tfidf(),
                             CalibratedClassifierCV(LinearSVC(C=1.0, random_state=RANDOM_STATE), cv=3))
    if name == "embeddings_logreg":
        return make_pipeline(FunctionTransformer(_embed),
                             LogisticRegression(C=10, max_iter=2000, random_state=RANDOM_STATE))
    raise ValueError(f"Unknown model '{name}'. Options: {list(MODEL_DESCRIPTIONS)}")


def selected_model_name():
    """Name of the final model.

    It is the best model of the last evaluation (classification_metrics.json).
    If that model needs sentence-transformers and the library is not installed,
    the best TF-IDF model is used instead.
    """
    if not METRICS_PATH.exists():
        return DEFAULT_MODEL
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    best = metrics.get("best_model", DEFAULT_MODEL)
    if best == "embeddings_logreg" and not embeddings_available():
        best = metrics.get("best_tfidf_model", DEFAULT_MODEL)
    return best


@lru_cache(maxsize=4)
def get_classifier(model_name=None):
    """Train the final model with ALL the documents (only the first time) and return it."""
    name = model_name or selected_model_name()
    df = load_documents()
    model = build_model(name)
    model.fit(df["text"], df["category"])
    model.datanova_name = name  # remember which model it is
    return model


def classify_text(text, model_name=None):
    """Classify a new document text into one of the five areas of DataNova.

    model_name is optional (e.g. "tfidf_nb"); by default the selected final model is used.

    Returns:
        {"category": str, "confidence": float, "probabilities": {category: float},
         "model": str}
    """
    if not text or not str(text).strip():
        raise ValueError("The text to classify is empty")
    model = get_classifier(model_name)
    probabilities = model.predict_proba([str(text)])[0]
    classes = list(model.classes_)
    order = np.argsort(probabilities)[::-1]
    return {
        "category": classes[order[0]],
        "confidence": round(float(probabilities[order[0]]), 4),
        "probabilities": {classes[i]: round(float(probabilities[i]), 4) for i in order},
        "model": MODEL_DESCRIPTIONS[model.datanova_name],
    }
