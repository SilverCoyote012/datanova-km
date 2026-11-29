"""
DataNova Solutions - Semantic / hybrid search.

Three ways of ranking the documents for a query:
    "tfidf"      Phase I method: TF-IDF with Porter stemmer + cosine similarity.
                 It matches words, so "holidays" does NOT match "vacation".
    "embedding"  Cosine similarity between the query embedding and the document
                 embeddings (all-MiniLM-L6-v2). It matches meanings.
    "hybrid"     Weighted mix of both: EMBEDDING_WEIGHT * embedding
                 + (1 - EMBEDDING_WEIGHT) * tfidf. This is the default.

All scores are in [0, 1]. Results below `min_score` are discarded, which fixes the
Phase I limitation of having no minimum similarity threshold.

Public function (integration contract, section 3.3):
    search(query, top_k=5, method="hybrid", min_score=0.25) -> list of document results
"""

from functools import lru_cache

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from km.data import load_documents

METHODS = ("tfidf", "embedding", "hybrid")

# Weight of the embedding score inside the hybrid score (the rest goes to TF-IDF).
# 0.7 / 0.3 is the starting point of the work plan; evaluate_retrieval.py compares
# other values and the chosen one is documented in the technical section.
EMBEDDING_WEIGHT = 0.7

_stemmer = PorterStemmer()
# Default scikit-learn tokenizer: lowercase + split into words + remove English stop words
_base_analyzer = TfidfVectorizer(lowercase=True, stop_words="english").build_analyzer()


def stemmed_words(text):
    """Reduce every word to its root, so "deploy" and "deployment" count as one term."""
    return [_stemmer.stem(word) for word in _base_analyzer(text)]


@lru_cache(maxsize=1)
def _tfidf_index():
    """Build the TF-IDF index once: (vectorizer, document vectors)."""
    df = load_documents()
    contents = (df["title"] + ". " + df["text"]).tolist()
    vectorizer = TfidfVectorizer(analyzer=stemmed_words)
    document_vectors = vectorizer.fit_transform(contents)
    return vectorizer, document_vectors


def _tfidf_scores(query):
    """TF-IDF cosine similarity between the query and every document."""
    vectorizer, document_vectors = _tfidf_index()
    query_vector = vectorizer.transform([query])
    return cosine_similarity(query_vector, document_vectors).ravel()


def _embedding_scores(query):
    """Embedding cosine similarity between the query and every document.

    The vectors are normalized, so cosine = dot product. Negative values (very
    different meaning) are cut to 0 so the score stays in [0, 1].
    """
    # Imported here so that method="tfidf" works without sentence-transformers
    from km.embeddings import embed_texts, get_document_embeddings

    query_vector = embed_texts([query])[0]
    similarities = get_document_embeddings() @ query_vector
    return np.clip(similarities, 0.0, 1.0)


def score_all(query, method="hybrid"):
    """Score of EVERY document for the query (no threshold, no sorting).

    Same order as km.data.load_documents(). The evaluation script uses it to
    compare methods and to choose the weight and the threshold.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of: {', '.join(METHODS)}")
    if method == "tfidf":
        scores = _tfidf_scores(query)
    elif method == "embedding":
        scores = _embedding_scores(query)
    else:
        scores = (EMBEDDING_WEIGHT * _embedding_scores(query)
                  + (1 - EMBEDDING_WEIGHT) * _tfidf_scores(query))
    return np.clip(scores, 0.0, 1.0)


def search(query, top_k=5, method="hybrid", min_score=0.25):
    """Search the documents and return the best matches.

    Args:
        query: question or keywords in natural language.
        top_k: maximum number of results.
        method: "tfidf", "embedding" or "hybrid".
        min_score: results with a lower score are discarded (so the list can be
            shorter than top_k, or empty when nothing is relevant).

    Returns:
        List of "document results" sorted by score (highest first):
        {"id", "title", "category", "doc_type", "concept", "text", "score"}
    """
    if method not in METHODS:
        raise ValueError(f"Unknown method '{method}'. Use one of: {', '.join(METHODS)}")
    if not query or not query.strip() or top_k <= 0:
        return []

    df = load_documents()
    scores = score_all(query.strip(), method)

    # Highest score first; if two scores are equal, the lower id goes first
    ranking = sorted(range(len(df)), key=lambda i: (-scores[i], df["id"].iloc[i]))

    results = []
    for index in ranking[:top_k]:
        if scores[index] < min_score:
            break                      # the rest are lower, so we can stop
        row = df.iloc[index]
        results.append({
            "id": int(row["id"]),
            "title": row["title"],
            "category": row["category"],
            "doc_type": row["doc_type"],
            "concept": row["concept"],
            "text": row["text"],
            "score": float(scores[index]),
        })
    return results
