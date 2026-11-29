"""
DataNova Solutions - Document recommender.

Two kinds of recommendations (integration contract, section 3.3):

    similar_documents(doc_id, top_k=3)
        Content-based ("more like this"): cosine similarity between the embedding
        of the document and the embeddings of all the others.

    recommend_from_history(query_history, viewed_ids, top_k=5)
        Context-based: builds a "user profile" vector from the recent queries and
        the viewed documents (recent ones weigh more) and recommends the most
        similar documents the user has NOT viewed yet. Documents of the area and
        concept the user explores most get a small boost.
        With no history at all (cold start) it returns the most "central"
        documents, one per area first, with the reason "Popular in DataNova".

Both functions return "document results" plus a "reason":
    {"id", "title", "category", "doc_type", "concept", "text", "score", "reason"}
"""

from collections import defaultdict

import numpy as np

from km.data import CATEGORIES, get_document, load_documents
from km.embeddings import embed_texts, get_document_embeddings

# How fast old history items lose weight: the newest item weighs 1, the previous
# one DECAY, the one before DECAY**2, and so on (exponential decay).
DECAY = 0.7

# Share of the profile that comes from queries vs. viewed documents
# (when only one of the two exists, it gets 100%).
QUERY_SHARE = 0.5

# Light boost (added to the cosine score) for documents of the area / concept
# that appears most in the history. Each boost is multiplied by the share of the
# history that points to that area or concept (a number between 0 and 1).
CATEGORY_BOOST = 0.05
CONCEPT_BOOST = 0.05

# A query only counts as "pointing to an area" if its best document is at least this similar
MIN_QUERY_MATCH = 0.25


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _result(row, score, reason):
    """Build a document result (with reason) from a row of the documents table."""
    return {
        "id": int(row["id"]),
        "title": row["title"],
        "category": row["category"],
        "doc_type": row["doc_type"],
        "concept": row["concept"],
        "text": row["text"],
        "score": float(min(max(score, 0.0), 1.0)),
        "reason": reason,
    }


def _decay_weights(n):
    """Weights for n history items ordered from oldest to newest; they sum to 1."""
    if n == 0:
        return np.zeros(0)
    weights = np.array([DECAY ** (n - 1 - i) for i in range(n)])
    return weights / weights.sum()


def _unit(vector):
    """Scale a vector to length 1 (returns it unchanged if it is all zeros)."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def _cold_start(df, vectors, viewed, top_k):
    """No history: recommend the most 'central' documents, one per area first.

    Centrality = similarity of the document to the average document of the whole
    repository, so these are the documents most representative of DataNova.
    """
    centroid = _unit(vectors.mean(axis=0))
    centrality = vectors @ centroid
    candidates = [i for i in range(len(df)) if int(df["id"].iloc[i]) not in viewed]

    chosen = []
    for category in CATEGORIES:              # best document of each area
        in_area = [i for i in candidates if df["category"].iloc[i] == category]
        if in_area:
            chosen.append(max(in_area, key=lambda i: centrality[i]))
    rest = sorted((i for i in candidates if i not in chosen), key=lambda i: -centrality[i])
    chosen += rest

    results = [_result(df.iloc[i], centrality[i], "Popular in DataNova") for i in chosen[:top_k]]
    results.sort(key=lambda r: (-r["score"], r["id"]))
    return results


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def similar_documents(doc_id, top_k=3):
    """Documents with the most similar content to the given document ("more like this").

    The document itself is never returned. Raises KeyError if doc_id does not exist.
    """
    document = get_document(doc_id)           # raises KeyError for an unknown id
    if top_k <= 0:
        return []

    df = load_documents()
    vectors = get_document_embeddings()
    position = int(df.index[df["id"] == int(doc_id)][0])
    similarities = vectors @ vectors[position]

    reason = f"Similar content to '{document['title']}'"
    ranking = sorted((i for i in range(len(df)) if i != position),
                     key=lambda i: (-similarities[i], int(df["id"].iloc[i])))
    return [_result(df.iloc[i], similarities[i], reason) for i in ranking[:top_k]]


def recommend_from_history(query_history, viewed_ids, top_k=5):
    """Recommend documents from the recent queries and the viewed documents.

    Args:
        query_history: queries in order, the oldest first and the newest last.
        viewed_ids: ids of the documents already opened, same order (newest last).
            They are never recommended again.
        top_k: maximum number of recommendations.
    """
    if top_k <= 0:
        return []

    df = load_documents()
    vectors = get_document_embeddings()
    viewed = {int(i) for i in (viewed_ids or [])}
    queries = [q.strip() for q in (query_history or []) if q and q.strip()]

    # Positions (rows) of the viewed documents, in the order they were viewed
    id_to_position = {int(doc_id): pos for pos, doc_id in enumerate(df["id"])}
    viewed_positions = [id_to_position[int(i)] for i in (viewed_ids or [])
                        if int(i) in id_to_position]

    if not queries and not viewed_positions:
        return _cold_start(df, vectors, viewed, top_k)

    # --- 1. User profile vector: weighted average of queries and viewed documents
    query_vectors = embed_texts(queries) if queries else np.zeros((0, vectors.shape[1]))
    doc_vectors = vectors[viewed_positions] if viewed_positions else np.zeros((0, vectors.shape[1]))

    query_weights = _decay_weights(len(queries))
    doc_weights = _decay_weights(len(viewed_positions))
    if queries and viewed_positions:
        query_weights, doc_weights = QUERY_SHARE * query_weights, (1 - QUERY_SHARE) * doc_weights

    profile = _unit(query_weights @ query_vectors + doc_weights @ doc_vectors)
    scores = vectors @ profile

    # --- 2. Light boost for the area and concept the user explores the most
    category_weight, concept_weight = defaultdict(float), defaultdict(float)
    for weight, position in zip(doc_weights, viewed_positions):
        category_weight[df["category"].iloc[position]] += weight
        concept_weight[df["concept"].iloc[position]] += weight
    for weight, query_vector in zip(query_weights, query_vectors):
        similarities = vectors @ query_vector
        best = int(similarities.argmax())
        if similarities[best] >= MIN_QUERY_MATCH:          # the query points to a topic
            category_weight[df["category"].iloc[best]] += weight
            concept_weight[df["concept"].iloc[best]] += weight

    total = sum(category_weight.values())
    if total > 0:
        for i in range(len(df)):
            scores[i] += CATEGORY_BOOST * category_weight[df["category"].iloc[i]] / total
            scores[i] += CONCEPT_BOOST * concept_weight[df["concept"].iloc[i]] / total

    # --- 3. Best documents that were not viewed yet
    candidates = [i for i in range(len(df)) if int(df["id"].iloc[i]) not in viewed]
    candidates.sort(key=lambda i: (-scores[i], int(df["id"].iloc[i])))

    results = []
    for i in candidates[:top_k]:
        reason = _reason(i, vectors, queries, query_vectors, viewed_positions, df)
        results.append(_result(df.iloc[i], scores[i], reason))
    return results


def _reason(index, vectors, queries, query_vectors, viewed_positions, df):
    """Explain a recommendation using the history item most related to the document."""
    # Best viewed document (most similar to the recommended one)
    best_doc, best_doc_sim = None, -1.0
    for position in viewed_positions:
        similarity = float(vectors[index] @ vectors[position])
        if similarity > best_doc_sim:
            best_doc, best_doc_sim = position, similarity

    # Up to 2 recent queries that are most similar to the recommended document
    query_sims = [(float(vectors[index] @ q), n) for n, q in enumerate(query_vectors)]
    query_sims = [item for item in query_sims if item[0] >= MIN_QUERY_MATCH]
    best_query_sim = max((s for s, _ in query_sims), default=-1.0)

    if query_sims and best_query_sim >= best_doc_sim:
        top = sorted(query_sims, reverse=True)[:2]
        top_queries = [queries[n] for _, n in sorted(top, key=lambda item: item[1])]
        listed = ", ".join(f"'{q}'" for q in top_queries)
        return f"Based on your recent searches: {listed}"
    if best_doc is not None:
        return f"Related to '{df['title'].iloc[best_doc]}', which you viewed"
    return f"Matches your recent interest in {df['category'].iloc[index]}"
