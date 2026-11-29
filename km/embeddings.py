"""
DataNova Solutions - Sentence embeddings.

This module loads the pretrained model sentence-transformers/all-MiniLM-L6-v2
(small, runs on CPU, English) and turns texts into vectors. The vectors are
L2-normalized, so the cosine similarity between two texts is just a dot product.

Public functions (integration contract, section 3.3):
    embed_texts(texts)           -> np.ndarray of shape (n, 384)
    get_document_embeddings()    -> np.ndarray of shape (n_documents, 384),
                                    in the same order as km.data.load_documents()

The embeddings of the documents are also saved in data/doc_embeddings.npy so the
app starts faster. The file is recomputed when the documents change.
"""

import hashlib
from functools import lru_cache

import numpy as np

from km.data import DATA_PATH, load_documents

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"   # small (~90 MB), CPU, English
EMBEDDING_DIM = 384

# Disk cache of the document embeddings (a small file: 50 documents x 384 numbers)
EMBEDDINGS_PATH = DATA_PATH.parent / "doc_embeddings.npy"
HASH_PATH = DATA_PATH.parent / "doc_embeddings.sha256"


@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformers model once and keep it in memory (CPU)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise ImportError(
            "The package 'sentence-transformers' is required for embeddings. "
            "Install it with: pip install sentence-transformers"
        ) from error
    return SentenceTransformer(MODEL_NAME, device="cpu")


def embed_texts(texts):
    """Turn a list of texts into L2-normalized embeddings.

    Returns a float32 array of shape (len(texts), 384).
    """
    if isinstance(texts, str):          # be forgiving: accept a single string
        texts = [texts]
    texts = list(texts)
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    vectors = get_model().encode(
        texts,
        normalize_embeddings=True,      # length 1, so cosine similarity = dot product
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(vectors, dtype=np.float32)


def document_contents():
    """Return the text we embed for each document: title + '. ' + text."""
    df = load_documents()
    return (df["title"] + ". " + df["text"]).tolist()


def _contents_hash(contents):
    """Fingerprint of the model name and the documents (to detect changes in the CSV)."""
    digest = hashlib.sha256(MODEL_NAME.encode("utf-8"))
    for content in contents:
        digest.update(content.encode("utf-8"))
    return digest.hexdigest()


def _read_disk_cache(expected_hash, n_documents):
    """Return the saved embeddings if they match the current documents, else None."""
    try:
        if HASH_PATH.read_text().strip() != expected_hash:
            return None
        vectors = np.load(EMBEDDINGS_PATH)
    except (OSError, ValueError):
        return None
    if vectors.shape != (n_documents, EMBEDDING_DIM):
        return None
    return vectors.astype(np.float32)


def _write_disk_cache(vectors, content_hash):
    """Save the embeddings. If the folder is read-only (e.g. a server), just skip it."""
    try:
        np.save(EMBEDDINGS_PATH, vectors)
        HASH_PATH.write_text(content_hash)
    except OSError:
        pass


@lru_cache(maxsize=1)
def get_document_embeddings():
    """Embeddings of 'title. text' for every document, same order as load_documents().

    First it tries the file data/doc_embeddings.npy; if it is missing or the
    documents changed, it computes the embeddings and saves them again.
    The returned array is read-only because it is shared (cached) by all callers.
    """
    contents = document_contents()
    content_hash = _contents_hash(contents)

    vectors = _read_disk_cache(content_hash, len(contents))
    if vectors is None:
        vectors = embed_texts(contents)
        _write_disk_cache(vectors, content_hash)

    vectors.setflags(write=False)
    return vectors
