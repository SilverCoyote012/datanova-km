"""
DataNova Solutions - Data loading and shared constants.

Every component of the system (classifier, search, recommender, chatbot and
knowledge graph) reads the documents through this module, so all of them use
the same data and the same order of documents.

Columns of data/documents.csv: id, title, doc_type, category, concept, text
"""

from functools import lru_cache
from pathlib import Path

import pandas as pd

# Absolute path to data/documents.csv, so the module works from any folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "documents.csv"

REQUIRED_COLUMNS = ["id", "title", "doc_type", "category", "concept", "text"]

# The five areas of DataNova (labels predicted by the classifier)
CATEGORIES = [
    "Human Resources",
    "Software Development",
    "IT Security",
    "Customer Support",
    "Finance",
]

# The five document types of the ontology
DOC_TYPES = ["Policy", "Manual", "Procedure", "Report", "Technical documentation"]

# Concepts of the ontology for each area. The first two of each area come from
# Phase I; "Training & development", "Code quality & testing" and
# "Security awareness" were added in the final phase for the new documents.
CONCEPTS = {
    "Human Resources": ["Hiring & onboarding", "Leave & remote work", "Training & development"],
    "Software Development": ["API & deployment", "Version control", "Code quality & testing"],
    "IT Security": ["Passwords & access", "Incidents & backup", "Security awareness"],
    "Customer Support": ["Tickets & support", "Customers"],
    "Finance": ["Budget & expenses", "Invoicing"],
}


def _validate(df):
    """Check that the CSV has the expected columns and valid values."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"documents.csv is missing the columns: {missing}")
    if not df["id"].is_unique:
        raise ValueError("documents.csv has repeated ids")
    bad_categories = set(df["category"]) - set(CATEGORIES)
    if bad_categories:
        raise ValueError(f"Unknown categories: {bad_categories}")
    bad_types = set(df["doc_type"]) - set(DOC_TYPES)
    if bad_types:
        raise ValueError(f"Unknown document types: {bad_types}")
    for _, row in df.iterrows():
        if row["concept"] not in CONCEPTS[row["category"]]:
            raise ValueError(f"Document {row['id']}: concept '{row['concept']}' "
                             f"does not belong to {row['category']}")


@lru_cache(maxsize=4)
def _load_cached(path):
    df = pd.read_csv(path)
    _validate(df)
    return df.sort_values("id").reset_index(drop=True)


def load_documents(path=DATA_PATH):
    """Return all the documents as a DataFrame, sorted by id.

    The file is read only once (cached). A copy is returned so that callers
    can add columns without changing the cached data.
    """
    return _load_cached(str(path)).copy()


def get_document(doc_id):
    """Return one document as a dict (id, title, doc_type, category, concept, text)."""
    df = load_documents()
    rows = df[df["id"] == int(doc_id)]
    if rows.empty:
        raise KeyError(f"There is no document with id {doc_id}")
    row = rows.iloc[0]
    return {
        "id": int(row["id"]),
        "title": row["title"],
        "doc_type": row["doc_type"],
        "category": row["category"],
        "concept": row["concept"],
        "text": row["text"],
    }
