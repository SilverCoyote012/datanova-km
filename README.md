# DataNova Solutions – Knowledge Management Prototype

Prototype of a knowledge management system for **DataNova Solutions**, a fictional mid-sized software and IT services company. The system can:

1. **Classify documents automatically** into the five areas of the company (TF-IDF + Naive Bayes).
2. **Search documents with natural language questions** (TF-IDF + cosine similarity).

## Repository contents

| File | Description |
|---|---|
| `documents.csv` | Test set: 30 short documents (6 per category) with `id`, `title`, `doc_type`, `category`, `text` |
| `classifier.py` | Automated document classification (Point 4) |
| `semantic_search.py` | Basic semantic search (Point 5) |
| `requirements.txt` | Python libraries needed |
| `screenshots/` | Evidence of execution |
| `docs/` | Knowledge lifecycle map and ontology of DataNova |

Categories: Human Resources, Software Development, IT Security, Customer Support, Finance.
Document types: Policy, Manual, Procedure, Report, Technical documentation.

## Installation

Requires Python 3.9 or newer.

```bash
pip install -r requirements.txt
```

## Usage

### Document classification

```bash
# Evaluate the model and classify 5 example documents
python classifier.py

# Classify your own text
python classifier.py --text "The security team found a virus on a laptop and isolated it from the network"
```

The script loads `documents.csv`, vectorizes the text with TF-IDF (English stop words removed), trains a Multinomial Naive Bayes model and evaluates it with 3-fold cross-validation repeated 10 times (~87% accuracy) and a 70/30 split. Then it trains with all 30 documents and predicts the category of new texts with a confidence percentage.

### Semantic search

```bash
# Run 5 example queries
python semantic_search.py

# Search with your own question (top 3 results by default)
python semantic_search.py --query "How many vacation days do I get?"

# Show more results
python semantic_search.py --query "I forgot my password and cannot log in" --top 5

# Interactive mode: type several questions, press Enter on an empty line to exit
python semantic_search.py --interactive
```

How it works:

1. Each document (title + text) is turned into a TF-IDF vector. Words are lowercased, English stop words are removed and words are reduced to their root with the Porter stemmer (`deployed` → `deploy`, `passwords` → `password`).
2. The query receives exactly the same treatment, using the same vocabulary.
3. The cosine similarity between the query vector and every document vector is calculated (0 = nothing in common, 1 = identical).
4. Documents are sorted by similarity and the top results are shown with their score, category and document type.

Example:

```
Query: "How do we deploy the application with Docker?"
  1. [0.543] Deployment Guide (#8, Software Development, Technical documentation)
  2. [0.104] Database Design Document (#12, Software Development, Technical documentation)
```

**Limitation:** TF-IDF only matches words, not meanings. A query with synonyms that do not appear in the documents (e.g. "holidays" instead of "vacation") returns no results. Word embeddings or sentence transformers would solve this in a future version.
