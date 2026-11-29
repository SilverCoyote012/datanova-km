"""
DataNova Solutions - Evaluation of search and recommendations (Person 2).

What it measures
----------------
1. SEARCH (data/eval_queries.csv, labels written by a human):
   Precision@3, Recall@3, MRR and Hit@1 for tfidf, embedding and hybrid.
   Also: a sweep of the hybrid weight and an analysis of the minimum score
   (what the threshold does to answerable queries and to queries with no answer).
2. RECOMMENDATIONS:
   - similar_documents over all the documents: % of top-3 from the same category
     and from the same concept, coverage and diversity.
   - recommend_from_history over the simulated sessions (data/eval_sessions.csv):
     Precision@5 and Recall@5 against the expected documents.
   - Human judgment: a rating sheet is generated for the team to fill in.

Every number is computed here; nothing is typed by hand.

Usage (from the repository root):
    python evaluation/evaluate_retrieval.py

Outputs (evaluation/results/):
    retrieval_metrics.json, retrieval_metrics.png, recommendation_metrics.json
and evaluation/human_rating_sheet.csv (only created if it does not exist).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Make "import km" work when the script is run from the repository root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from km.data import load_documents                                   # noqa: E402
from km.embeddings import MODEL_NAME, get_document_embeddings        # noqa: E402
from km.recommender import recommend_from_history, similar_documents  # noqa: E402
from km.search import EMBEDDING_WEIGHT, METHODS, score_all, search    # noqa: E402

QUERIES_PATH = ROOT / "data" / "eval_queries.csv"
SESSIONS_PATH = ROOT / "data" / "eval_sessions.csv"
RESULTS_DIR = ROOT / "evaluation" / "results"
RATING_SHEET_PATH = ROOT / "evaluation" / "human_rating_sheet.csv"

K = 3                                   # cut-off for Precision@K and Recall@K of the search
DEFAULT_MIN_SCORE = 0.25                # default of km.search.search
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 13)]      # 0.05 ... 0.60
WEIGHTS = [round(0.1 * i, 1) for i in range(0, 11)]          # embedding weight 0.0 ... 1.0
RATERS = ["rater_1", "rater_2", "rater_3", "rater_4"]


# ---------------------------------------------------------------------------
# Loading the labeled data
# ---------------------------------------------------------------------------

def parse_ids(value):
    """'4;2' -> [4, 2]. An empty cell means no ids."""
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [int(item) for item in str(value).split(";")]


def load_queries():
    """Return a list of (query, set of relevant ids). The set is empty for no-answer queries."""
    df = pd.read_csv(QUERIES_PATH, dtype=str)
    return [(row["query"], set(parse_ids(row["relevant_ids"]))) for _, row in df.iterrows()]


def load_sessions():
    """Return the simulated sessions as a list of dicts."""
    df = pd.read_csv(SESSIONS_PATH, dtype=str)
    return [{
        "session": row["session"],
        "query_history": row["query_history"].split("|"),
        "viewed_ids": parse_ids(row["viewed_ids"]),
        "expected_ids": parse_ids(row["expected_ids"]),
    } for _, row in df.iterrows()]


# ---------------------------------------------------------------------------
# Ranking and metrics
# ---------------------------------------------------------------------------

def ranked_ids(scores, doc_ids, min_score=0.0):
    """Document ids sorted like km.search.search does (score desc, then id).

    Documents with score 0 are never listed (no similarity at all).
    """
    order = sorted(range(len(doc_ids)), key=lambda i: (-scores[i], doc_ids[i]))
    return [doc_ids[i] for i in order if scores[i] > 0 and scores[i] >= min_score]


def query_metrics(ranked, relevant, k=K):
    """Precision@k, Recall@k, reciprocal rank and Hit@1 of one query."""
    hits = len(set(ranked[:k]) & relevant)
    reciprocal_rank = 0.0
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / position
            break
    return {
        "precision": hits / k,
        "recall": hits / len(relevant),
        "rr": reciprocal_rank,
        "hit1": 1.0 if ranked and ranked[0] in relevant else 0.0,
    }


def average(rows):
    """Mean of each metric over a list of per-query metric dicts."""
    return {
        "precision_at_3": float(np.mean([r["precision"] for r in rows])),
        "recall_at_3": float(np.mean([r["recall"] for r in rows])),
        "mrr": float(np.mean([r["rr"] for r in rows])),
        "hit_at_1": float(np.mean([r["hit1"] for r in rows])),
    }


# ---------------------------------------------------------------------------
# 1. Search evaluation
# ---------------------------------------------------------------------------

def evaluate_search(doc_ids, queries):
    """Compare the search methods, the hybrid weight and the minimum score."""
    answerable = [(q, rel) for q, rel in queries if rel]
    unanswerable = [q for q, rel in queries if not rel]

    # Scores of every document for every query, computed once
    scores = {(q, m): score_all(q, m) for q, _ in queries for m in METHODS}
    check_against_search(queries, doc_ids, scores)

    # (a) Ranking quality of each method (no threshold)
    methods = {}
    per_query = []
    for method in METHODS:
        rows = [query_metrics(ranked_ids(scores[(q, method)], doc_ids), rel) for q, rel in answerable]
        methods[method] = average(rows)
    for q, rel in answerable:
        entry = {"query": q, "relevant_ids": sorted(rel)}
        for method in METHODS:
            ranked = ranked_ids(scores[(q, method)], doc_ids)
            entry[method] = {"top3": ranked[:3],
                             "first_relevant_rank": next((p for p, d in enumerate(ranked, 1) if d in rel), None)}
        per_query.append(entry)

    # (b) Hybrid weight sweep (0.0 = only TF-IDF, 1.0 = only embeddings)
    sweep = []
    for weight in WEIGHTS:
        rows = []
        for q, rel in answerable:
            mixed = weight * scores[(q, "embedding")] + (1 - weight) * scores[(q, "tfidf")]
            rows.append(query_metrics(ranked_ids(mixed, doc_ids), rel))
        sweep.append({"embedding_weight": weight, **average(rows)})

    # (c) Minimum score: what it does to answerable and to no-answer queries
    threshold_analysis = {}
    for method in METHODS:
        table = []
        for threshold in THRESHOLDS:
            rows = [query_metrics(ranked_ids(scores[(q, method)], doc_ids, threshold), rel)
                    for q, rel in answerable]
            empty_answerable = sum(1 for q, _ in answerable
                                   if not ranked_ids(scores[(q, method)], doc_ids, threshold))
            rejected = sum(1 for q in unanswerable
                           if not ranked_ids(scores[(q, method)], doc_ids, threshold))
            table.append({
                "min_score": threshold,
                **average(rows),
                "answerable_queries_with_no_results": empty_answerable / len(answerable),
                "no_answer_queries_rejected": rejected / len(unanswerable) if unanswerable else None,
            })
        threshold_analysis[method] = table

    # (d) The default configuration as users get it from search()
    default_rows = {m: average([query_metrics(ranked_ids(scores[(q, m)], doc_ids, DEFAULT_MIN_SCORE), rel)
                                for q, rel in answerable]) for m in METHODS}

    return {
        "methods_ranking_only": methods,
        f"methods_with_min_score_{DEFAULT_MIN_SCORE}": default_rows,
        "hybrid_weight_sweep": sweep,
        "threshold_analysis": threshold_analysis,
        "per_query": per_query,
        "counts": {"queries": len(queries), "answerable": len(answerable), "no_answer": len(unanswerable)},
    }


def check_against_search(queries, doc_ids, scores):
    """Make sure this script ranks exactly like km.search.search (same top-3 at the default min_score)."""
    for q, _ in queries:
        for method in METHODS:
            expected = ranked_ids(scores[(q, method)], doc_ids, DEFAULT_MIN_SCORE)[:3]
            real = [r["id"] for r in search(q, top_k=3, method=method, min_score=DEFAULT_MIN_SCORE)]
            if expected != real:
                raise RuntimeError(f"Evaluation and search() disagree for '{q}' ({method}): {expected} vs {real}")


# ---------------------------------------------------------------------------
# 2. Recommendation evaluation
# ---------------------------------------------------------------------------

def evaluate_similar_documents(df):
    """Quality proxies of similar_documents over every document of the catalog."""
    vectors = get_document_embeddings()
    position = {int(doc_id): i for i, doc_id in enumerate(df["id"])}
    same_category = same_concept = total = 0
    seen, pairwise = set(), []
    baseline_category, baseline_concept = [], []

    for _, row in df.iterrows():
        recs = similar_documents(int(row["id"]), top_k=3)
        for rec in recs:
            same_category += rec["category"] == row["category"]
            same_concept += rec["concept"] == row["concept"]
            total += 1
            seen.add(rec["id"])
        idx = [position[rec["id"]] for rec in recs]
        sims = [float(vectors[a] @ vectors[b]) for n, a in enumerate(idx) for b in idx[n + 1:]]
        pairwise.append(np.mean(sims))
        # Chance level: share of the OTHER documents that have the same category / concept
        baseline_category.append(((df["category"] == row["category"]).sum() - 1) / (len(df) - 1))
        baseline_concept.append(((df["concept"] == row["concept"]).sum() - 1) / (len(df) - 1))

    return {
        "documents_evaluated": len(df),
        "top3_same_category": same_category / total,
        "top3_same_concept": same_concept / total,
        "random_baseline_same_category": float(np.mean(baseline_category)),
        "random_baseline_same_concept": float(np.mean(baseline_concept)),
        "coverage": len(seen) / len(df),
        "diversity": 1 - float(np.mean(pairwise)),
        "note": ("Same category / same concept is only a proxy: a good recommendation can come "
                 "from another area (e.g. the FAQ for the Password Policy)."),
    }


def evaluate_sessions(sessions):
    """Precision@5 and Recall@5 of recommend_from_history on the simulated sessions."""
    rows, details, leaks = [], [], 0
    for s in sessions:
        recs = recommend_from_history(s["query_history"], s["viewed_ids"], top_k=5)
        ids = [r["id"] for r in recs]
        hits = len(set(ids) & set(s["expected_ids"]))
        leaks += len(set(ids) & set(s["viewed_ids"]))
        rows.append({"precision": hits / 5, "recall": hits / len(s["expected_ids"])})
        details.append({**s, "recommended_ids": ids,
                        "recommended_titles": [r["title"] for r in recs],
                        "reasons": [r["reason"] for r in recs],
                        "hits": sorted(set(ids) & set(s["expected_ids"])),
                        "precision_at_5": hits / 5,
                        "recall_at_5": hits / len(s["expected_ids"])})
    return {
        "sessions": len(sessions),
        "mean_precision_at_5": float(np.mean([r["precision"] for r in rows])),
        "mean_recall_at_5": float(np.mean([r["recall"] for r in rows])),
        "viewed_documents_recommended": leaks,        # must be 0
        "per_session": details,
    }


def build_rating_items(sessions):
    """The 10 recommendations the team rates. The rule is fixed beforehand (no cherry-picking):
    the top-1 recommendation of each simulated session + the top-1 similar document of
    documents 4 (HR), 13 (IT Security), 25 (Finance) and 38 (Software Development)."""
    items = []
    for s in sessions:
        rec = recommend_from_history(s["query_history"], s["viewed_ids"], top_k=1)[0]
        context = f"Searched: {', '.join(s['query_history'])}; viewed ids: {s['viewed_ids']}"
        items.append((f"session:{s['session']}", context, rec))
    df = load_documents().set_index("id")
    for doc_id in (4, 13, 25, 38):
        rec = similar_documents(doc_id, top_k=1)[0]
        items.append((f"similar:{doc_id}", f"Viewing '{df.loc[doc_id, 'title']}'", rec))
    return items


def human_judgment(sessions):
    """Create the rating sheet once; when the team has filled it in, average the ratings."""
    items = build_rating_items(sessions)
    current = [(name, rec["id"]) for name, _, rec in items]

    if not RATING_SHEET_PATH.exists():
        with open(RATING_SHEET_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["item", "context", "recommended_id", "recommended_title", "reason"] + RATERS)
            for name, context, rec in items:
                writer.writerow([name, context, rec["id"], rec["title"], rec["reason"]] + [""] * len(RATERS))
        return {"status": "TBD", "note": f"Rating sheet created at {RATING_SHEET_PATH.name}. "
                "Each team member rates every recommendation from 1 (irrelevant) to 5 (very relevant)."}

    sheet = pd.read_csv(RATING_SHEET_PATH, dtype=str)
    if list(zip(sheet["item"], sheet["recommended_id"].astype(int))) != current:
        return {"status": "sheet_out_of_date",
                "note": "The recommendations changed after the sheet was created, so the old ratings "
                        "are not used. Delete the sheet to generate a new one."}
    values = []
    for column in RATERS:
        for cell in sheet[column].dropna():
            if str(cell).strip():
                rating = float(cell)
                if not 1 <= rating <= 5:
                    raise ValueError(f"Ratings must be between 1 and 5, found {cell}")
                values.append(rating)
    if not values:
        return {"status": "TBD", "note": "The rating sheet exists but nobody has rated yet."}
    per_rater = {c: float(pd.to_numeric(sheet[c], errors="coerce").mean()) for c in RATERS
                 if pd.to_numeric(sheet[c], errors="coerce").notna().any()}
    return {"status": "rated", "n_ratings": len(values), "mean_rating": float(np.mean(values)),
            "mean_per_rater": per_rater}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def round_floats(obj, digits=4):
    """Round every float inside a nested structure (for readable JSON files)."""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {key: round_floats(value, digits) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [round_floats(value, digits) for value in obj]
    return obj


def save_json(data, path):
    path.write_text(json.dumps(round_floats(data), indent=2, ensure_ascii=False), encoding="utf-8")


def plot_methods(methods, path):
    """Bar chart: the four metrics for the three search methods."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [("precision_at_3", "Precision@3"), ("recall_at_3", "Recall@3"),
               ("mrr", "MRR"), ("hit_at_1", "Hit@1")]
    width = 0.25
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for n, method in enumerate(METHODS):
        values = [methods[method][key] for key, _ in metrics]
        bars = axis.bar(np.arange(len(metrics)) + (n - 1) * width, values, width, label=method)
        axis.bar_label(bars, fmt="%.2f", fontsize=8)
    axis.set_xticks(np.arange(len(metrics)))
    axis.set_xticklabels([label for _, label in metrics])
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("Score")
    axis.set_title("Search quality by method (no minimum score)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def print_table(title, rows, columns):
    """Print a small text table. Each column is a (header, key, format) tuple."""
    print(f"\n{title}")
    print("  " + "".join(f"{header:>20}" for header, _, _ in columns))
    for row in rows:
        cells = [fmt.format(row[key]) if row[key] is not None else "n/a" for _, key, fmt in columns]
        print("  " + "".join(f"{cell:>20}" for cell in cells))


def main():
    parser = argparse.ArgumentParser(description="Evaluate search and recommendations")
    parser.add_argument("--no-plot", action="store_true", help="Do not create the PNG chart")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_documents()
    doc_ids = [int(i) for i in df["id"]]
    queries, sessions = load_queries(), load_sessions()

    # ---- Search
    search_results = evaluate_search(doc_ids, queries)
    search_results = {
        "model": MODEL_NAME, "documents": len(doc_ids),
        "hybrid_embedding_weight_in_use": EMBEDDING_WEIGHT, "default_min_score": DEFAULT_MIN_SCORE,
        "note": ("The hybrid weight and the minimum score are chosen on the same 30 labeled queries "
                 "used to report the metrics, so these numbers are optimistic for new queries."),
        **search_results,
    }
    save_json(search_results, RESULTS_DIR / "retrieval_metrics.json")
    if not args.no_plot:
        plot_methods(search_results["methods_ranking_only"], RESULTS_DIR / "retrieval_metrics.png")

    metric_columns = [("method", "name", "{}"), ("P@3", "precision_at_3", "{:.3f}"),
                      ("R@3", "recall_at_3", "{:.3f}"), ("MRR", "mrr", "{:.3f}"),
                      ("Hit@1", "hit_at_1", "{:.3f}")]
    counts = search_results["counts"]
    print(f"\nSEARCH: {counts['answerable']} answerable queries + {counts['no_answer']} with no answer")
    ranking_rows = [{"name": m, **v} for m, v in search_results["methods_ranking_only"].items()]
    print_table("Ranking quality (no minimum score):", ranking_rows, metric_columns)
    default_key = f"methods_with_min_score_{DEFAULT_MIN_SCORE}"
    default_rows = [{"name": m, **v} for m, v in search_results[default_key].items()]
    print_table(f"With the default min_score = {DEFAULT_MIN_SCORE}:", default_rows, metric_columns)
    sweep_columns = [("emb. weight", "embedding_weight", "{:.1f}"), ("P@3", "precision_at_3", "{:.3f}"),
                     ("R@3", "recall_at_3", "{:.3f}"), ("MRR", "mrr", "{:.3f}"),
                     ("Hit@1", "hit_at_1", "{:.3f}")]
    print_table("Hybrid weight sweep:", search_results["hybrid_weight_sweep"], sweep_columns)
    for method in METHODS:
        threshold_columns = [("min_score", "min_score", "{:.2f}"), ("P@3", "precision_at_3", "{:.3f}"),
                             ("Hit@1", "hit_at_1", "{:.3f}"),
                             ("answerable empty", "answerable_queries_with_no_results", "{:.3f}"),
                             ("no-answer rejected", "no_answer_queries_rejected", "{:.3f}")]
        print_table(f"Minimum score analysis - {method}:", search_results["threshold_analysis"][method],
                    threshold_columns)

    # ---- Recommendations
    recommendation_results = {
        "model": MODEL_NAME,
        "similar_documents": evaluate_similar_documents(df),
        "recommend_from_history": evaluate_sessions(sessions),
        "human_judgment": human_judgment(sessions),
    }
    save_json(recommendation_results, RESULTS_DIR / "recommendation_metrics.json")

    sim = recommendation_results["similar_documents"]
    hist = recommendation_results["recommend_from_history"]
    print("\nRECOMMENDATIONS")
    print(f"  similar_documents over {sim['documents_evaluated']} documents:")
    print(f"    top-3 same category: {sim['top3_same_category']:.3f} (chance: {sim['random_baseline_same_category']:.3f})")
    print(f"    top-3 same concept:  {sim['top3_same_concept']:.3f} (chance: {sim['random_baseline_same_concept']:.3f})")
    print(f"    coverage: {sim['coverage']:.3f}   diversity: {sim['diversity']:.3f}")
    print(f"  recommend_from_history over {hist['sessions']} sessions: "
          f"mean Precision@5 = {hist['mean_precision_at_5']:.3f}, mean Recall@5 = {hist['mean_recall_at_5']:.3f}")
    for s in hist["per_session"]:
        print(f"    {s['session']:<18} P@5 = {s['precision_at_5']:.2f}  R@5 = {s['recall_at_5']:.2f}  "
              f"recommended: {s['recommended_ids']}  expected: {s['expected_ids']}")
    print(f"    viewed documents recommended (must be 0): {hist['viewed_documents_recommended']}")
    print(f"  human judgment: {recommendation_results['human_judgment']['status']}")
    print(f"\nSaved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
