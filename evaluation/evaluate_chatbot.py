"""
DataNova Solutions - Evaluation of the chatbot (Person 3).

What it measures (questions and expected answers in data/chatbot_eval.csv,
written by a person before running the chatbot):
    * Source hit rate: the expected document is among the sources of the answer
    * Top-1 source rate: the expected document is the first source
    * Answer accuracy by keywords: the answer contains all the expected keywords
    * False rejection rate: answerable questions that got "no_answer"
    * Out-of-scope rejection rate: questions with no document that got "no_answer"
    * Response time (after loading the model once)
    * Threshold analysis: what other values of MIN_SCORE would do

Every number is computed here; nothing is typed by hand

Usage (from the repository root):
    python evaluation/evaluate_chatbot.py

Outputs (evaluation/results/): chatbot_metrics.json and chatbot_metrics.png
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from km import chatbot                                
from km.chatbot import answer, build_query            
from km.embeddings import MODEL_NAME                  
from km.search import search                          

EVAL_PATH = ROOT / "data" / "chatbot_eval.csv"
RESULTS_DIR = ROOT / "evaluation" / "results"
THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 11)]   


def load_questions():
    """Read the labeled questions. An empty expected_doc_id means out of scope."""
    df = pd.read_csv(EVAL_PATH, dtype=str, keep_default_na=False)
    rows = []
    for _, row in df.iterrows():
        doc_id = row["expected_doc_id"].strip()
        rows.append({
            "question": row["question"].strip(),
            "expected_doc_id": int(doc_id) if doc_id else None,
            "expected_keywords": [k.strip() for k in row["expected_keywords"].split(";") if k.strip()],
            "previous_question": row.get("previous_question", "").strip(),
        })
    return rows


def history_for(row):
    """Chat history for follow-up questions (only the previous user question)."""
    if row["previous_question"]:
        return [{"role": "user", "content": row["previous_question"]}]
    return []


def evaluate_answers(rows):
    """Ask every question to the chatbot and check the answer."""
    answer("How many vacation days do new employees get?")  

    details = []
    for row in rows:
        start = time.perf_counter()
        result = answer(row["question"], chat_history=history_for(row))
        seconds = time.perf_counter() - start

        source_ids = [source["id"] for source in result["sources"]]
        entry = {
            "question": row["question"],
            "previous_question": row["previous_question"] or None,
            "expected_doc_id": row["expected_doc_id"],
            "expected_keywords": row["expected_keywords"],
            "mode": result["mode"],
            "source_ids": source_ids,
            "answer": result["answer"],
            "seconds": seconds,
        }
        if row["expected_doc_id"] is not None:
            text = result["answer"].lower()
            entry["source_hit"] = row["expected_doc_id"] in source_ids
            entry["top1_source_hit"] = bool(source_ids) and source_ids[0] == row["expected_doc_id"]
            entry["keywords_found"] = all(k.lower() in text for k in row["expected_keywords"])
            entry["rejected"] = result["mode"] == "no_answer"
        else:
            entry["rejected"] = result["mode"] == "no_answer"
        details.append(entry)
    return details


def summarize(details):
    """Average the checks of every question."""
    in_scope = [d for d in details if d["expected_doc_id"] is not None]
    out_scope = [d for d in details if d["expected_doc_id"] is None]
    times = [d["seconds"] for d in details]
    return {
        "source_hit_rate": float(np.mean([d["source_hit"] for d in in_scope])),
        "top1_source_rate": float(np.mean([d["top1_source_hit"] for d in in_scope])),
        "answer_keyword_accuracy": float(np.mean([d["keywords_found"] for d in in_scope])),
        "false_rejection_rate": float(np.mean([d["rejected"] for d in in_scope])),
        "out_of_scope_rejection_rate": float(np.mean([d["rejected"] for d in out_scope])) if out_scope else None,
        "mean_seconds": float(np.mean(times)),
        "max_seconds": float(np.max(times)),
    }


def threshold_analysis(rows):
    """What happens with other values of MIN_SCORE (best hybrid score of each question)"""
    best_scores = []
    for row in rows:
        query = build_query(row["question"], history_for(row))
        results = search(query, top_k=1, method="hybrid", min_score=0.0)
        best_scores.append(results[0]["score"] if results else 0.0)

    in_scope = [s for row, s in zip(rows, best_scores) if row["expected_doc_id"] is not None]
    out_scope = [s for row, s in zip(rows, best_scores) if row["expected_doc_id"] is None]
    table = []
    for threshold in THRESHOLDS:
        table.append({
            "min_score": threshold,
            "answerable_rejected": sum(s < threshold for s in in_scope) / len(in_scope),
            "out_of_scope_rejected": (sum(s < threshold for s in out_scope) / len(out_scope)
                                      if out_scope else None),
        })
    return best_scores, table


def round_floats(obj, digits=4):
    """Round every float inside a nested structure (for a readable JSON file)"""
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {key: round_floats(value, digits) for key, value in obj.items()}
    if isinstance(obj, list):
        return [round_floats(value, digits) for value in obj]
    return obj


def plot_metrics(metrics, path):
    """Bar chart of the main rates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Source hit", "Top-1 source", "Keyword accuracy", "Out-of-scope\nrejection"]
    keys = ["source_hit_rate", "top1_source_rate", "answer_keyword_accuracy", "out_of_scope_rejection_rate"]
    values = [metrics[key] or 0.0 for key in keys]
    figure, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(labels, values, color="#2a78d6")
    axis.bar_label(bars, labels=[f"{v:.0%}" for v in values])
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("Rate")
    axis.set_title("Chatbot evaluation (extractive mode)")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_questions()
    n_in = sum(row["expected_doc_id"] is not None for row in rows)
    n_out = len(rows) - n_in
    print(f"Questions: {len(rows)} ({n_in} answerable, {n_out} out of scope)")

    details = evaluate_answers(rows)
    metrics = summarize(details)
    best_scores, table = threshold_analysis(rows)
    for entry, score in zip(details, best_scores):
        entry["best_search_score"] = score

    print("\nPer question:")
    for d in details:
        if d["expected_doc_id"] is not None:
            status = "OK  " if d["source_hit"] and d["keywords_found"] else "MISS"
            print(f"  {status} [{d['mode']:<10}] source {'yes' if d['source_hit'] else 'NO '}  "
                  f"keywords {'yes' if d['keywords_found'] else 'NO '}  {d['question']}")
        else:
            status = "OK  " if d["rejected"] else "MISS"
            print(f"  {status} [{d['mode']:<10}] out of scope                   {d['question']}")

    print(f"\nResults (MIN_SCORE = {chatbot.MIN_SCORE}):")
    print(f"  Source hit rate:             {metrics['source_hit_rate']:.1%}")
    print(f"  Top-1 source rate:           {metrics['top1_source_rate']:.1%}")
    print(f"  Answer accuracy (keywords):  {metrics['answer_keyword_accuracy']:.1%}")
    print(f"  False rejection rate:        {metrics['false_rejection_rate']:.1%}")
    if metrics["out_of_scope_rejection_rate"] is not None:
        print(f"  Out-of-scope rejection rate: {metrics['out_of_scope_rejection_rate']:.1%}")
    print(f"  Response time: mean {metrics['mean_seconds']:.3f} s, max {metrics['max_seconds']:.3f} s")

    print("\nThreshold analysis (share of questions rejected):")
    print("  min_score   answerable   out of scope")
    for row in table:
        out_text = f"{row['out_of_scope_rejected']:.0%}" if row["out_of_scope_rejected"] is not None else "n/a"
        print(f"  {row['min_score']:>9.2f}   {row['answerable_rejected']:>10.0%}   {out_text:>12}")

    results = {
        "model": MODEL_NAME,
        "mode_evaluated": "extractive",
        "min_score": chatbot.MIN_SCORE,
        "counts": {"questions": len(rows), "answerable": n_in, "out_of_scope": n_out,
                   "follow_up": sum(bool(row["previous_question"]) for row in rows)},
        "note": ("Expected documents and keywords were written by a person before running the "
                 "chatbot. The threshold is examined on the same questions, so it is optimistic"),
        "metrics": metrics,
        "threshold_analysis": table,
        "per_question": details,
    }
    path = RESULTS_DIR / "chatbot_metrics.json"
    path.write_text(json.dumps(round_floats(results), indent=2, ensure_ascii=False), encoding="utf-8")
    plot_metrics(metrics, RESULTS_DIR / "chatbot_metrics.png")
    print(f"\nSaved: {path.relative_to(ROOT)} and chatbot_metrics.png")


if __name__ == "__main__":
    main()