"""
DataNova Solutions - Search from the command line.

Usage (from the repository root):
    python scripts/run_search.py
    python scripts/run_search.py --query "holidays"
    python scripts/run_search.py --query "holidays" --method tfidf
    python scripts/run_search.py --query "suspicious email" --top 5 --min-score 0.3
    python scripts/run_search.py --interactive
"""

import argparse
import sys
from pathlib import Path

# Make "import km" work when the script is run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from km.data import load_documents          # noqa: E402
from km.search import METHODS, search       # noqa: E402

EXAMPLE_QUERIES = [
    "How many vacation days do I get?",
    "holidays",
    "What should I do if I receive a suspicious email?",
    "money for flights",
    "log in problems",
]


def show_results(query, results, method):
    """Print the results of one query."""
    print(f'\nQuery: "{query}"  [method: {method}]')
    if not results:
        print("  No relevant documents found (all scores are below the minimum score).")
        return
    for position, result in enumerate(results, start=1):
        preview = result["text"][:90] + ("..." if len(result["text"]) > 90 else "")
        print(f"  {position}. [{result['score']:.3f}] {result['title']} "
              f"(#{result['id']}, {result['category']}, {result['doc_type']})")
        print(f"     {preview}")


def main():
    parser = argparse.ArgumentParser(description="Search the DataNova documents")
    parser.add_argument("--query", default=None, help="Question in natural language")
    parser.add_argument("--top", type=int, default=3, help="Number of results to show")
    parser.add_argument("--method", default="hybrid", choices=METHODS,
                        help="tfidf, embedding or hybrid (default)")
    parser.add_argument("--min-score", type=float, default=0.25,
                        help="Minimum score for a result to be shown (default 0.25)")
    parser.add_argument("--interactive", action="store_true", help="Type several queries")
    args = parser.parse_args()

    print(f"Documents indexed: {len(load_documents())}")

    if args.interactive:
        print("Type a question (or press Enter to exit).")
        while True:
            query = input("\nSearch> ").strip()
            if not query:
                break
            show_results(query, search(query, args.top, args.method, args.min_score), args.method)
        return

    queries = [args.query] if args.query else EXAMPLE_QUERIES
    for query in queries:
        show_results(query, search(query, args.top, args.method, args.min_score), args.method)


if __name__ == "__main__":
    main()
