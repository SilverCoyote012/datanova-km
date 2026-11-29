"""
DataNova Solutions - Recommendations from the command line.

Usage (from the repository root):
    python scripts/run_recommender.py
    python scripts/run_recommender.py --doc-id 13
    python scripts/run_recommender.py --doc-id 13 --top 5
    python scripts/run_recommender.py --history "vpn" "password"
    python scripts/run_recommender.py --history "vpn" "password" --viewed 13 40
    python scripts/run_recommender.py --viewed 3 4

--history takes the queries (oldest first) and --viewed the ids of the documents
already opened. With neither of them you get the "cold start" recommendations.
"""

import argparse
import sys
from pathlib import Path

# Make "import km" work when the script is run from the repository root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from km.data import get_document                                    # noqa: E402
from km.recommender import recommend_from_history, similar_documents  # noqa: E402


def show_results(title, results):
    """Print a list of recommendations with their reasons."""
    print(f"\n{title}")
    if not results:
        print("  No recommendations.")
        return
    for position, result in enumerate(results, start=1):
        print(f"  {position}. [{result['score']:.3f}] {result['title']} "
              f"(#{result['id']}, {result['category']}, {result['doc_type']})")
        print(f"     Reason: {result['reason']}")


def main():
    parser = argparse.ArgumentParser(description="Recommend DataNova documents")
    parser.add_argument("--doc-id", type=int, default=None,
                        help="Show documents similar to this document id")
    parser.add_argument("--history", nargs="+", default=None,
                        help='Recent queries, oldest first, e.g. --history "vpn" "password"')
    parser.add_argument("--viewed", nargs="+", type=int, default=None,
                        help="Ids of the documents already viewed, e.g. --viewed 13 40")
    parser.add_argument("--top", type=int, default=None, help="Number of recommendations")
    args = parser.parse_args()

    if args.doc_id is not None:
        top = args.top or 3
        title = get_document(args.doc_id)["title"]
        show_results(f"Documents similar to #{args.doc_id} '{title}':",
                     similar_documents(args.doc_id, top))
        return

    if args.history or args.viewed:
        top = args.top or 5
        show_results(f"Recommended for you (queries: {args.history or []}, "
                     f"viewed: {args.viewed or []}):",
                     recommend_from_history(args.history or [], args.viewed or [], top))
        return

    # No arguments: show one example of each kind
    top = args.top
    show_results("Documents similar to #13 'Password Policy':", similar_documents(13, top or 3))
    show_results("Recommended after searching 'vpn' and 'password':",
                 recommend_from_history(["vpn", "password"], [], top or 5))
    show_results("Recommended for a new employee who viewed #3 and #4:",
                 recommend_from_history([], [3, 4], top or 5))
    show_results("Cold start (no history):", recommend_from_history([], [], top or 5))


if __name__ == "__main__":
    main()
