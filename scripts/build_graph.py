"""
DataNova Solutions - Build the knowledge graph from the command line.

It builds the graph (km/graph.py), saves the interactive PyVis page in
docs/knowledge_graph.html, saves the statistics in
evaluation/results/graph_metrics.json and prints them.

Usage (from the repository root):
    python scripts/build_graph.py
    python scripts/build_graph.py --threshold 0.45
    python scripts/build_graph.py --no-similarity
    python scripts/build_graph.py --areas "IT Security" "Customer Support"
    python scripts/build_graph.py --highlight 13
"""

import argparse
import json
import sys
from pathlib import Path

# Make "import km" work when the script is run from the repository root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from km.data import CATEGORIES                                # noqa: E402
from km.graph import build_graph, graph_stats, graph_to_html  # noqa: E402

HTML_PATH = ROOT / "docs" / "knowledge_graph.html"
METRICS_PATH = ROOT / "evaluation" / "results" / "graph_metrics.json"


def print_stats(stats):
    """Print the graph statistics in a readable way."""
    print(f"\nNodes: {stats['nodes']}   Edges: {stats['edges']}   "
          f"Connected components: {stats['connected_components']}   Density: {stats['density']}")
    print("\nNodes by type:")
    for node_type, count in stats["nodes_by_type"].items():
        print(f"  {node_type:<10} {count}")
    print("\nEdges by relation:")
    for relation, count in sorted(stats["edges_by_relation"].items(), key=lambda item: -item[1]):
        print(f"  {relation:<16} {count}")
    similarity = stats["similarity"]
    if similarity["threshold"] is not None:
        print(f"\nSimilarity edges ({similarity['method']}, cosine >= {similarity['threshold']}): "
              f"{similarity['edges']}, of which {similarity['cross_area_edges']} join different areas")
        print(f"Documents with at least one similar document: "
              f"{similarity['documents_with_a_similar_document']}")
    print("\nMost connected documents (degree centrality):")
    for doc in stats["most_connected_documents"]:
        print(f"  #{doc['id']:<3} {doc['title']:<40} {doc['area']:<22} "
              f"degree={doc['degree']}  centrality={doc['degree_centrality']}")


def main():
    parser = argparse.ArgumentParser(description="Build DataNova's knowledge graph")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="minimum cosine similarity for 'similar_to' edges (default 0.5)")
    parser.add_argument("--no-similarity", action="store_true",
                        help="do not add similarity edges between documents")
    parser.add_argument("--areas", nargs="+", choices=CATEGORIES,
                        help="draw only these areas in the HTML page")
    parser.add_argument("--highlight", type=int, nargs="+",
                        help="ids of documents to highlight with their neighbors")
    parser.add_argument("--output", default=str(HTML_PATH), help="path of the HTML page")
    args = parser.parse_args()

    G = build_graph(include_similarity=not args.no_similarity, similarity_threshold=args.threshold)
    stats = graph_stats(G)
    print_stats(stats)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(graph_to_html(G, highlight_ids=args.highlight, areas=args.areas),
                      encoding="utf-8")
    print(f"\nInteractive graph saved to {output}")

    # The metrics are saved only for the default, complete graph
    if not args.areas and not args.highlight:
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"Statistics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
