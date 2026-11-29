"""
DataNova Solutions - Knowledge graph.

This module turns the Phase I ontology into a graph that the user can explore.
Phase I drew DataNova -> 5 areas -> 2 concepts per area -> 10 example documents
-> document type. The final version expands and refines it:

    * all the documents of data/documents.csv (50 instead of 10),
    * the 12 concepts of km.data.CONCEPTS (3 new ones were added by Person 1),
    * new cross-area relations between concepts, each one justified by the
      content of a document (see CONCEPT_RELATIONS and docs/ontology_v2.md),
    * semantic similarity edges between documents ("similar_to"), computed
      with the sentence embeddings of Person 2 (km.embeddings).

Node attribute "type"  : "company", "area", "concept", "document", "doc_type"
Edge attribute "relation":
    has_area      company  -> area
    deals_with    area     -> concept
    described_in  concept  -> document
    is_a          document -> doc_type
    belongs_to    document -> area
    can_generate, requires, generates, funds, depends_on, reduces, ensures,
    feeds, integrates_with   concept -> concept (cross-area, see below)
    similar_to    document -> document (weight = cosine similarity)

Public functions (integration contract, section 3.3):
    build_graph(include_similarity=True, similarity_threshold=0.5) -> networkx graph
    graph_to_html(G, highlight_ids=None, areas=None) -> str (PyVis HTML)
    graph_stats(G) -> dict
"""

from functools import lru_cache

import networkx as nx
import numpy as np

from km.data import CATEGORIES, CONCEPTS, DOC_TYPES, load_documents

COMPANY = "DataNova Solutions"

# Same colors as the Phase I ontology (HR yellow, SD blue, IT red, CS green, Finance orange)
AREA_COLORS = {
    "Human Resources": "#F2C94C",
    "Software Development": "#2F80ED",
    "IT Security": "#EB5757",
    "Customer Support": "#27AE60",
    "Finance": "#F2994A",
}
COMPANY_COLOR = "#4F4F4F"
DOC_TYPE_COLOR = "#9B51E0"
SIMILARITY_COLOR = "#56CCF2"
CROSS_RELATION_COLOR = "#333333"

# Cross-area relations between concepts: (source, relation, target, justifying ids, why).
# The first one comes from Phase I; the others are new and are justified by the
# documents listed (they are explained in docs/ontology_v2.md).
CONCEPT_RELATIONS = [
    ("Incidents & backup", "can_generate", "Tickets & support", [14, 21],
     "A security incident or an outage makes customers open support tickets (Phase I relation)."),
    ("Hiring & onboarding", "requires", "Passwords & access", [17, 35],
     "New staff need accounts and access to systems; access is revoked the day a person leaves."),
    ("Customers", "generates", "Invoicing", [28, 49],
     "Finance invoices the client when a project milestone is delivered."),
    ("Budget & expenses", "funds", "Training & development", [5, 31],
     "The training report asks for a bigger training budget; every employee has 40 hours of courses."),
    ("API & deployment", "depends_on", "Version control", [8, 11],
     "Code is deployed only after it is merged into the main branch."),
    ("Code quality & testing", "ensures", "API & deployment", [36, 38],
     "Automated tests and code reviews must pass in the pipeline before every release."),
    ("Security awareness", "reduces", "Incidents & backup", [15, 39],
     "Phishing training lowered the click rate of the simulated campaign from 30% to 18%."),
    ("Leave & remote work", "feeds", "Budget & expenses", [47, 33],
     "Payroll is calculated with the hours and absences recorded by Human Resources."),
    ("Leave & remote work", "requires", "Passwords & access", [40, 1],
     "People working from home connect through the VPN with a certificate and two-factor authentication."),
    ("Tickets & support", "integrates_with", "API & deployment", [46],
     "The app opens a support ticket automatically through the ticket system API when an error occurs."),
]

STRUCTURAL_RELATIONS = ["has_area", "deals_with", "described_in", "is_a", "belongs_to"]


# ---------------------------------------------------------------------------
# Node ids (short, readable and unique)
# ---------------------------------------------------------------------------

def area_node(area):
    return f"area:{area}"


def concept_node(concept):
    return f"concept:{concept}"


def doc_node(doc_id):
    return f"doc:{int(doc_id)}"


def type_node(doc_type):
    return f"type:{doc_type}"


def _concept_area():
    """Map each concept to the area it belongs to."""
    return {concept: area for area, concepts in CONCEPTS.items() for concept in concepts}


# ---------------------------------------------------------------------------
# Document similarity
# ---------------------------------------------------------------------------

def _tfidf_similarity_matrix(df):
    """Fallback when the embeddings are not available: TF-IDF cosine similarity."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    contents = (df["title"] + ". " + df["text"]).tolist()
    vectors = TfidfVectorizer(stop_words="english").fit_transform(contents)
    return cosine_similarity(vectors), "tfidf"


@lru_cache(maxsize=1)
def document_similarity_matrix():
    """Cosine similarity between every pair of documents.

    Uses the embeddings of Person 2 (km.embeddings). If sentence-transformers is
    not installed and there is no saved embeddings file, it falls back to TF-IDF.

    Returns:
        (matrix, method) where matrix[i][j] follows the order of load_documents().
    """
    df = load_documents()
    try:
        from km.embeddings import get_document_embeddings
        vectors = np.asarray(get_document_embeddings())
        return vectors @ vectors.T, "embedding"
    except Exception:  # missing library or model download failed
        return _tfidf_similarity_matrix(df)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(include_similarity=True, similarity_threshold=0.5):
    """Build the knowledge graph of DataNova.

    Args:
        include_similarity: add "similar_to" edges between documents.
        similarity_threshold: minimum cosine similarity for a "similar_to" edge.

    Returns:
        networkx.DiGraph (a subclass of networkx.Graph). Every node has the
        attributes "type" and "label"; every edge has "relation".
    """
    df = load_documents()
    concept_area = _concept_area()
    G = nx.DiGraph(name="DataNova knowledge graph")

    # Company and areas
    G.add_node(COMPANY, type="company", label=COMPANY)
    for area in CATEGORIES:
        G.add_node(area_node(area), type="area", label=area, area=area)
        G.add_edge(COMPANY, area_node(area), relation="has_area")

    # Concepts of each area
    for area, concepts in CONCEPTS.items():
        for concept in concepts:
            G.add_node(concept_node(concept), type="concept", label=concept, area=area)
            G.add_edge(area_node(area), concept_node(concept), relation="deals_with")

    # Document types
    for doc_type in DOC_TYPES:
        G.add_node(type_node(doc_type), type="doc_type", label=doc_type)

    # Documents
    for _, row in df.iterrows():
        node = doc_node(row["id"])
        G.add_node(node, type="document", label=row["title"], doc_id=int(row["id"]),
                   area=row["category"], concept=row["concept"],
                   doc_type=row["doc_type"], text=row["text"])
        G.add_edge(concept_node(row["concept"]), node, relation="described_in")
        G.add_edge(node, type_node(row["doc_type"]), relation="is_a")
        G.add_edge(node, area_node(row["category"]), relation="belongs_to")

    # Cross-area relations between concepts (Phase I + new ones)
    for source, relation, target, evidence, why in CONCEPT_RELATIONS:
        if source in concept_area and target in concept_area:
            G.add_edge(concept_node(source), concept_node(target), relation=relation,
                       evidence=list(evidence), why=why)

    # Semantic similarity between documents
    if include_similarity:
        matrix, method = document_similarity_matrix()
        ids = df["id"].tolist()
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                score = float(matrix[i][j])
                if score >= similarity_threshold:
                    G.add_edge(doc_node(ids[i]), doc_node(ids[j]), relation="similar_to",
                               weight=round(score, 4), method=method)
        G.graph["similarity_method"] = method
    G.graph["similarity_threshold"] = similarity_threshold if include_similarity else None
    return G


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def graph_stats(G, top_n=5):
    """Summary numbers of the graph (used in the app and in the evaluation).

    Returns a dict with plain Python types: number of nodes and edges, nodes by
    type, edges by relation, most connected documents (degree centrality),
    connected components and how many similarity edges join different areas.
    """
    undirected = G.to_undirected()
    nodes_by_type = {}
    for _, data in G.nodes(data=True):
        nodes_by_type[data.get("type", "unknown")] = nodes_by_type.get(data.get("type", "unknown"), 0) + 1
    edges_by_relation = {}
    for _, _, data in G.edges(data=True):
        relation = data.get("relation", "unknown")
        edges_by_relation[relation] = edges_by_relation.get(relation, 0) + 1

    centrality = nx.degree_centrality(undirected) if len(undirected) > 1 else {}
    documents = [n for n, d in G.nodes(data=True) if d.get("type") == "document"]
    top_documents = sorted(documents, key=lambda n: (-centrality.get(n, 0), G.nodes[n].get("doc_id", 0)))
    most_connected = [{
        "id": G.nodes[n]["doc_id"],
        "title": G.nodes[n]["label"],
        "area": G.nodes[n]["area"],
        "degree": int(undirected.degree(n)),
        "degree_centrality": round(float(centrality.get(n, 0)), 4),
    } for n in top_documents[:top_n]]

    # Similarity edges only: how many documents they connect and across which areas
    similarity_edges = [(u, v, d) for u, v, d in G.edges(data=True) if d.get("relation") == "similar_to"]
    cross_area = sum(1 for u, v, _ in similarity_edges if G.nodes[u]["area"] != G.nodes[v]["area"])
    similarity_graph = nx.Graph()
    similarity_graph.add_nodes_from(documents)
    similarity_graph.add_edges_from((u, v) for u, v, _ in similarity_edges)
    isolated = [n for n in documents if similarity_graph.degree(n) == 0]

    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "nodes_by_type": nodes_by_type,
        "edges_by_relation": edges_by_relation,
        "connected_components": nx.number_connected_components(undirected) if len(undirected) else 0,
        "density": round(float(nx.density(undirected)), 4) if len(undirected) > 1 else 0.0,
        "most_connected_documents": most_connected,
        "similarity": {
            "method": G.graph.get("similarity_method"),
            "threshold": G.graph.get("similarity_threshold"),
            "edges": len(similarity_edges),
            "cross_area_edges": cross_area,
            "documents_with_a_similar_document": len(documents) - len(isolated),
            "components_of_similarity_graph": nx.number_connected_components(similarity_graph) if documents else 0,
        },
    }


# ---------------------------------------------------------------------------
# Visualization (PyVis)
# ---------------------------------------------------------------------------

NODE_SIZES = {"company": 40, "area": 30, "concept": 20, "doc_type": 18, "document": 8}
NODE_FONTS = {"company": 26, "area": 22, "concept": 17, "doc_type": 17, "document": 11}
NODE_SHAPES = {"company": "star", "area": "diamond", "concept": "dot",
               "doc_type": "square", "document": "dot"}


def _node_color(data):
    if data["type"] == "company":
        return COMPANY_COLOR
    if data["type"] == "doc_type":
        return DOC_TYPE_COLOR
    return AREA_COLORS.get(data.get("area"), "#BDBDBD")


def _tooltip(data):
    """Plain-text tooltip (PyVis shows the 'title' attribute on hover)."""
    lines = [data["label"], f"Type: {data['type']}"]
    if data["type"] == "document":
        preview = data["text"] if len(data["text"]) <= 160 else data["text"][:157] + "..."
        lines += [f"Document #{data['doc_id']} ({data['doc_type']})",
                  f"Area: {data['area']}", f"Concept: {data['concept']}", "", preview]
    elif data.get("area"):
        lines.append(f"Area: {data['area']}")
    return "\n".join(lines)


def filter_graph(G, areas=None):
    """Keep only the given areas (their concepts and documents) plus the company and types."""
    if not areas:
        return G
    areas = set(areas)
    keep = [n for n, d in G.nodes(data=True)
            if d["type"] in ("company", "doc_type") or d.get("area") in areas]
    return G.subgraph(keep).copy()


def graph_to_html(G, highlight_ids=None, areas=None, height="680px"):
    """Draw the graph with PyVis and return the HTML page as a string.

    Args:
        G: graph from build_graph().
        highlight_ids: document ids to highlight; they and their neighbors keep
            their colors and everything else is faded.
        areas: show only these areas (None = all).
        height: height of the canvas (CSS).
    """
    from pyvis.network import Network

    H = filter_graph(G, areas)
    undirected = H.to_undirected()

    focus = None
    if highlight_ids:
        focus = set()
        for doc_id in highlight_ids:
            node = doc_node(doc_id)
            if node in H:
                focus.add(node)
                focus.update(undirected.neighbors(node))

    net = Network(height=height, width="100%", directed=True, bgcolor="#FFFFFF",
                  font_color="#222222", cdn_resources="in_line")
    net.barnes_hut(gravity=-6000, central_gravity=0.25, spring_length=110, spring_strength=0.02)

    for node, data in H.nodes(data=True):
        faded = focus is not None and node not in focus
        size = NODE_SIZES[data["type"]]
        if data["type"] == "document":
            size += 2 * undirected.degree(node)   # size by degree
        if focus is not None and node in focus and data["type"] == "document":
            size += 6
        net.add_node(
            node,
            label=data["label"] if data["type"] != "document" else f"#{data['doc_id']}",
            title=_tooltip(data),
            color="#E0E0E0" if faded else _node_color(data),
            shape=NODE_SHAPES[data["type"]],
            size=size,
            borderWidth=3 if (focus is not None and node in focus) else 1,
            font={"size": NODE_FONTS[data["type"]], "color": "#AAAAAA" if faded else "#222222"},
        )

    for source, target, data in H.edges(data=True):
        relation = data["relation"]
        faded = focus is not None and not (source in focus and target in focus)
        if relation == "similar_to":
            color, dashes, width = SIMILARITY_COLOR, True, 1 + 4 * (data["weight"] - 0.4)
            title = f"similar_to (cosine {data['weight']:.2f})"
        elif relation in STRUCTURAL_RELATIONS:
            color, dashes, width, title = "#BDBDBD", False, 1, relation
        else:
            color, dashes, width = CROSS_RELATION_COLOR, False, 2.5
            title = f"{relation}: {data.get('why', '')}"
        net.add_edge(source, target, title=title, color="#EEEEEE" if faded else color,
                     dashes=dashes, width=max(width, 0.5),
                     label=relation if relation not in STRUCTURAL_RELATIONS + ["similar_to"] else "",
                     arrows="" if relation == "similar_to" else "to",
                     font={"size": 13, "align": "middle"})

    return net.generate_html()
