"""
DataNova Solutions - Knowledge Management System (Streamlit app).

One single interface that integrates the four AI components of the project:
    * Automatic classification  (km.classifier   - Person 1)
    * Semantic search            (km.search       - Person 2)
    * Recommendations            (km.recommender  - Person 2)
    * Chatbot (RAG)              (km.chatbot      - Person 3)
    * Knowledge graph            (km.graph        - Person 4)

The app only calls the public functions of the integration contract
(section 3.3); it does not reimplement any component.

Run locally from the repository root:
    streamlit run app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from km.data import CATEGORIES, CONCEPTS, DOC_TYPES, get_document, load_documents

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "evaluation" / "results"
ARCHITECTURE_IMAGE = ROOT / "docs" / "architecture.png"
REPO_URL = "https://github.com/SilverCoyote012/datanova-km"

SEARCH_METHODS = {
    "Hybrid (embeddings + TF-IDF)": "hybrid",
    "Embeddings (meaning)": "embedding",
    "TF-IDF (keywords, Phase I)": "tfidf",
}

st.set_page_config(page_title="DataNova Knowledge Hub", page_icon="📚", layout="wide")


# ---------------------------------------------------------------------------
# Shared state (integration contract, section 3.4)
# ---------------------------------------------------------------------------

def init_state():
    """Create the session variables shared by every page."""
    st.session_state.setdefault("query_history", [])   # list[str]  searches + chatbot questions
    st.session_state.setdefault("viewed_ids", [])      # list[int]  documents the user opened
    st.session_state.setdefault("chat_history", [])    # list[dict] chatbot conversation
    st.session_state.setdefault("open_doc", None)      # id of the document open in the Search page


def add_query(query):
    """Record a query (Search or Chatbot) in the shared history."""
    query = query.strip()
    if query:
        st.session_state["query_history"].append(query)


def mark_viewed(doc_id):
    """Record that the user opened a document (newest last, no repeats)."""
    doc_id = int(doc_id)
    viewed = st.session_state["viewed_ids"]
    if doc_id in viewed:
        viewed.remove(doc_id)
    viewed.append(doc_id)


# ---------------------------------------------------------------------------
# Cached resources (models, embeddings and graph are loaded only once)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the documents...")
def cached_documents():
    return load_documents()


@st.cache_resource(show_spinner="Loading the language model (first time only)...")
def warm_up_models():
    """Load the embedding model and the document embeddings once per server."""
    from km.embeddings import get_document_embeddings, get_model
    get_model()
    get_document_embeddings()
    return True


@st.cache_resource(show_spinner="Training the classifier...")
def cached_classifier():
    from km.classifier import get_classifier
    return get_classifier()


@st.cache_resource(show_spinner="Building the knowledge graph...")
def cached_graph(include_similarity, threshold):
    from km.graph import build_graph
    return build_graph(include_similarity=include_similarity, similarity_threshold=threshold)


@st.cache_data
def load_result(name):
    """Read a JSON of evaluation/results/ (None if it has not been generated yet)."""
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def safe_call(function, *args, **kwargs):
    """Call a component and show a friendly message instead of a crash."""
    try:
        return function(*args, **kwargs)
    except Exception as error:  # noqa: BLE001 - the app must never break for the user
        st.error(f"This component is not available right now: {error}")
        return None


# ---------------------------------------------------------------------------
# Small UI helpers
# ---------------------------------------------------------------------------

def result_line(result):
    """One-line summary of a document result."""
    return (f"**{result['title']}** · {result['category']} · {result['doc_type']} · "
            f"score {result['score']:.2f}")


def show_recommendations(results, key_prefix, empty_text="No recommendations yet."):
    """List document results with a reason and an Open button."""
    if not results:
        st.caption(empty_text)
        return
    for result in results:
        with st.container(border=True):
            st.markdown(f"**{result['title']}**  \n{result['category']} · {result['doc_type']}")
            if result.get("reason"):
                st.caption(result["reason"])
            if st.button("Open", key=f"{key_prefix}_{result['id']}"):
                open_document(result["id"])


def open_document(doc_id):
    """Open a document in the Search page and record it as viewed."""
    mark_viewed(doc_id)
    st.session_state["open_doc"] = int(doc_id)
    st.session_state["_goto"] = "🔎 Search"   # applied before the menu is drawn
    st.rerun()


def show_document(doc_id):
    """Full text of a document plus its related documents."""
    from km.recommender import similar_documents

    doc = get_document(doc_id)
    st.subheader(doc["title"])
    st.markdown(f"`#{doc['id']}` · **{doc['category']}** · {doc['doc_type']} · "
                f"concept: *{doc['concept']}*")
    st.write(doc["text"])
    st.markdown("##### Related documents")
    related = safe_call(similar_documents, doc_id, top_k=3) or []
    show_recommendations(related, key_prefix=f"rel{doc_id}", empty_text="No related documents.")


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def page_home():
    df = cached_documents()
    st.title("📚 DataNova Knowledge Hub")
    st.markdown(
        "AI-powered knowledge management prototype for **DataNova Solutions**, a mid-sized "
        "software and IT services company. Policies, manuals, procedures, reports and "
        "technical documentation of the five areas are now in **one place**, and you can "
        "find, ask and explore them in natural language."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Documents", len(df))
    col2.metric("Areas", len(CATEGORIES))
    col3.metric("Concepts", sum(len(c) for c in CONCEPTS.values()))
    col4.metric("Document types", len(DOC_TYPES))

    left, right = st.columns([3, 2])
    with left:
        st.markdown("#### What you can do")
        st.markdown(
            "- **Search**: ask in your own words (\"holidays\" finds the *Vacation and Leave Policy*) "
            "and get recommendations based on what you search and open.\n"
            "- **Document library**: browse every document by area and type, and compare the "
            "real area with the one predicted by the classifier.\n"
            "- **Classify a new document**: paste a text and the system tells you which area it "
            "belongs to.\n"
            "- **Chatbot**: ask a question and get an answer built only from DataNova's "
            "documents, with its sources.\n"
            "- **Knowledge graph**: explore how areas, concepts, documents and document types "
            "are connected.\n"
            "- **Evaluation**: see the metrics of every component."
        )
        st.info("Use the menu on the left to move between pages.")
    with right:
        st.markdown("#### Documents per area")
        counts = df.groupby(["category", "doc_type"]).size().unstack(fill_value=0)
        st.bar_chart(counts, horizontal=True)

    if ARCHITECTURE_IMAGE.exists():
        st.markdown("#### System architecture")
        st.image(str(ARCHITECTURE_IMAGE), width="stretch")
    st.caption(f"Source code and documentation: {REPO_URL}")


def page_search():
    from km.recommender import recommend_from_history
    from km.search import search

    st.title("🔎 Search")
    with st.form("search_form"):
        query = st.text_input("What are you looking for?",
                              placeholder="e.g. How many holidays do I get?")
        col1, col2, col3 = st.columns([2, 1, 1])
        method_label = col1.selectbox("Method", list(SEARCH_METHODS))
        top_k = col2.number_input("Results", min_value=1, max_value=10, value=5)
        min_score = col3.slider("Minimum score", 0.0, 0.8, 0.25, 0.05)
        submitted = st.form_submit_button("Search", type="primary")

    if submitted and query.strip():
        add_query(query)
        st.session_state["last_search"] = {
            "query": query.strip(),
            "results": safe_call(search, query.strip(), top_k=int(top_k),
                                 method=SEARCH_METHODS[method_label], min_score=min_score),
        }
        st.session_state["open_doc"] = None

    main, side = st.columns([3, 2])
    with main:
        last = st.session_state.get("last_search")
        if st.session_state["open_doc"] is not None:
            if st.button("← Back to results"):
                st.session_state["open_doc"] = None
                st.rerun()
            show_document(st.session_state["open_doc"])
        elif last:
            results = last["results"] or []
            st.markdown(f"Results for **\"{last['query']}\"**")
            if not results:
                st.warning("No document is relevant enough. Try other words or lower the "
                           "minimum score.")
            for result in results:
                with st.container(border=True):
                    st.markdown(result_line(result))
                    st.caption(result["text"][:180] + ("..." if len(result["text"]) > 180 else ""))
                    if st.button("Open document", key=f"open_{result['id']}"):
                        open_document(result["id"])
        else:
            st.caption("Type a question above. Every search and every document you open "
                       "improves the recommendations on the right.")

    with side:
        st.markdown("#### ⭐ Recommended for you")
        recommendations = safe_call(
            recommend_from_history,
            st.session_state["query_history"][-10:],
            st.session_state["viewed_ids"],
            top_k=5,
        ) or []
        show_recommendations(recommendations, key_prefix="rec")
        if st.session_state["query_history"]:
            st.caption("Recent searches: " + ", ".join(
                f"'{q}'" for q in st.session_state["query_history"][-5:]))


def page_library():
    from km.classifier import classify_text

    st.title("🗂️ Document library")
    df = cached_documents()
    col1, col2, col3 = st.columns(3)
    areas = col1.multiselect("Area", CATEGORIES)
    types = col2.multiselect("Document type", DOC_TYPES)
    text_filter = col3.text_input("Title contains")

    view = df
    if areas:
        view = view[view["category"].isin(areas)]
    if types:
        view = view[view["doc_type"].isin(types)]
    if text_filter:
        view = view[view["title"].str.contains(text_filter, case=False)]

    st.caption(f"{len(view)} of {len(df)} documents")
    st.dataframe(view[["id", "title", "category", "doc_type", "concept"]],
                 hide_index=True, width="stretch")

    if view.empty:
        return
    options = {f"#{row.id} {row.title}": int(row.id) for row in view.itertuples()}
    choice = st.selectbox("Open a document", list(options))
    doc_id = options[choice]
    if st.session_state.get("library_doc") != doc_id:   # count each opening once
        st.session_state["library_doc"] = doc_id
        mark_viewed(doc_id)

    left, right = st.columns([3, 2])
    with left:
        show_document(doc_id)
    with right:
        st.markdown("##### Classifier check")
        cached_classifier()
        doc = get_document(doc_id)
        prediction = safe_call(classify_text, doc["text"])
        if prediction:
            correct = prediction["category"] == doc["category"]
            st.markdown(f"Actual area: **{doc['category']}**  \n"
                        f"Predicted area: **{prediction['category']}** "
                        f"({prediction['confidence']:.0%}) {'✅' if correct else '❌'}")
            st.caption("The final model was trained with all the documents, so this is a "
                       "check on known data; the real accuracy is on the Evaluation page.")
            st.bar_chart(pd.Series(prediction["probabilities"], name="probability"),
                         horizontal=True)


def page_classify():
    from km.classifier import classify_text

    st.title("🏷️ Classify a new document")
    st.markdown("Paste the text of a new document and the system suggests the area of "
                "DataNova it belongs to.")
    examples = {
        "(write your own)": "",
        "Security": "The security team found a virus on a laptop and isolated it from the network.",
        "Finance": "Employees must attach the hotel receipt to claim the cost of a business trip.",
        "HR": "New employees receive a welcome kit and meet their mentor during the first week.",
    }
    example = st.selectbox("Example", list(examples))
    text = st.text_area("Document text", value=examples[example], height=150)
    if st.button("Classify", type="primary"):
        if not text.strip():
            st.warning("Write or paste a text first.")
            return
        cached_classifier()
        result = safe_call(classify_text, text)
        if result:
            col1, col2 = st.columns(2)
            col1.metric("Predicted area", result["category"])
            col2.metric("Confidence", f"{result['confidence']:.0%}")
            st.bar_chart(pd.Series(result["probabilities"], name="probability"), horizontal=True)
            st.caption(f"Model: {result['model']}")
            if result["confidence"] < 0.5:
                st.info("Low confidence: the text could belong to more than one area. "
                        "A person should confirm the category.")


def page_chatbot():
    from km.chatbot import answer

    st.title("💬 Chatbot")
    st.caption("Answers come only from DataNova's documents, and every answer shows its sources.")
    if st.button("Clear conversation"):
        st.session_state["chat_history"] = []
        st.session_state.pop("chat_sources", None)
        st.rerun()

    sources_by_turn = st.session_state.setdefault("chat_sources", {})
    for index, message in enumerate(st.session_state["chat_history"]):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and sources_by_turn.get(index):
                st.caption("Sources: " + " · ".join(
                    f"{s['title']} (#{s['id']}, {s['score']:.2f})" for s in sources_by_turn[index]))

    question = st.chat_input("Ask about policies, procedures, systems...")
    if question:
        history_before = list(st.session_state["chat_history"])
        add_query(question)
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.spinner("Searching the documents..."):
            reply = safe_call(answer, question, chat_history=history_before, top_k=3)
        if reply is None:
            reply = {"answer": "Sorry, the chatbot is not available right now.",
                     "sources": [], "mode": "no_answer"}
        st.session_state["chat_history"].append({"role": "assistant", "content": reply["answer"]})
        sources_by_turn[len(st.session_state["chat_history"]) - 1] = reply["sources"]
        st.rerun()

    if not st.session_state["chat_history"]:
        st.info("Try: *How many vacation days do new employees get?* and then "
                "*and how many days in advance?*")


def page_graph():
    from km.graph import graph_stats, graph_to_html

    st.title("🕸️ Knowledge graph")
    st.markdown("Expanded Phase I ontology: DataNova → areas → concepts → documents → "
                "document types, plus cross-area relations between concepts and semantic "
                "similarity between documents (dashed blue lines). Hover a node or an edge "
                "to see details; drag to move, scroll to zoom.")

    df = cached_documents()
    col1, col2, col3 = st.columns([2, 1, 1])
    areas = col1.multiselect("Show only these areas", CATEGORIES)
    show_similarity = col2.toggle("Similarity edges", value=True)
    threshold = col3.slider("Similarity threshold", 0.35, 0.75, 0.50, 0.05,
                            disabled=not show_similarity)
    options = {"(none)": None}
    options.update({f"#{row.id} {row.title}": int(row.id) for row in df.itertuples()})
    highlight = st.selectbox("Highlight a document and its neighbors", list(options))

    G = safe_call(cached_graph, show_similarity, round(threshold, 2))
    if G is None:
        return
    highlight_ids = [options[highlight]] if options[highlight] else None
    html = graph_to_html(G, highlight_ids=highlight_ids, areas=areas or None)
    if hasattr(st, "iframe"):          # newer Streamlit versions
        st.iframe(html, height=700)
    else:
        components.html(html, height=700, scrolling=False)

    st.markdown(
        "**Legend:** ★ company · ◆ area · ● concept (large) / document (small, `#id`) · "
        "■ document type · colors: HR yellow, Software Development blue, IT Security red, "
        "Customer Support green, Finance orange, document types purple."
    )

    stats = graph_stats(G)
    st.markdown("#### Graph statistics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", stats["nodes"])
    col2.metric("Edges", stats["edges"])
    col3.metric("Similarity edges", stats["similarity"]["edges"])
    col4.metric("Cross-area similarity", stats["similarity"]["cross_area_edges"])
    left, right = st.columns(2)
    left.dataframe(pd.DataFrame(stats["edges_by_relation"].items(), columns=["relation", "edges"])
                   .sort_values("edges", ascending=False), hide_index=True,
                   width="stretch")
    right.dataframe(pd.DataFrame(stats["most_connected_documents"]), hide_index=True,
                    width="stretch")


def _metric_table(rows, columns):
    return pd.DataFrame(rows, columns=columns)


def page_evaluation():
    st.title("📊 Evaluation")
    st.caption("Every number on this page is read from the JSON files that the evaluation "
               "scripts write in evaluation/results/.")

    tabs = st.tabs(["Classification", "Search", "Recommendations", "Chatbot",
                    "Knowledge graph", "Usability"])

    with tabs[0]:
        data = load_result("classification_metrics.json")
        if not data:
            st.info("Not available yet. Run `python evaluation/evaluate_classification.py`.")
        else:
            st.markdown(f"{data['dataset']['documents']} documents · {data['evaluation']} · "
                        f"final model: **{data['best_model_description']}**")
            rows = []
            phase1 = data.get("phase1_reference")
            if phase1:
                rows.append([f"{phase1['model']} - Phase I, {phase1['documents']} docs",
                             *[phase1["cv"][m]["mean"] for m in
                               ("accuracy", "precision_macro", "recall_macro", "f1_macro")]])
            for name, model in data["models"].items():
                if model.get("status") == "ok":
                    rows.append([model["description"],
                                 *[model["cv"][m]["mean"] for m in
                                   ("accuracy", "precision_macro", "recall_macro", "f1_macro")]])
            st.dataframe(_metric_table(rows, ["model", "accuracy", "precision (macro)",
                                              "recall (macro)", "F1 (macro)"]),
                         hide_index=True, width="stretch")
            for figure in data.get("figures", []):
                if (RESULTS_DIR / figure).exists():
                    st.image(str(RESULTS_DIR / figure))

    with tabs[1]:
        data = load_result("retrieval_metrics.json")
        if not data:
            st.info("Not available yet. Run `python evaluation/evaluate_retrieval.py`.")
        else:
            key = f"methods_with_min_score_{data['default_min_score']}"
            methods = data.get(key, data["methods_ranking_only"])
            rows = [[name, m["precision_at_3"], m["recall_at_3"], m["mrr"], m["hit_at_1"]]
                    for name, m in methods.items()]
            st.markdown(f"{data['counts']['queries']} labeled queries · minimum score "
                        f"{data['default_min_score']} · hybrid weight "
                        f"{data['hybrid_embedding_weight_in_use']}")
            st.dataframe(_metric_table(rows, ["method", "Precision@3", "Recall@3", "MRR", "Hit@1"]),
                         hide_index=True, width="stretch")
            if data.get("note"):
                st.caption(data["note"])
            if (RESULTS_DIR / "retrieval_metrics.png").exists():
                st.image(str(RESULTS_DIR / "retrieval_metrics.png"))

    with tabs[2]:
        data = load_result("recommendation_metrics.json")
        if not data:
            st.info("Not available yet. Run `python evaluation/evaluate_retrieval.py`.")
        else:
            sim = data["similar_documents"]
            hist = data["recommend_from_history"]
            st.markdown("**Similar documents** (content-based)")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Top-3 same area", f"{sim['top3_same_category']:.0%}",
                        help=f"Random baseline: {sim['random_baseline_same_category']:.0%}")
            col2.metric("Top-3 same concept", f"{sim['top3_same_concept']:.0%}",
                        help=f"Random baseline: {sim['random_baseline_same_concept']:.0%}")
            col3.metric("Coverage", f"{sim['coverage']:.0%}")
            col4.metric("Diversity", f"{sim['diversity']:.2f}")
            st.markdown("**From history** (context-based)")
            col1, col2, col3 = st.columns(3)
            col1.metric("Simulated sessions", hist["sessions"])
            col2.metric("Precision@5", f"{hist['mean_precision_at_5']:.2f}")
            col3.metric("Recall@5", f"{hist['mean_recall_at_5']:.2f}")
            human = data.get("human_judgment", {})
            if human.get("status") == "rated":
                st.metric("Human rating (1-5)", f"{human['mean_rating']:.2f}",
                          help=f"{human['n_ratings']} ratings by the team")

    with tabs[3]:
        data = load_result("chatbot_metrics.json")
        if not data:
            st.info("Not available yet. Run `python evaluation/evaluate_chatbot.py`.")
        else:
            m = data["metrics"]
            st.markdown(f"{data['counts']['questions']} questions "
                        f"({data['counts']['out_of_scope']} out of scope) · mode: "
                        f"{data['mode_evaluated']}")
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Source hit rate", f"{m['source_hit_rate']:.0%}")
            col2.metric("Keyword accuracy", f"{m['answer_keyword_accuracy']:.0%}")
            col3.metric("Out-of-scope rejected", f"{m['out_of_scope_rejection_rate']:.0%}")
            col4.metric("Mean time", f"{m['mean_seconds']:.2f} s")
            if data.get("note"):
                st.caption(data["note"])
            if (RESULTS_DIR / "chatbot_metrics.png").exists():
                st.image(str(RESULTS_DIR / "chatbot_metrics.png"))

    with tabs[4]:
        data = load_result("graph_metrics.json")
        if not data:
            st.info("Not available yet. Run `python scripts/build_graph.py`.")
        else:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Nodes", data["nodes"])
            col2.metric("Edges", data["edges"])
            col3.metric("Similarity edges", data["similarity"]["edges"])
            col4.metric("Connected components", data["connected_components"])
            st.dataframe(pd.DataFrame(data["nodes_by_type"].items(), columns=["node type", "count"]),
                         hide_index=True)

    with tabs[5]:
        data = load_result("usability_metrics.json")
        if data:
            st.json(data)
        else:
            st.info("The SUS test with real users has not been applied. Below is a simulated "
                    "persona-based walkthrough (estimates, not real users).")
            sim = load_result("usability_persona_metrics.json")
            if sim:
                col1, col2 = st.columns(2)
                col1.metric("Estimated SUS (5 personas)", f"{sim['sus_estimate']['mean']:.1f} / 100")
                col2.metric("Estimated task success", f"{sim['overall_task_success_estimate']:.0%}")
                st.dataframe(pd.DataFrame(sim["sus_estimate"]["per_persona"].items(),
                                          columns=["persona", "SUS estimate"]), hide_index=True)
                st.caption("Method and problems found: evaluation/usability/persona_walkthrough.md")


# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------

PAGES = {
    "🏠 Home": page_home,
    "🔎 Search": page_search,
    "🗂️ Document library": page_library,
    "🏷️ Classify a new document": page_classify,
    "💬 Chatbot": page_chatbot,
    "🕸️ Knowledge graph": page_graph,
    "📊 Evaluation": page_evaluation,
}


def main():
    init_state()
    if "_goto" in st.session_state:
        st.session_state["page"] = st.session_state.pop("_goto")
    with st.sidebar:
        st.markdown("## DataNova Knowledge Hub")
        page = st.radio("Go to", list(PAGES), label_visibility="collapsed", key="page")
        st.divider()
        counters = st.empty()   # filled after the page runs, so the numbers are current
        if st.button("Reset my session"):
            for key in ("query_history", "viewed_ids", "chat_history", "chat_sources",
                        "open_doc", "last_search", "library_doc"):
                st.session_state.pop(key, None)
            st.rerun()
        st.caption("Universidad Tecmilenio · Knowledge Management Systems and Technologies")

    if page in ("🔎 Search", "💬 Chatbot"):
        # The search, recommender and chatbot share one embedding model
        try:
            warm_up_models()
        except Exception as error:  # noqa: BLE001
            st.warning(f"The embedding model could not be loaded ({error}). "
                       "Use the TF-IDF search method meanwhile.")
    PAGES[page]()
    counters.caption(f"Searches this session: {len(st.session_state['query_history'])}  \n"
                     f"Documents opened: {len(st.session_state['viewed_ids'])}")


main()
