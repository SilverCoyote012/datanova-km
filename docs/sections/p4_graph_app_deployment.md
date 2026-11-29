# Knowledge Graph, Integrated Application and Deployment (Person 4)

This section covers three parts of the final prototype: the knowledge graph that expands the Phase I ontology, the Streamlit application that joins all the components in one interface, and its deployment on Streamlit Community Cloud. It also describes the overall architecture of the system.

## 1. Purpose and the Phase I limitations it addresses

In Phase I the ontology of DataNova was a static image with 10 example documents, and the classifier and the search engine were two separate command-line scripts. The report listed "components not connected in a single interface" as a limitation and promised one interface as the next step. This part of the project delivers:

- **An interactive knowledge graph** built from the data (not drawn by hand), with all 50 documents, new cross-area relations and semantic similarity between documents.
- **One web application** where an employee can search, get recommendations, classify a text, ask the chatbot, explore the graph and see the evaluation results.
- **A public deployment**, so anyone (including the usability testers) can use the system from a browser.

## 2. System architecture

![Architecture](../architecture.png)

The system has four layers (diagram made in Excalidraw: `docs/architecture.excalidraw`):

1. **Data:** `data/documents.csv` (50 documents, 5 areas, 5 document types, 13 concepts) is always read through `km/data.py`, so every component sees the same documents in the same order. The document embeddings are cached in `data/doc_embeddings.npy`.
2. **AI services (`km/` package):** one embedding model (`all-MiniLM-L6-v2`, Reimers & Gurevych, 2019) is loaded once and shared by the search engine, the recommender, the chatbot and the graph. The classifier (P1), search and recommender (P2), chatbot (P3) and graph (P4) expose the plain-Python functions agreed in the integration contract.
3. **Presentation:** `app.py` (Streamlit) only calls those functions; it does not repeat any logic. It keeps the shared state of the user session: `query_history`, `viewed_ids` and `chat_history`.
4. **Users:** DataNova employees use the app from a browser. The same app is used for the usability test (P1).

Two main flows cross the layers: (a) *query → search → results*, where every search and opened document feeds the "Recommended for you" panel; and (b) *question → chatbot → search (retrieval) → answer with sources*.

## 3. Knowledge graph (`km/graph.py`)

### 3.1 From the Phase I ontology to version 2

| Element | Phase I | Final version |
|---|---|---|
| Documents | 10 examples | all 50 |
| Concepts | 10 | 13 (3 added by P1 for the new documents) |
| Cross-area relations | 1 (`can_generate`) | 10, each one justified by a document |
| Document–document relations | none | `similar_to`, from sentence embeddings |
| Format | static image | interactive graph with filters |

The graph is a NetworkX directed graph (Hagberg et al., 2008) with five node types (`company`, `area`, `concept`, `document`, `doc_type`) and these relations: `has_area`, `deals_with`, `described_in`, `is_a`, `belongs_to`, the cross-area relations between concepts and `similar_to`. The full list of the new relations, with the document that justifies each one, is in `docs/ontology_v2.md`. Examples:

- *Hiring & onboarding* **requires** *Passwords & access* (documents 17 and 35: access is given by role and revoked the day a person leaves).
- *Customers* **generates** *Invoicing* (documents 28 and 49: an invoice is issued when a milestone is delivered).
- *Security awareness* **reduces** *Incidents & backup* (document 39: the phishing click rate fell from 30% to 18%).
- *Leave & remote work* **feeds** *Budget & expenses* (document 47: payroll uses the hours and absences recorded by HR).

### 3.2 Semantic similarity edges

For every pair of documents the graph computes the cosine similarity of their embeddings (P2's `get_document_embeddings()`) and adds a `similar_to` edge when it reaches a threshold (0.5 by default). This is the main refinement over Phase I: it connects documents that the hierarchy keeps apart. With the default threshold there are 15 similarity edges, 3 of them between different areas, for example *Onboarding Procedure* (HR) and *Customer Onboarding Procedure* (Customer Support), cosine 0.73, and *Quarterly Release Report* (Software Development) and *Service Level Agreement Policy* (Customer Support), cosine 0.69. Lowering the threshold adds more connections (output of `graph_stats()`):

| Threshold | Similarity edges | Cross-area edges | Documents with at least one similar document |
|---|---|---|---|
| 0.40 | 54 | 11 | 44 |
| 0.45 | 31 | 8 | 35 |
| 0.50 (default) | 15 | 3 | 25 |
| 0.55 | 8 | 3 | 16 |

### 3.3 Visualization and statistics

`graph_to_html()` draws the graph with PyVis (an interactive HTML page): nodes are colored by area with the same colors as Phase I (HR yellow, Software Development blue, IT Security red, Customer Support green, Finance orange; document types purple), document nodes grow with their degree, and hovering shows the title, type, area, concept and a preview of the text, or the justification of a relation. In the app the user can filter by area, show or hide the similarity edges, move the threshold and highlight one document with its neighbors.

`graph_stats()` returns the numbers saved by `python scripts/build_graph.py` in `evaluation/results/graph_metrics.json`. With the default threshold the graph has **74 nodes** (1 company, 5 areas, 13 concepts, 50 documents, 5 types) and **193 edges** in a single connected component. The most connected documents (degree centrality) are *Onboarding Procedure*, *Product User Manual*, *Accounting System Manual*, *Developer Onboarding Manual* and *Service Level Agreement Policy*, each with degree 5.

## 4. Integrated application (`app.py`)

| Page | What the user can do | Functions used |
|---|---|---|
| Home | Overview, counts per area and type, architecture | `load_documents()` |
| Search | Search with three methods and a minimum score; open a document to see its text and related documents; side panel "Recommended for you" | `search()`, `similar_documents()`, `recommend_from_history()` |
| Document library | Filter by area, type and title; full text; real area vs area predicted by the classifier | `classify_text()`, `similar_documents()` |
| Classify a new document | Paste a text and get the area, the confidence and the probability of each area | `classify_text()` |
| Chatbot | Conversation with answers and their sources; follow-up questions | `answer()` |
| Knowledge graph | Interactive graph with filters and statistics | `build_graph()`, `graph_to_html()`, `graph_stats()` |
| Evaluation | Tables and figures of every component, read from `evaluation/results/` | JSON files |

Design decisions:

- **Shared session state.** Every search and every chatbot question is appended to `query_history`, and every opened document to `viewed_ids`. These two lists are the input of P2's `recommend_from_history()`, so the recommendations change while the user works.
- **Loaded once.** The embedding model, the document embeddings, the classifier and the graph are cached with `st.cache_resource`, so they are loaded once per server and not on every click.
- **It never breaks for the user.** If a component fails (for example the model cannot be downloaded), the page shows a message and the rest of the app keeps working; the TF-IDF search does not need the model.
- **No duplicated numbers.** The Evaluation page reads the JSON files written by the evaluation scripts, so the app, the README and the reports always show the same results.

## 5. Deployment on Streamlit Community Cloud

- **Platform:** Streamlit Community Cloud, connected to the GitHub repository (`main` branch, file `app.py`), Python 3.12.
- **Dependencies:** `requirements.txt` installs the CPU-only build of PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`), which is much smaller than the default GPU build and fits the free plan. The embedding model (~90 MB) is downloaded on the first start and cached.
- **Configuration:** `.streamlit/config.toml` sets the theme and disables the file watcher (it produces errors with PyTorch on the platform). No secrets are stored in the repository; the optional chatbot token would go in the app settings.
- **Public link:** https://datanova-km.streamlit.app
- **Known limitation:** free apps sleep after a period without visits, so the first visit can take about a minute to wake up.

## 6. How to reproduce

```bash
pip install -r requirements.txt
python scripts/build_graph.py              # docs/knowledge_graph.html + graph_metrics.json
python scripts/build_graph.py --threshold 0.45 --highlight 13
streamlit run app.py
```

## 7. Content for the executive presentation

**Slide 4: System description**

DataNova Knowledge Hub is one web application where any employee can find, ask and explore the company's documents. Five modules: classification, semantic search, recommendations, chatbot and knowledge graph, plus an evaluation page. It runs in the browser from a public link, with no installation. Screenshot: Home page (`screenshots/p4_home.png`).

**Slide 5: Architecture**

Use `docs/architecture.png`. Four layers: data (50 documents + cached embeddings) → AI services (one shared embedding model) → Streamlit app (7 pages, shared session state) → users; deployed from GitHub to Streamlit Community Cloud.

**Slide 9: Knowledge graph**

- Expands the Phase I ontology: 10 → 50 documents, 10 → 13 concepts, 1 → 10 cross-area relations.
- Semantic similarity links documents across areas (e.g. HR onboarding ↔ customer onboarding).
- 74 nodes and 193 edges; filters by area, threshold and highlighted document.
- Screenshot: Knowledge graph page (`screenshots/p4_graph.png`).

## References

Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). Exploring network structure, dynamics, and function using NetworkX. *Proceedings of the 7th Python in Science Conference*, 11–15.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, 3982–3992.
