# DataNova Knowledge Hub

AI-powered knowledge management prototype for **DataNova Solutions**, a fictional mid-sized software and IT services company (~150 employees, five areas: Human Resources, Software Development, IT Security, Customer Support and Finance).

Final project of *Knowledge Management Systems and Technologies* (Universidad Tecmilenio). It integrates and expands the Phase I prototype (classification + TF-IDF search) into one deployed application.

**Live app:** https://datanova-km.streamlit.app
**Repository:** https://github.com/SilverCoyote012/datanova-km

## Deliverables

- Deployed prototype: https://datanova-km.streamlit.app
- Technical document: [`docs/technical_document.pdf`](docs/technical_document.pdf)
- Executive presentation: [`docs/executive_presentation.pdf`](docs/executive_presentation.pdf) (editable: `docs/executive_presentation.pptx`)

## Features

| Component | What it does | Module |
|---|---|---|
| Automatic classification | Predicts the area of a new document with its confidence (sentence embeddings + Logistic Regression, compared with TF-IDF + Naive Bayes, Logistic Regression and SVM) | `km/classifier.py` |
| Semantic search | Finds documents by meaning, not only by words: hybrid score = 0.7 embeddings + 0.3 TF-IDF, with a minimum score of 0.25 | `km/search.py`, `km/embeddings.py` |
| Recommendation system | "Related documents" by content similarity and "Recommended for you" from the user's searches and opened documents | `km/recommender.py` |
| Chatbot (RAG) | Answers questions only from DataNova's documents, cites its sources and says so when the answer is not in the repository | `km/chatbot.py` |
| Knowledge graph | Interactive graph that expands the Phase I ontology: 50 documents, 13 concepts, cross-area relations and semantic similarity edges | `km/graph.py` |
| Streamlit app | One interface with 7 pages: Home, Search, Document library, Classify, Chatbot, Knowledge graph, Evaluation | `app.py` |

Phase I limitations and how they were fixed: only 30 documents → 50 documents with a `concept` column; TF-IDF did not match synonyms ("holidays" vs "vacation") → sentence embeddings; no minimum similarity → `min_score` threshold; components were separate scripts → one deployed app.

## Architecture

![Architecture](docs/architecture.png)

- **Data:** `data/documents.csv` (50 documents) read through `km/data.py`; cached document embeddings in `data/doc_embeddings.npy`.
- **AI services (`km/` package):** one embedding model (`sentence-transformers/all-MiniLM-L6-v2`, CPU) shared by search, recommender, chatbot and graph.
- **Presentation:** `app.py` (Streamlit) only calls the public functions of each module; it keeps `query_history`, `viewed_ids` and `chat_history` in `st.session_state`.
- **Deployment:** GitHub `main` → Streamlit Community Cloud → public URL.

The editable diagram is `docs/architecture.excalidraw`. The expanded ontology is described in [`docs/ontology_v2.md`](docs/ontology_v2.md).

## Repository structure

```
datanova-km/
├── app.py                  Streamlit app (entry point)
├── requirements.txt        dependencies (CPU-only PyTorch)
├── .streamlit/config.toml  theme and server settings
├── data/                   documents.csv, evaluation queries, cached embeddings
├── km/                     data, classifier, embeddings, search, recommender, chatbot, graph
├── scripts/                one command-line script per component
├── evaluation/             evaluation scripts, usability test and results/ (JSON + PNG)
├── phase1/                 original Phase I scripts (unchanged)
├── docs/                   architecture, ontology, knowledge graph HTML, sections of the report
└── screenshots/            evidence of execution
```

## Installation

Requires Python 3.10 or newer (the deployed app uses Python 3.12).

```bash
git clone https://github.com/SilverCoyote012/datanova-km.git
cd datanova-km
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the embedding model (~90 MB) from Hugging Face.

## Command-line scripts

Run them from the repository root.

```bash
# Classification
python scripts/run_classifier.py --text "The security team found a virus on a laptop"

# Semantic search (methods: tfidf, embedding, hybrid)
python scripts/run_search.py --query "How many holidays do I get?" --method hybrid --top 5
python scripts/run_search.py --interactive

# Recommendations
python scripts/run_recommender.py --doc-id 13
python scripts/run_recommender.py --history "vpn" "password" --viewed 13

# Chatbot
python scripts/run_chatbot.py --question "How many vacation days do new employees get?"
python scripts/run_chatbot.py            # interactive mode

# Knowledge graph -> docs/knowledge_graph.html + evaluation/results/graph_metrics.json
python scripts/build_graph.py
python scripts/build_graph.py --threshold 0.45 --highlight 13
```

## Evaluation

```bash
python evaluation/evaluate_classification.py
python evaluation/evaluate_retrieval.py
python evaluation/evaluate_chatbot.py
python evaluation/usability/analyze_sus.py        # real users (needs sus_responses.csv)
python evaluation/usability/analyze_personas.py   # simulated personas
python scripts/build_graph.py
```

Each script writes its results to `evaluation/results/`. Summary of the current results (taken from those JSON files):

| Component | Metric | Result |
|---|---|---|
| Classification (50 docs, stratified 5-fold CV ×10) | Accuracy / Precision / Recall / F1 (macro), embeddings + Logistic Regression (selected) | 0.912 / 0.925 / 0.912 / 0.903 |
| | Phase I baseline (TF-IDF + Naive Bayes) on the same 50 docs | accuracy 0.840 |
| Search (30 labeled queries, min score 0.25) | Precision@3 / Recall@3 / MRR / Hit@1, hybrid | 0.420 / 0.895 / 0.920 / 0.889 |
| | Same metrics, TF-IDF (Phase I method) | 0.272 / 0.605 / 0.679 / 0.630 |
| Recommendations, similar documents | Top-3 same area / same concept / coverage / diversity | 72.7% / 42.7% / 98% / 0.69 |
| Recommendations, from history (6 simulated sessions) | Precision@5 / Recall@5 | 0.667 / 0.717 |
| Recommendations, human judgment (4 raters, 40 ratings) | Mean relevance (1-5) | 4.5 |
| Chatbot (28 questions, extractive mode) | Source hit rate / keyword accuracy / out-of-scope rejection | 100% / 100% / 100% |
| Knowledge graph (threshold 0.5) | Nodes / edges / similarity edges | 74 / 193 / 15 |
| Usability, simulated (5 personas, cognitive walkthrough) | Estimated SUS / estimated task success | 72.5 (Good) / 92% |
| Usability, real users (SUS) | SUS score, task success | Not applied (see Limitations) |

The search threshold and hybrid weight were tuned on the same labeled queries used to report them, so those numbers are optimistic (see `docs/sections/`).

## Limitations

- 50 short synthetic documents; real repositories are larger and messier.
- The chatbot is extractive by default (no language model), so answers reuse the documents' sentences.
- The SUS test with real users was designed but not applied. Usability was estimated with a simulated persona-based walkthrough (`evaluation/usability/persona_walkthrough.md`); its score is an estimate, not a measurement.
- No authentication or per-area permissions; anyone with the link can use the app.
- Streamlit Community Cloud sleeps after inactivity, so the first visit can take a minute to wake up.

## Team

| Role | Member |
|---|---|
| Person 1: data, classification, usability, technical document | Ricardo Rubén Amaro Vázquez |
| Person 2: semantic search and recommendation system | Edson Alfonso González Vela |
| Person 3: chatbot and executive presentation | Jorge Eliud Marroquín López |
| Person 4: knowledge graph, Streamlit app, deployment, repository | Juan Humberto Espinoza Arciva |

Team: Ricardo Rubén Amaro Vázquez, Jorge Eliud Marroquín López, Juan Humberto Espinoza Arciva, Edson Alfonso González Vela.
Professor: Jesús Clemente Chio Rodríguez.
