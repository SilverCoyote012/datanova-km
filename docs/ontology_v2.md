# DataNova ontology, version 2 (final phase)

This document describes how the Phase I ontology (`docs/ontology.png`) was expanded
and refined into the knowledge graph of the final prototype (`km/graph.py`).
The interactive version is `docs/knowledge_graph.html`, generated with
`python scripts/build_graph.py`, and the **Knowledge graph** page of the app.

## 1. What changed compared to Phase I

| Element | Phase I | Version 2 |
|---|---|---|
| Company | DataNova Solutions | same |
| Areas | 5 | 5 (same) |
| Concepts | 10 (2 per area) | 13 (3 new: *Training & development*, *Code quality & testing*, *Security awareness*) |
| Documents | 10 examples | **all 50** documents of `data/documents.csv` |
| Document types | 5 | 5 (same) |
| Cross-area relations | 1 (`can_generate`) | **10** (1 from Phase I + 9 new, each justified by a document) |
| Document similarity | none | `similar_to` edges from sentence embeddings (cosine ≥ 0.5 by default) |
| Format | static image | interactive graph (NetworkX + PyVis) with filters |

The number of concepts and the list of concepts per area come from `km/data.py`
(`CONCEPTS`), so the graph always follows the data.

## 2. Node types

| `type` | Example | Color |
|---|---|---|
| `company` | DataNova Solutions | dark gray (star) |
| `area` | IT Security | area color (diamond) |
| `concept` | Passwords & access | area color (large dot) |
| `document` | #13 Password Policy | area color (small dot, size grows with its degree) |
| `doc_type` | Policy | purple (square) |

Area colors are the same as in Phase I: Human Resources yellow, Software Development
blue, IT Security red, Customer Support green, Finance orange.

## 3. Structural relations

| `relation` | From → To | Meaning |
|---|---|---|
| `has_area` | company → area | DataNova is organized in five areas |
| `deals_with` | area → concept | the area is responsible for the concept |
| `described_in` | concept → document | the document explains the concept (column `concept`) |
| `is_a` | document → doc_type | the type of the document (column `doc_type`) |
| `belongs_to` | document → area | the area that owns the document (column `category`) |

## 4. Cross-area relations between concepts

Each relation connects two concepts of **different areas** and is supported by the
text of at least one document. They are defined in `CONCEPT_RELATIONS` in `km/graph.py`.

| # | Source concept | Relation | Target concept | Evidence (document id) | Justification |
|---|---|---|---|---|---|
| 1 | Incidents & backup (IT) | `can_generate` | Tickets & support (CS) | #14, #21 | Phase I relation: an incident or outage leads customers to open tickets (most complaints are login problems and slow loading). |
| 2 | Hiring & onboarding (HR) | `requires` | Passwords & access (IT) | #17, #35 | Staff receive access only to the systems required for their role, and new programmers must request access to the staging server; access is revoked the day a person leaves. |
| 3 | Customers (CS) | `generates` | Invoicing (Fin) | #28, #49 | Finance issues an invoice to the client when a project milestone is delivered; the billing module creates it automatically. |
| 4 | Budget & expenses (Fin) | `funds` | Training & development (HR) | #5, #31 | The training report recommends increasing the training budget; every employee has 40 hours of training per year. |
| 5 | API & deployment (SD) | `depends_on` | Version control (SD) | #8, #11 | Code is deployed only after it is merged into the main branch. (Same area, kept because it was proposed in the work plan and links two Phase I concepts.) |
| 6 | Code quality & testing (SD) | `ensures` | API & deployment (SD) | #36, #38 | Automated tests and an approved code review must pass in the pipeline before every release. |
| 7 | Security awareness (IT) | `reduces` | Incidents & backup (IT) | #15, #39 | Phishing training lowered the click rate of the simulated campaign from 30% to 18%. |
| 8 | Leave & remote work (HR) | `feeds` | Budget & expenses (Fin) | #47, #33 | Payroll is calculated with the hours and absences recorded by Human Resources in the HR portal. |
| 9 | Leave & remote work (HR) | `requires` | Passwords & access (IT) | #40, #1 | People who work from home connect through the VPN with a personal certificate and two-factor authentication. |
| 10 | Tickets & support (CS) | `integrates_with` | API & deployment (SD) | #46 | The ticket system has an API that lets the app open a ticket automatically when an error occurs. |

Relations 5, 6 and 7 are inside one area; the other seven cross areas.

## 5. Semantic similarity between documents (`similar_to`)

This is the main refinement compared to Phase I. For every pair of documents the
graph computes the cosine similarity of their sentence embeddings
(`sentence-transformers/all-MiniLM-L6-v2`, from `km/embeddings.py`, Person 2). If the
similarity is at least the threshold (0.5 by default, adjustable in the app between
0.35 and 0.75) an undirected `similar_to` edge is added, with the cosine as its
`weight`. If the embeddings are not available, the graph falls back to TF-IDF
similarity so it can still be drawn.

These edges reveal connections that the hierarchy does not show, for example
documents of different areas that talk about the same system or process.
The current numbers (edges, cross-area edges, most connected documents) are produced
by `python scripts/build_graph.py` and saved in
`evaluation/results/graph_metrics.json`.

## 6. How to explore it

In the app (**Knowledge graph** page) the user can:

- filter by one or more areas,
- show or hide the similarity edges and move the similarity threshold,
- highlight one document together with its neighbors,
- hover nodes (title, type, area, concept, preview of the text) and edges
  (relation, justification or cosine similarity).
