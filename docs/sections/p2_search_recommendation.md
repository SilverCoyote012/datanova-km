# Semantic Search and Recommendation System (Person 2)

## 1. Purpose and the Phase I limitations it addresses

The Phase I prototype searched with TF-IDF only. That method matches words, not meanings, so the query "holidays" found nothing even though the *Vacation and Leave Policy* exists. It also had no minimum similarity threshold and was tested on only 30 documents. This component fixes those points:

- **Meaning-based search** with sentence embeddings, combined with TF-IDF in a hybrid method.
- **A minimum score** (`min_score`) so that irrelevant queries return no results instead of weak ones.
- **A recommendation system** that suggests related documents from content similarity and from the user's search and viewing history.
- **A larger and labeled evaluation**: 50 documents, 30 labeled queries and 6 simulated user sessions.

## 2. Design

### 2.1 Embeddings (`km/embeddings.py`)
The model is `sentence-transformers/all-MiniLM-L6-v2` (about 90 MB, 384 dimensions, English, runs on CPU), which makes it suitable for Streamlit Community Cloud (Reimers & Gurevych, 2019). Each document is embedded as `title + ". " + text`. Vectors are L2-normalized, so cosine similarity is a dot product. The model is loaded once (`functools.lru_cache`), and the document embeddings are saved in `data/doc_embeddings.npy` together with a hash of the documents, so they are recomputed only when the CSV changes.

### 2.2 Search (`km/search.py`)
`search(query, top_k, method, min_score)` supports three methods. All scores are in [0, 1].

| Method | How it scores a document |
|---|---|
| `tfidf` | Phase I method: TF-IDF with Porter stemmer (Porter, 1980) and cosine similarity |
| `embedding` | Cosine similarity between the query embedding and the document embedding |
| `hybrid` (default) | 0.7 x embedding score + 0.3 x TF-IDF score |

Results with a score below `min_score` (default 0.25) are discarded, so the list can be shorter than `top_k` or empty.

### 2.3 Recommendations (`km/recommender.py`)
- **`similar_documents(doc_id, top_k=3)`** (content-based): cosine similarity between the embedding of the document and all the others, excluding the document itself.
- **`recommend_from_history(query_history, viewed_ids, top_k=5)`** (context-based):
  1. It builds a *user profile vector*: a weighted average of the embeddings of the queries and of the viewed documents. Recent items weigh more (exponential decay of 0.7 per step), and queries and viewed documents contribute 50% each.
  2. It adds a light boost (+0.05 for the area and +0.05 for the concept, proportional to their share in the history) to documents of the area and concept the user explores most.
  3. It returns the most similar documents that were **not** viewed yet, each with a readable `reason`, such as "Based on your recent searches: 'vpn'" or "Related to 'Password Policy', which you viewed".
  4. With no history (cold start) it returns the most representative documents (closest to the average document), one per area first, with the reason "Popular in DataNova". These are representative documents, not the most viewed ones, because the prototype has no usage data.

## 3. Evaluation method

All numbers in this section were produced by `evaluation/evaluate_retrieval.py` and are stored in `evaluation/results/retrieval_metrics.json` and `recommendation_metrics.json`.

- **Search:** 30 queries in `data/eval_queries.csv`: 27 with relevant documents (10 direct questions and 17 paraphrased or synonym queries such as "holidays", "log in problems" or "money for flights") and 3 with no relevant document. The relevant documents were decided by a person who read the 50 texts, before running any method, and were not changed afterwards.
- **Search metrics** (computed on the 27 queries with relevant documents): Precision@3, Recall@3, MRR and Hit@1. Because most queries have only one or two relevant documents, the highest possible Precision@3 is 0.481, not 1.
- **Recommendations:** for `similar_documents`, the share of top-3 results in the same category and the same concept (compared with the share expected by chance), coverage and diversity. For `recommend_from_history`, 6 simulated sessions (new employee, developer, security incident, finance analyst, support agent, remote worker), each with the documents a person in that role would need, defined beforehand. The metrics are Precision@5 and Recall@5. In addition, the four team members rated 10 recommendations from 1 (irrelevant) to 5 (very relevant).

## 4. Results

### 4.1 Search

| Method | Precision@3 | Recall@3 | MRR | Hit@1 |
|---|---|---|---|---|
| TF-IDF (Phase I) | 0.346 | 0.735 | 0.739 | 0.667 |
| Embedding | 0.444 | 0.932 | 0.948 | 0.926 |
| Hybrid (0.7 / 0.3) | 0.444 | 0.932 | 0.929 | 0.889 |

*Ranking quality without a minimum score. Figure: `evaluation/results/retrieval_metrics.png`.*

- Embeddings clearly improve on TF-IDF: the right document is first in 25 of 27 queries instead of 18 of 27, and Recall@3 rises from 0.735 to 0.932. The query "holidays" now returns the *Vacation and Leave Policy* with the embedding and hybrid methods, while TF-IDF returns nothing.
- **The hybrid method did not beat the embedding method alone on this query set.** They differ in one query ("What are the steps to hire a new employee?"), where the TF-IDF part moves the *Onboarding Procedure* above the *Recruitment Procedure*. Any embedding weight between 0.6 and 0.9 gives identical results, and the best MRR is obtained with weight 1.0 (0.948). With one query of difference, we cannot say that one method is better. We kept 0.7 because nothing in the data supports changing it, and because the hybrid method rejects off-topic queries better (next paragraph).
- **Minimum score.** With the default `min_score` = 0.25, the hybrid method returned no results for 3 of the 3 queries with no relevant document and lost none of the 27 answerable queries. At the same threshold the embedding method rejected only 2 of 3. At 0.20 the hybrid method rejected 2 of 3, and at 0.30 it started to lose valid queries (14.8% of the answerable ones returned nothing). With the default threshold the hybrid method obtained Precision@3 = 0.420, Recall@3 = 0.895, MRR = 0.920 and Hit@1 = 0.889.
- **Failures.** In "our server was hacked what do we do" the *Incident Response Procedure* ranked 4th, behind three other security documents, and in "what uptime do we promise to clients" the *Service Level Agreement Policy* ranked 3rd, behind two customer-related documents.

### 4.2 Similar documents

| Metric | Result | Expected by chance |
|---|---|---|
| Top-3 in the same category | 72.7% | 18.4% |
| Top-3 in the same concept | 42.7% | 6.6% |
| Coverage of the catalog | 98.0% | |
| Diversity (1 - average similarity between the 3 results) | 0.693 | |

Same category and same concept are only a proxy for relevance, because a good recommendation can come from another area (for example, the FAQ for the Password Policy).

### 4.3 Recommendations from history

Mean Precision@5 = 0.667 and mean Recall@5 = 0.717 over 6 sessions. The highest possible Precision@5 is 0.933, because two sessions have only 4 expected documents. No document that the user had already viewed was recommended.

| Session | Expected documents found | Precision@5 | Recall@5 |
|---|---|---|---|
| new_employee | 3 of 4 | 0.60 | 0.75 |
| developer | 4 of 5 | 0.80 | 0.80 |
| security_incident | 4 of 5 | 0.80 | 0.80 |
| finance_analyst | 3 of 5 | 0.60 | 0.60 |
| support_agent | 3 of 5 | 0.60 | 0.60 |
| remote_worker | 3 of 4 | 0.60 | 0.75 |

### 4.4 Human judgment
The four team members rated 10 recommendations from 1 (irrelevant) to 5 (very relevant). The 10 items were chosen by a fixed rule before the rating: the top-ranked recommendation of each of the 6 simulated sessions and the top similar document of documents 4, 13, 25 and 38. The mean rating is **4.5 out of 5** (40 ratings). Mean per rater: rater 1 = 5.0, rater 2 = 4.0, rater 3 = 5.0, rater 4 = 4.0.

The raters are the authors of the system, and the 10 items are the first recommendation of each case, so this rating does not cover lower positions in the list, where the errors of section 4.3 appeared. It should be read as a sanity check, not as an independent evaluation.

## 5. Limitations

- **Small and labeled by one person.** The evaluation uses 50 documents, 27 answerable queries and 6 sessions, with labels written by a single person. A change of one label or one query can move the averages visibly.
- **Optimistic numbers.** The hybrid weight and the threshold were examined on the same 30 queries used to report the metrics, so the results are probably better than they would be on new queries. The threshold of 0.25 is close to the point where valid queries are lost (for example, "holidays" scored about 0.27), and the rejection rate is measured with only 3 queries.
- **Strict labels.** Only the most direct documents were marked as relevant. Some results counted as errors are reasonable (for example, three security documents above the *Incident Response Procedure*).
- **Confusion between areas.** The *Customer Onboarding Procedure* (Customer Support) is recommended to a new employee and to a support agent, and the HR *Onboarding Procedure* appears in the developer session. The shared word "onboarding" attracts the embeddings, and the +0.05 area boost is too small to prevent it. We did not tune the constants (decay, 50/50 weights, boosts) because six sessions are not enough to tune them without overfitting.
- **Human rating is limited.** The 40 ratings come from the four team members (not independent users) and cover only the top-ranked recommendation of each case (10 items). Raters 1 and 3 averaged 5.0 and raters 2 and 4 averaged 4.0, so the ratings show little variation and say nothing about the lower positions.
- **Cold start.** "Popular in DataNova" means "representative of the repository". Real popularity needs usage data from the deployed app.
- **English only**, because the model and the documents are in English.

## 6. How to reproduce

From the repository root:

```
python scripts/run_search.py --query "holidays"
python scripts/run_recommender.py --history "vpn" "password" --viewed 13 40
python evaluation/evaluate_retrieval.py
```

## 7. Content for the executive presentation (Person 3)

**Slide: Semantic search**
- Phase I problem: TF-IDF matches words, so "holidays" found nothing.
- Solution: sentence embeddings (all-MiniLM-L6-v2) combined with TF-IDF, plus a minimum score.
- Result: the right document is first in 25 of 27 queries with embeddings, against 18 of 27 with TF-IDF (Hit@1 0.926 vs 0.667).
- Honest note: the hybrid method (0.889) was equivalent to embeddings alone on our queries; it rejects off-topic queries better.

**Slide: Recommendations**
- "More like this": 72.7% of recommendations in the same area (chance: 18.4%); coverage 98.0%.
- "For you": a profile from recent searches and viewed documents, with a reason for each suggestion. Precision@5 = 0.67 on 6 simulated sessions.
- Human rating: 4.5 out of 5 (40 ratings from the 4 team members, on the top recommendation of 10 cases).

**Numbers for the metrics slide:** human rating 4.5/5; Hit@1 0.667 (TF-IDF), 0.926 (embedding), 0.889 (hybrid); MRR 0.739, 0.948, 0.929; Recall@3 0.735, 0.932, 0.932.

## References

Porter, M. F. (1980). An algorithm for suffix stripping. *Program, 14*(3), 130-137.

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, 3982-3992.
