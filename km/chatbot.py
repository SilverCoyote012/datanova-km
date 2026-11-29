"""
DataNova Solutions - Chatbot with Retrieval-Augmented Generation (RAG)

How a question is answered:
    1. Receive: the question and the chat history. A follow-up question such as
       "and how many days in advance?" is joined to the previous question
    2. Retrieve: the most relevant documents with km.search.search (hybrid)
    3. Generate:
         "extractive"  (default, works without an API key) selects the sentences
                       of the retrieved documents that are most similar to the
                       question and answers with them, citing the document title
         "no_answer"   if no document is relevant enough, the chatbot says so
                       instead of inventing an answer. Greetings and help
                       messages also use this mode, because no document is used

Public function (integration contract, section 3.3):
    answer(question, chat_history=None, top_k=3)
        -> {"answer": str, "sources": [{"id", "title", "score"}], "mode": str}
"""

import re
from functools import lru_cache

from km.data import load_documents
from km.embeddings import embed_texts
from km.search import search

# Minimum hybrid score of the best document to answer. Below it -> "no_answer"
# 0.25 is the default of km.search; evaluation/evaluate_chatbot.py checks it
MIN_SCORE = 0.25

# Sentence selection for the extractive answer
MIN_SENTENCE_SIMILARITY = 0.30   
SENTENCE_MARGIN = 0.15           
MAX_SENTENCES = 3
OTHER_DOCUMENT_MARGIN = 0.05

# Follow-up questions: short questions or questions with these words
SHORT_QUESTION_WORDS = 3
PRONOUNS = {"it", "its", "this", "these", "those", "they", "them"}
FOLLOW_UP_STARTS = ("and ", "also ", "what about ", "how about ")

NO_ANSWER_TEXT = ("I couldn't find this in DataNova's document repository. "
                  "Try rephrasing your question or contact the area responsible.")
HELP_TEXT = ("Hi! I am DataNova's document assistant. Ask me about company policies, "
             "procedures, manuals and reports, for example: \"How many vacation days do "
             "new employees get?\" or \"What should I do with a suspicious email?\" "
             "I only answer with information from the documents and I always show the sources")
GREETINGS = {"hi", "hello", "hey", "help", "good morning", "good afternoon", "good evening"}
THANKS = {"thanks", "thank you", "thank you very much", "thx"}


# ---------------------------------------------------------------------------
# Sentences of the documents
# ---------------------------------------------------------------------------

def split_sentences(text):
    """Split a text into sentences

    A sentence ends with . ! or ? followed by a space and a capital letter or a
    digit, so numbers such as 1.2 or 99.5 are not split
    """
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", str(text).strip())
    return [part.strip() for part in parts if part.strip()]


@lru_cache(maxsize=1)
def _sentence_index():
    """Every sentence of every document with its embedding (computed only once)

    The title is added before each sentence when it is embedded, so a sentence
    such as "It covers working hours..." keeps the context of its document
    """
    df = load_documents()
    doc_ids, sentences, contents = [], [], []
    for _, row in df.iterrows():
        for sentence in split_sentences(row["text"]):
            doc_ids.append(int(row["id"]))
            sentences.append(sentence)
            contents.append(f"{row['title']}. {sentence}")
    vectors = embed_texts(contents)
    return doc_ids, sentences, vectors


# ---------------------------------------------------------------------------
# Receive the question
# ---------------------------------------------------------------------------

def _small_talk(question):
    """Answer greetings, help and thanks with fixed rules (no search)."""
    text = re.sub(r"[^a-z ]", "", question.lower()).strip()
    if text in GREETINGS or "what can you do" in text:
        return HELP_TEXT
    if text in THANKS:
        return "You're welcome! Ask me anything else about DataNova's documents"
    return None


def _previous_user_question(question, chat_history):
    """Last question of the user in the history (ignoring the current one)"""
    for message in reversed(chat_history or []):
        content = str(message.get("content", "")).strip()
        if message.get("role") == "user" and content and content != question:
            return content
    return None


def _is_follow_up(question):
    """True if the question probably depends on the previous one"""
    lower = question.lower().strip()
    words = re.findall(r"[a-z]+", lower)
    return (len(words) <= SHORT_QUESTION_WORDS
            or lower.startswith(FOLLOW_UP_STARTS)
            or any(word in PRONOUNS for word in words))


def build_query(question, chat_history=None):
    """Join a follow-up question to the previous user question"""
    previous = _previous_user_question(question, chat_history)
    if previous and _is_follow_up(question):
        return f"{previous} {question}"
    return question


# ---------------------------------------------------------------------------
# Generate the extractive answer
# ---------------------------------------------------------------------------

def _select_sentences(query, documents):
    """Positions of the sentences (of the retrieved documents) that best answer the query"""
    doc_ids, _, vectors = _sentence_index()
    allowed = {document["id"] for document in documents}
    similarities = vectors @ embed_texts([query])[0] 

    candidates = [i for i in range(len(doc_ids)) if doc_ids[i] in allowed]
    candidates.sort(key=lambda i: -similarities[i])
    best = similarities[candidates[0]]

    chosen = [candidates[0]]                  
    for i in candidates[1:]:
        if len(chosen) >= MAX_SENTENCES:
            break
        margin = SENTENCE_MARGIN if doc_ids[i] == doc_ids[candidates[0]] else OTHER_DOCUMENT_MARGIN
        if similarities[i] >= MIN_SENTENCE_SIMILARITY and similarities[i] >= best - margin:
            chosen.append(i)
    return chosen


def _compose(chosen, documents):
    """Build the answer text: the sentences grouped by document, citing each title"""
    doc_ids, sentences, _ = _sentence_index()
    titles = {document["id"]: document["title"] for document in documents}

    groups = {}                                
    for i in chosen:
        groups.setdefault(doc_ids[i], []).append(i)

    parts = []
    for n, (doc_id, positions) in enumerate(groups.items()):
        text = " ".join(sentences[i] for i in sorted(positions)) 
        if n == 0:
            parts.append(f"According to the **{titles[doc_id]}**: {text}")
        else:
            parts.append(f"The **{titles[doc_id]}** also says: {text}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Public function
# ---------------------------------------------------------------------------

def answer(question, chat_history=None, top_k=3):
    """Answer a question using only DataNova's documents

    Args:
        question: the user's question in natural language
        chat_history: [{"role": "user" | "assistant", "content": str}, ...]
        top_k: number of documents to retrieve

    Returns:
        {"answer": str, "sources": [{"id": int, "title": str, "score": float}],
         "mode": "extractive" | "no_answer"}
    """
    question = (question or "").strip()
    if not question:
        return {"answer": "Please type a question", "sources": [], "mode": "no_answer"}

    small_talk = _small_talk(question)
    if small_talk:
        return {"answer": small_talk, "sources": [], "mode": "no_answer"}

    # Retrieve (min_score=0 to see the best score even when it is low)
    query = build_query(question, chat_history)
    results = search(query, top_k=top_k, method="hybrid", min_score=0.0)
    relevant = [r for r in results if r["score"] >= MIN_SCORE]
    if not relevant:
        return {"answer": NO_ANSWER_TEXT, "sources": [], "mode": "no_answer"}

    # Generate. For a follow-up question the documents come from the joined query,
    # but the sentences are chosen with the new question alone; otherwise the
    # previous question dominates and the previous answer is repeated.
    sentence_query = question if query != question else query
    chosen = _select_sentences(sentence_query, relevant)
    sources = [{"id": r["id"], "title": r["title"], "score": round(r["score"], 4)}
               for r in relevant]
    return {"answer": _compose(chosen, relevant), "sources": sources, "mode": "extractive"}