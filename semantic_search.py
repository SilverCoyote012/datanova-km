"""
DataNova Solutions - Basic semantic search
Point 5: TF-IDF + cosine similarity

Usage:
    python semantic_search.py
    python semantic_search.py --query "How many vacation days do I get?"
    python semantic_search.py --query "suspicious email" --top 5
    python semantic_search.py --interactive
"""

import argparse

import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

stemmer = PorterStemmer()
# Default tokenizer of scikit-learn: lowercase + split into words + remove English stop words
base_analyzer = TfidfVectorizer(lowercase=True, stop_words="english").build_analyzer()


# Reduce every word to its root, so "deploy", "deployed" and "deployment"
# (or "password" and "passwords") count as the same term
def stemmed_words(text):
    return [stemmer.stem(word) for word in base_analyzer(text)]


# Load the set of documents (same documents.csv used by classifier.py)
def load_documents(csv_path):
    df = pd.read_csv(csv_path)
    # For searching we use the title and the body together,
    # because the title also describes what the document is about
    df["content"] = df["title"] + ". " + df["text"]
    return df


# Build the search index: every document becomes a TF-IDF vector
def build_index(df):
    vectorizer = TfidfVectorizer(analyzer=stemmed_words)
    document_vectors = vectorizer.fit_transform(df["content"])
    return vectorizer, document_vectors


# i-iv. Receive a query, vectorize it, compare it with every document
# using cosine similarity and return the most relevant ones
def search(query, vectorizer, document_vectors, df, top_k=3):
    # ii. Convert the query into a TF-IDF vector (same vocabulary as the documents)
    query_vector = vectorizer.transform([query])

    # iii. Cosine similarity between the query and each of the documents
    similarities = cosine_similarity(query_vector, document_vectors).ravel()

    # iv. Sort from most to least similar and keep the top results
    ranking = similarities.argsort()[::-1][:top_k]
    results = []
    for index in ranking:
        if similarities[index] > 0:  # 0 means no word in common
            row = df.iloc[index]
            results.append({
                "id": row["id"],
                "title": row["title"],
                "category": row["category"],
                "doc_type": row["doc_type"],
                "score": similarities[index],
                "text": row["text"],
            })
    return results


def show_results(query, results):
    print(f'\nQuery: "{query}"')
    if not results:
        print("  No relevant documents found (no words in common with the documents).")
        return
    for position, result in enumerate(results, start=1):
        preview = result["text"][:90] + ("..." if len(result["text"]) > 90 else "")
        print(f"  {position}. [{result['score']:.3f}] {result['title']} "
              f"(#{result['id']}, {result['category']}, {result['doc_type']})")
        print(f"     {preview}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="documents.csv")
    parser.add_argument("--query", default=None, help="Question in natural language")
    parser.add_argument("--top", type=int, default=3, help="Number of results to show")
    parser.add_argument("--interactive", action="store_true", help="Type several queries")
    args = parser.parse_args()

    df = load_documents(args.csv)
    vectorizer, document_vectors = build_index(df)
    print(f"Documents indexed: {len(df)}")
    print(f"Vocabulary size (TF-IDF terms): {len(vectorizer.vocabulary_)}")

    # i. Receive a natural language query
    if args.interactive:
        print("Type a question (or press Enter to exit).")
        while True:
            query = input("\nSearch> ").strip()
            if not query:
                break
            show_results(query, search(query, vectorizer, document_vectors, df, args.top))
        return

    if args.query:
        queries = [args.query]
    else:
        queries = [
            "How many vacation days do I get?",
            "What should I do if I receive a suspicious email?",
            "How do we deploy the application with Docker?",
            "When do I have to submit my travel expenses?",
            "How long does support take to answer a customer ticket?",
        ]

    for query in queries:
        show_results(query, search(query, vectorizer, document_vectors, df, args.top))


if __name__ == "__main__":
    main()
