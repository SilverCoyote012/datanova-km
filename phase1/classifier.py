"""
DataNova Solutions - Automated document classification prototype
Point 4: TF-IDF + Naive Bayes

Usage:
    python classifier.py
    python classifier.py --csv documents.csv
    python classifier.py --text "Employees must change their password every 90 days"
"""

import argparse

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

RANDOM_STATE = 42


# i. Load the set of sample documents
def load_documents(csv_path):
    df = pd.read_csv(csv_path)
    # We only use the body of the document (column "text")
    df["content"] = df["text"]
    return df


# ii + iii. Vectorize the text with TF-IDF and train Naive Bayes (in one pipeline)
def build_model():
    return make_pipeline(
        TfidfVectorizer(lowercase=True, stop_words="english"),
        MultinomialNB(alpha=0.1),
    )


# Model evaluation
def evaluate(model, df):
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    X, y = df["content"], df["category"]

    # 3-fold cross-validation repeated 10 times (the dataset is small,
    # so the result does not depend on a single split)
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"Cross-validation (3 folds x 10): {scores.mean():.2%} (+/- {scores.std():.2%})")

    # Also a 70/30 split to see the detail per category
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"\n70/30 split -> accuracy: {accuracy_score(y_test, predictions):.2%}\n")
    print(classification_report(y_test, predictions, zero_division=0))

    labels = sorted(y.unique())
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels),
                       index=labels, columns=labels))


# iv. Classify documents into predefined categories
def classify(model, texts):
    probabilities = model.predict_proba(texts)
    classes = model.classes_
    results = []
    for text, probs in zip(texts, probabilities):
        best = probs.argmax()
        results.append((text, classes[best], probs[best]))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="documents.csv")
    parser.add_argument("--text", default=None, help="Text of a new document to classify")
    args = parser.parse_args()

    df = load_documents(args.csv)
    print(f"Documents loaded: {len(df)}")
    print(df["category"].value_counts().to_string(), "\n")

    model = build_model()
    evaluate(model, df)

    # Train with ALL the documents to classify new ones
    model.fit(df["content"], df["category"])

    new_documents = [
        "Employees must change their password every 90 days and use two-factor authentication.",
        "The customer opened a ticket because the mobile app crashes when uploading photos.",
        "The finance team approved the budget for the next quarter and reviewed the invoices.",
        "New developers must create a feature branch and request a code review before merging.",
        "Staff can request vacation days through the HR portal at least two weeks in advance.",
    ]
    if args.text:
        new_documents = [args.text]

    print("\n--- Classification of new documents ---")
    for text, category, probability in classify(model, new_documents):
        print(f"\nText: {text}\n  -> Category: {category} (confidence {probability:.0%})")


if __name__ == "__main__":
    main()
