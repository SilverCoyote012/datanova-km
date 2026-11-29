"""
DataNova Solutions - Classify documents from the command line.

Usage (from the root of the repository):
    python scripts/run_classifier.py
    python scripts/run_classifier.py --text "The security team found a virus on a laptop"
    python scripts/run_classifier.py --model tfidf_nb --text "..."

The final model is the best one of the last evaluation
(python evaluation/evaluate_classification.py).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from km import classifier
from km.data import load_documents

EXAMPLES = [
    "Employees must change their password every 90 days and use two-factor authentication.",
    "The customer opened a ticket because the mobile app crashes when uploading photos.",
    "The finance team approved the budget for the next quarter and reviewed the invoices.",
    "New developers must create a feature branch and request a code review before merging.",
    "Staff can request vacation days through the HR portal at least two weeks in advance.",
]


def main():
    parser = argparse.ArgumentParser(description="Classify a text into one of DataNova's five areas")
    parser.add_argument("--text", help="Text of a new document to classify")
    parser.add_argument("--model", choices=list(classifier.MODEL_DESCRIPTIONS),
                        help="Use a specific model instead of the selected final model")
    args = parser.parse_args()

    model_name = args.model or classifier.selected_model_name()
    df = load_documents()
    print(f"Documents used for training: {len(df)}")
    print(f"Model: {classifier.MODEL_DESCRIPTIONS[model_name]}")

    for text in [args.text] if args.text else EXAMPLES:
        result = classifier.classify_text(text, model_name)
        print(f"\nText: {text}")
        print(f"  -> Category: {result['category']} (confidence {result['confidence']:.0%})")
        second, probability = list(result["probabilities"].items())[1]
        print(f"     Second option: {second} ({probability:.0%})")


if __name__ == "__main__":
    main()
