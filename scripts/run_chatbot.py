"""
DataNova Solutions - Chatbot from the command line

Usage (from the repository root):
    python scripts/run_chatbot.py
    python scripts/run_chatbot.py --question "How many vacation days do new employees get?"
    python scripts/run_chatbot.py --interactive

Without arguments it runs a few example questions: normal questions, a question
with synonyms, a follow-up question and an out-of-scope question
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from km.chatbot import answer   # noqa: E402

# (question, uses the previous questions as chat history?)
EXAMPLES = [
    ("How many vacation days do new employees get?", False),
    ("and how many weeks in advance do I have to request them?", True),
    ("What should I do if I receive a suspicious email?", False),
    ("How many hours of training does each employee have per year?", False),
    ("When do employees get paid?", False),
    ("What is the capital of France?", False),
]


def show_answer(question, result, seconds):
    """Print the question, the answer, its sources and the mode"""
    print(f"\nYou: {question}")
    print(f"Bot: {result['answer']}")
    if result["sources"]:
        print("Sources:")
        for source in result["sources"]:
            print(f"  - {source['title']} (#{source['id']}, score {source['score']:.3f})")
    print(f"[mode: {result['mode']}, {seconds:.2f} s]")


def ask(question, history):
    """Ask the chatbot, print the answer and add both turns to the history"""
    start = time.time()
    result = answer(question, chat_history=history)
    show_answer(question, result, time.time() - start)
    history.append({"role": "user", "content": question})
    history.append({"role": "assistant", "content": result["answer"]})


def main():
    parser = argparse.ArgumentParser(description="Ask questions about DataNova's documents")
    parser.add_argument("--question", default=None, help="One question in natural language")
    parser.add_argument("--interactive", action="store_true",
                        help="Chat with several questions (the conversation is remembered)")
    args = parser.parse_args()

    history = []
    if args.interactive:
        print("Type a question (or press Enter to exit)")
        while True:
            question = input("\nYou> ").strip()
            if not question:
                break
            ask(question, history)
        return

    if args.question:
        ask(args.question, history)
        return

    for question, is_follow_up in EXAMPLES:
        if not is_follow_up:
            history = []          
        ask(question, history)


if __name__ == "__main__":
    main()