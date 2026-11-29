"""
DataNova Solutions - Analysis of the usability test (SUS + tasks).

Reads evaluation/usability/sus_responses.csv (one row per real participant) and
saves evaluation/results/usability_metrics.json.

Columns of sus_responses.csv:
    participant            anonymous code (P1, P2, ...)
    profile                e.g. "student", "office worker"
    Q1 ... Q10             SUS answers from 1 to 5
    T1_success ... T5_success   1 = completed, 0 = not completed
    T1_seconds ... T5_seconds   time of the task in seconds
    liked, improve         answers to the open questions

Usage (from the root of the repository):
    python evaluation/usability/analyze_sus.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
RESPONSES_PATH = ROOT / "evaluation" / "usability" / "sus_responses.csv"
OUTPUT_PATH = ROOT / "evaluation" / "results" / "usability_metrics.json"
QUESTIONS = [f"Q{i}" for i in range(1, 11)]
TASKS = [f"T{i}" for i in range(1, 6)]
MIN_PARTICIPANTS = 5


def sus_score(row):
    """SUS score (0-100) of one participant."""
    total = 0
    for i, question in enumerate(QUESTIONS, start=1):
        answer = int(row[question])
        if not 1 <= answer <= 5:
            raise ValueError(f"{row['participant']}: {question} must be between 1 and 5")
        total += (answer - 1) if i % 2 == 1 else (5 - answer)  # odd: positive, even: negative
    return total * 2.5


def interpret(score):
    """Adjective for a SUS score (Bangor et al., 2008; Sauro, 2011)."""
    if score > 80.3:
        return "Excellent"
    if score >= 68:
        return "Good (above average)"
    if score >= 51:
        return "OK (below average)"
    return "Poor"


def main(path=RESPONSES_PATH):
    df = pd.read_csv(path)
    if df.empty:
        print(f"{path.name} has no responses yet. Apply the test to real participants first.")
        sys.exit(1)

    df["sus"] = df.apply(sus_score, axis=1)
    mean = float(df["sus"].mean())

    tasks = {}
    for task in TASKS:
        success = df[f"{task}_success"].astype(int)
        completed_times = df.loc[success == 1, f"{task}_seconds"]
        tasks[task] = {
            "success_rate": round(float(success.mean()), 4),
            "completed": int(success.sum()),
            "mean_seconds_completed": round(float(completed_times.mean()), 1) if len(completed_times) else None,
        }
    overall_success = float(df[[f"{task}_success" for task in TASKS]].astype(int).values.mean())

    metrics = {
        "participants": int(len(df)),
        "enough_participants": bool(len(df) >= MIN_PARTICIPANTS),
        "sus": {
            "mean": round(mean, 2),
            "std": round(float(df["sus"].std(ddof=1)), 2) if len(df) > 1 else 0.0,
            "min": float(df["sus"].min()),
            "max": float(df["sus"].max()),
            "interpretation": interpret(mean),
            "per_participant": dict(zip(df["participant"], df["sus"].astype(float))),
            "mean_per_question": {q: round(float(df[q].mean()), 2) for q in QUESTIONS},
        },
        "tasks": tasks,
        "overall_task_success_rate": round(overall_success, 4),
        "open_answers": {
            "liked": [str(x) for x in df.get("liked", pd.Series(dtype=str)).dropna()],
            "improve": [str(x) for x in df.get("improve", pd.Series(dtype=str)).dropna()],
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Participants: {len(df)}")
    if len(df) < MIN_PARTICIPANTS:
        print(f"WARNING: fewer than {MIN_PARTICIPANTS} participants; the result is not reliable yet.")
    print(f"SUS score: {mean:.1f} / 100 ({interpret(mean)})")
    for task, result in tasks.items():
        time_text = f", {result['mean_seconds_completed']} s on average" if result["mean_seconds_completed"] else ""
        print(f"  {task}: {result['success_rate']:.0%} completed{time_text}")
    print(f"Overall task success: {overall_success:.0%}")
    print(f"Saved: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
