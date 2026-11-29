"""
DataNova Solutions - Analysis of the SIMULATED persona-based usability walkthrough.

This is NOT a test with real users. The rows of persona_responses.csv are answers
that the team assigned to five fictional personas after running the five test
tasks on the app (see persona_walkthrough.md). The result is an estimate used to
find usability problems before the real SUS test; it must never be reported as
a real-user SUS score.

Reads evaluation/usability/persona_responses.csv and saves
evaluation/results/usability_persona_metrics.json.

Usage (from the root of the repository):
    python evaluation/usability/analyze_personas.py
"""

import json
from pathlib import Path

import pandas as pd

from analyze_sus import QUESTIONS, TASKS, interpret, sus_score

ROOT = Path(__file__).resolve().parent.parent.parent
INPUT_PATH = ROOT / "evaluation" / "usability" / "persona_responses.csv"
OUTPUT_PATH = ROOT / "evaluation" / "results" / "usability_persona_metrics.json"


def main():
    df = pd.read_csv(INPUT_PATH)
    df["participant"] = df["persona"]
    df["sus"] = df.apply(sus_score, axis=1)
    mean = float(df["sus"].mean())
    success = df[[f"{t}_success" for t in TASKS]].astype(int)
    metrics = {
        "type": "simulated persona-based walkthrough (not real users)",
        "personas": int(len(df)),
        "sus_estimate": {
            "mean": round(mean, 2),
            "std": round(float(df["sus"].std(ddof=1)), 2),
            "min": float(df["sus"].min()),
            "max": float(df["sus"].max()),
            "interpretation": interpret(mean),
            "per_persona": {f"{r.persona} {r.name} ({r.area})": float(r.sus) for r in df.itertuples()},
        },
        "task_success_estimate": {t: round(float(success[f"{t}_success"].mean()), 2) for t in TASKS},
        "overall_task_success_estimate": round(float(success.values.mean()), 4),
        "task_times": "not measured (no real participants)",
        "improvements": [str(x) for x in df["improve"]],
    }
    OUTPUT_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print("SIMULATED personas, not real users")
    print(f"SUS estimate: {mean:.1f} / 100 ({interpret(mean)})")
    for name, score in metrics["sus_estimate"]["per_persona"].items():
        print(f"  {name}: {score}")
    print(f"Task success estimate: {metrics['overall_task_success_estimate']:.0%}")
    print(f"Saved: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
