"""
DataNova Solutions - Evaluation of the document classifier.

Compares the four models of km/classifier.py with the same evaluation and
saves everything in evaluation/results/:

    classification_metrics.json       all the numbers (used by the app, the report and the slides)
    classification_model_comparison.png
    classification_confusion_matrix.png

Evaluation:
  * Phase I reference: Phase I model on the original 30 documents, 3 folds x 10
    (reproduces the 86.67% of the progress report).
  * Main comparison: the 50 documents, stratified 5-fold cross-validation repeated
    10 times (each fold has 2 documents per area in the test part).
    Metrics: accuracy, macro precision, macro recall and macro F1.
  * Best model = highest macro F1. For it and for the baseline we also report
    precision / recall / F1 per area and the confusion matrix, using the
    out-of-fold predictions of the 10 repetitions (500 predictions in total).

Usage (from the root of the repository):
    python evaluation/evaluate_classification.py
"""

import json
import sys
import time
import warnings
from pathlib import Path

from sklearn.exceptions import UndefinedMetricWarning

# With only 2 test documents per area in each fold, a model sometimes predicts no
# document of one area; scikit-learn then counts that precision as 0 and warns.
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate

from km.classifier import (MODEL_DESCRIPTIONS, RANDOM_STATE, build_model,
                           embeddings_available)
from km.data import CATEGORIES, PROJECT_ROOT, load_documents

RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
N_SPLITS, N_REPEATS = 5, 10
SCORING = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

# Same five example texts as Phase I + the text that had only 37% confidence there
EXAMPLES = [
    "Employees must change their password every 90 days and use two-factor authentication.",
    "The customer opened a ticket because the mobile app crashes when uploading photos.",
    "The finance team approved the budget for the next quarter and reviewed the invoices.",
    "New developers must create a feature branch and request a code review before merging.",
    "Staff can request vacation days through the HR portal at least two weeks in advance.",
    "The security team found a virus on a laptop and isolated it from the network.",
]

# Colors (validated reference palette): chart surface, ink and blue ramp
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, BLUE_LIGHT = "#2a78d6", "#86b6ef"


def summarize(scores):
    """Mean and standard deviation of every metric of cross_validate()."""
    return {metric: {"mean": round(float(scores[f"test_{metric}"].mean()), 4),
                     "std": round(float(scores[f"test_{metric}"].std()), 4)}
            for metric in SCORING}


def out_of_fold_predictions(model, X, y):
    """Out-of-fold predictions for the 10 repetitions.

    Returns the row position of each prediction, the actual and predicted
    areas, and the confidence (highest probability) of each prediction.
    """
    positions, y_true, y_pred, confidence = [], [], [], []
    for repeat in range(N_REPEATS):
        folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE + repeat)
        for train, test in folds.split(X, y):
            fitted = clone(model).fit(X.iloc[train], y.iloc[train])
            probabilities = fitted.predict_proba(X.iloc[test])
            positions.extend(test)
            y_true.extend(y.iloc[test])
            y_pred.extend(fitted.classes_[probabilities.argmax(axis=1)])
            confidence.extend(probabilities.max(axis=1))
    return np.array(positions), y_true, y_pred, np.array(confidence)


def per_class_report(y_true, y_pred):
    report = classification_report(y_true, y_pred, labels=CATEGORIES, output_dict=True, zero_division=0)
    return {label: {"precision": round(report[label]["precision"], 4),
                    "recall": round(report[label]["recall"], 4),
                    "f1": round(report[label]["f1-score"], 4)}
            for label in CATEGORIES}


def plot_model_comparison(results, path):
    names = [name for name in results if results[name]["status"] == "ok"]
    labels = [MODEL_DESCRIPTIONS[name].replace(" (Phase I baseline)", "\n(Phase I baseline)")
              .replace(" (calibrated)", "\n(calibrated)").replace(" + Logistic", "\n+ Logistic")
              for name in names]
    means = [results[name]["cv"]["f1_macro"]["mean"] * 100 for name in names]
    stds = [results[name]["cv"]["f1_macro"]["std"] * 100 for name in names]

    fig, ax = plt.subplots(figsize=(8, 0.9 * len(names) + 1.4), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    positions = np.arange(len(names))[::-1]
    ax.barh(positions, means, height=0.55, color=BLUE, xerr=stds,
            error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
    for position, mean, std in zip(positions, means, stds):
        ax.text(mean + std + 1.2, position, f"{mean:.1f}%", va="center", color=INK, fontsize=10)
    ax.set_yticks(positions, labels, color=INK, fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], color=INK_2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.set_title("Macro F1 by model (5-fold CV x 10, 50 documents; bars show +/- 1 std)",
                 color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion_matrix(matrix, title, path):
    # Rows normalized: each row shows how the documents of one area were predicted
    row_share = matrix / matrix.sum(axis=1, keepdims=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "blues", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, ax = plt.subplots(figsize=(7.2, 6), facecolor=SURFACE)
    ax.imshow(row_share, cmap=cmap, vmin=0, vmax=1)
    short = ["HR", "Software Dev.", "IT Security", "Cust. Support", "Finance"]
    ax.set_xticks(range(5), short, color=INK, fontsize=9)
    ax.set_yticks(range(5), short, color=INK, fontsize=9)
    ax.set_xlabel("Predicted area", color=INK_2)
    ax.set_ylabel("Actual area", color=INK_2)
    for i in range(5):
        for j in range(5):
            share = row_share[i, j]
            ax.text(j, i, f"{share:.0%}\n({matrix[i, j]})", ha="center", va="center", fontsize=9,
                    color="#ffffff" if share > 0.55 else INK)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_documents()
    X, y = df["text"], df["category"]
    print(f"Documents: {len(df)} ({', '.join(f'{c}: {n}' for c, n in y.value_counts().sort_index().items())})")

    # 1. Phase I reference (original 30 documents, original evaluation)
    phase1 = df[df["id"] <= 30]
    cv3 = RepeatedStratifiedKFold(n_splits=3, n_repeats=10, random_state=RANDOM_STATE)
    phase1_scores = summarize(cross_validate(build_model("tfidf_nb"), phase1["text"], phase1["category"],
                                             cv=cv3, scoring=SCORING))
    print(f"\nPhase I reference (30 docs, 3-fold x 10, TF-IDF + NB): "
          f"accuracy {phase1_scores['accuracy']['mean']:.2%} (+/- {phase1_scores['accuracy']['std']:.2%})")

    # 2. Main comparison on the 50 documents
    cv5 = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    results = {}
    print(f"\nModel comparison (50 docs, {N_SPLITS}-fold x {N_REPEATS}):")
    for name in MODEL_DESCRIPTIONS:
        if name == "embeddings_logreg" and not embeddings_available():
            results[name] = {"status": "not_run",
                             "reason": "sentence-transformers is not installed"}
            print(f"  {MODEL_DESCRIPTIONS[name]:<62} not run (sentence-transformers not installed)")
            continue
        try:
            start = time.time()
            scores = cross_validate(build_model(name), X, y, cv=cv5, scoring=SCORING)
            results[name] = {"status": "ok", "description": MODEL_DESCRIPTIONS[name],
                             "cv": summarize(scores), "seconds": round(time.time() - start, 1)}
            cv = results[name]["cv"]
            print(f"  {MODEL_DESCRIPTIONS[name]:<62} acc {cv['accuracy']['mean']:.2%}  "
                  f"P {cv['precision_macro']['mean']:.2%}  R {cv['recall_macro']['mean']:.2%}  "
                  f"F1 {cv['f1_macro']['mean']:.2%} (+/- {cv['f1_macro']['std']:.2%})")
        except Exception as error:  # e.g. the embedding model cannot be downloaded
            results[name] = {"status": "error", "reason": f"{type(error).__name__}: {error}"[:300]}
            print(f"  {MODEL_DESCRIPTIONS[name]:<62} ERROR: {results[name]['reason'][:120]}")

    ok = [name for name in results if results[name]["status"] == "ok"]

    def rank(name):
        cv = results[name]["cv"]
        return (cv["f1_macro"]["mean"], cv["accuracy"]["mean"])

    best = max(ok, key=rank)
    best_tfidf = max([name for name in ok if name.startswith("tfidf")], key=rank)
    print(f"\nBest model: {MODEL_DESCRIPTIONS[best]}")

    # 3. Per-area metrics, confusion matrix and confidence (baseline vs best)
    detail = {}
    for name in dict.fromkeys(["tfidf_nb", best]):
        positions, y_true, y_pred, confidence = out_of_fold_predictions(build_model(name), X, y)
        matrix = confusion_matrix(y_true, y_pred, labels=CATEGORIES)
        correct = np.array(y_true) == np.array(y_pred)
        detail[name] = {
            "per_class": per_class_report(y_true, y_pred),
            "confusion_matrix": {"labels": CATEGORIES, "matrix": matrix.tolist(),
                                 "note": "rows = actual, columns = predicted; out-of-fold predictions "
                                         f"of {N_REPEATS} repetitions x {len(df)} documents"},
            "mean_confidence": round(float(confidence.mean()), 4),
            "mean_confidence_correct": round(float(confidence[correct].mean()), 4),
            "share_predictions_below_50pct_confidence": round(float((confidence < 0.5).mean()), 4),
        }
        if name == best:
            plot_confusion_matrix(matrix, f"Confusion matrix - {MODEL_DESCRIPTIONS[name]}\n"
                                          f"(out-of-fold, {N_REPEATS} x {len(df)} predictions; % of each actual area)",
                                  RESULTS_DIR / "classification_confusion_matrix.png")
        # Documents that were misclassified in at least half of the repetitions
        wrong = np.array(y_true) != np.array(y_pred)
        hard = []
        for position in sorted(set(positions[wrong])):
            mask = positions == position
            errors = int(wrong[mask].sum())
            if errors >= N_REPEATS / 2:
                predicted = [p for p, w in zip(np.array(y_pred)[mask], wrong[mask]) if w]
                hard.append({"id": int(df["id"].iloc[position]), "title": df["title"].iloc[position],
                             "actual": df["category"].iloc[position],
                             "most_common_prediction": max(set(predicted), key=predicted.count),
                             "errors_out_of_10": errors})
        detail[name]["frequently_misclassified"] = hard
        print(f"\n{MODEL_DESCRIPTIONS[name]} - per area (out-of-fold):")
        print(classification_report(y_true, y_pred, labels=CATEGORIES, zero_division=0, digits=3))
        print(f"  mean confidence: {detail[name]['mean_confidence']:.1%}   "
              f"predictions below 50% confidence: {detail[name]['share_predictions_below_50pct_confidence']:.1%}")

    # 4. Example classifications with the final model vs the Phase I model (trained on all 50 docs)
    final_model = build_model(best).fit(X, y)
    baseline_model = build_model("tfidf_nb").fit(X, y)
    examples = []
    print("\nExamples (trained on all 50 documents):")
    for text in EXAMPLES:
        row = {"text": text}
        for key, model in [("final", final_model), ("phase1_model", baseline_model)]:
            probabilities = model.predict_proba([text])[0]
            row[key] = {"category": model.classes_[probabilities.argmax()],
                        "confidence": round(float(probabilities.max()), 4)}
        examples.append(row)
        print(f"  {text[:70]:<70} -> {row['final']['category']} ({row['final']['confidence']:.0%}); "
              f"Phase I model: {row['phase1_model']['category']} ({row['phase1_model']['confidence']:.0%})")

    plot_model_comparison(results, RESULTS_DIR / "classification_model_comparison.png")

    metrics = {
        "dataset": {"documents": len(df), "per_category": y.value_counts().sort_index().to_dict(),
                    "input": "text column only (the category is inferred from the content)"},
        "evaluation": f"Repeated stratified {N_SPLITS}-fold cross-validation x {N_REPEATS} "
                      f"(random_state={RANDOM_STATE})",
        "phase1_reference": {"documents": 30, "evaluation": "3-fold x 10",
                             "model": MODEL_DESCRIPTIONS["tfidf_nb"], "cv": phase1_scores},
        "models": results,
        "best_model": best,
        "best_model_description": MODEL_DESCRIPTIONS[best],
        "best_tfidf_model": best_tfidf,
        "detail": detail,
        "examples": examples,
        "figures": ["classification_model_comparison.png", "classification_confusion_matrix.png"],
    }
    path = RESULTS_DIR / "classification_metrics.json"
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {path.relative_to(PROJECT_ROOT)} and the two PNG figures")


if __name__ == "__main__":
    main()
