import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "results/annotations.sqlite"
EVAL = ROOT / "results/final_test_comparison.json"
OUTPUT = ROOT / "results/agent_report.json"

# Simple, transparent classification of task wording.
# This is a heuristic, not a learned action classifier.
ACTION_PATTERNS = [
    ("Object placement", r"\b(put|place|set|stack|insert)\b"),
    ("Object pickup", r"\b(pick|grab|grasp|lift|retrieve)\b"),
    ("Writing / drawing", r"\b(write|draw|sketch)\b"),
    ("Pouring / filling", r"\b(pour|fill|empty)\b"),
    ("Opening / closing", r"\b(open|close|shut)\b"),
    ("Cleaning", r"\b(clean|wipe|wash|scrub)\b"),
    ("Moving / pushing", r"\b(move|push|pull|slide)\b"),
]

def categorize(question):
    text = (question or "").lower()
    for name, pattern in ACTION_PATTERNS:
        if re.search(pattern, text):
            return name
    return "Other / unclassified"

def get_coverage():
    coverage = defaultdict(
        lambda: defaultdict(lambda: {"yes": 0, "no": 0})
    )

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as connection:
        rows = connection.execute(
            "SELECT split, question, answer FROM task_examples"
        )
        for split, question, answer in rows:
            answer = (answer or "").strip().lower()
            if answer in ("yes", "no"):
                category = categorize(question)
                coverage[split][category][answer] += 1

    return {
        split: dict(categories)
        for split, categories in coverage.items()
    }

def analyze():
    coverage = get_coverage()
    examples = json.loads(EVAL.read_text())

    disagreements = []
    errors = []

    for item in examples:
        category = categorize(item.get("question", ""))
        record = {
            "video": item.get("video"),
            "question": item.get("question"),
            "category": category,
            "ground_truth": item.get("expected"),
            "base_prediction": item.get("base_prediction"),
            "lora_prediction": item.get("lora_prediction"),
        }

        if item["base_prediction"] != item["lora_prediction"]:
            disagreements.append(record)

        if not item["lora_correct"]:
            errors.append(record)

    recommendations = []

    train = coverage.get("train", {})

    for category, labels in train.items():
        yes, no = labels["yes"], labels["no"]
        total = yes + no

        if total < 100:
            recommendations.append({
                "category": category,
                "reason": f"Only {total} training examples",
                "action": "Collect more independently labeled task videos."
            })
        elif total and min(yes, no) / total < 0.20:
            minority = "yes" if yes < no else "no"
            recommendations.append({
                "category": category,
                "reason": f"Class imbalance: {yes} yes / {no} no",
                "action": f"Prioritize new {minority}-labeled examples."
            })

    if disagreements:
        recommendations.append({
            "category": "Model regression testing",
            "reason": (
                f"{len(disagreements)} Base/LoRA disagreements "
                f"across {len(examples)} evaluation videos"
            ),
            "action": (
                "Create NEW independently labeled challenge videos "
                "for the affected task categories. Preserve existing "
                "evaluation videos for regression checks."
            )
        })

    recommendations.append({
        "category": "Evaluation quality",
        "reason": f"Only {len(examples)} videos in this benchmark",
        "action": (
            "Build a larger, fresh, unseen evaluation set with "
            "similar-looking successful and unsuccessful actions."
        )
    })

    report = {
        "skill": "task_success",
        "evaluation_videos": len(examples),
        "base_correct": sum(bool(x["base_correct"]) for x in examples),
        "lora_correct": sum(bool(x["lora_correct"]) for x in examples),
        "disagreements": disagreements,
        "lora_errors": errors,
        "dataset_coverage": coverage,
        "recommendations": recommendations,
        "limitations": [
            "Task categories are inferred from question keywords.",
            "Model disagreements do not establish causality.",
            "Eight evaluation clips cannot establish generalization.",
            "Recommendations have not yet been validated experimentally."
        ],
    }

    OUTPUT.write_text(json.dumps(report, indent=2))
    return report

if __name__ == "__main__":
    report = analyze()

    print("\n=== ROBOSKILL AGENT REPORT ===")
    print("Evaluation videos:", report["evaluation_videos"])
    print("Base correct:", report["base_correct"])
    print("LoRA correct:", report["lora_correct"])
    print("Disagreements:", len(report["disagreements"]))

    print("\nTRAINING DATA COVERAGE")
    train = report["dataset_coverage"].get("train", {})
    for category, counts in sorted(train.items()):
        print(
            f"{category}: "
            f"{counts['yes']} yes / {counts['no']} no"
        )

    print("\nRECOMMENDED NEXT ACTIONS")
    for i, recommendation in enumerate(
        report["recommendations"], 1
    ):
        print(
            f"{i}. {recommendation['category']}: "
            f"{recommendation['action']}"
        )

    print("\nSaved:", OUTPUT)
    print("ROBOSKILL AGENT HARNESS COMPLETE")
