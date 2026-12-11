import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent
DB = ROOT / "results/annotations.sqlite"
OUTPUT = ROOT / "results/past_actions_manifest.json"
EXISTING = ROOT / "results/task_success_manifest.json"

SEED = 42
TARGETS = {
    "train": 160,
    "dev": 20,
    "test": 20,
}

PATTERN = re.compile(
    r"<task:past_description:freeform>"
    r"\s*(.*?)\s*<PRED>\s*A:\s*(.*?)\s*</PRED>",
    re.DOTALL,
)

rng = random.Random(SEED)

# Preserve existing task-success evaluation clips.
protected = set()
if EXISTING.is_file():
    for item in json.loads(EXISTING.read_text()):
        if item.get("experiment_split") in ("dev", "test"):
            protected.add(Path(item["video"]).name)

records = defaultdict(set)

with sqlite3.connect(
    f"file:{DB.resolve()}?mode=ro", uri=True
) as conn:
    for split, video, raw in conn.execute(
        "SELECT split, video, annotation FROM annotations"
    ):
        if not video:
            continue

        for question, answer in PATTERN.findall(raw or ""):
            answer = " ".join(answer.split()).strip()
            if answer:
                records[(split, Path(video).name)].add(answer)

print("Checking downloadable videos...", flush=True)
remote = {}

for entry in HfApi().list_repo_tree(
    repo_id="Tianli/robovqa",
    repo_type="dataset",
    recursive=True,
):
    if entry.path.lower().endswith(".mp4"):
        remote[Path(entry.path).name] = entry.path

candidates = []

for (split, filename), answers in records.items():
    if split != "train" or filename not in remote:
        continue

    # Avoid ambiguous descriptions and protected evaluation clips.
    if len({a.casefold() for a in answers}) != 1:
        continue
    if filename in protected:
        continue

    answer = sorted(answers)[0]
    verb = answer.lower().split()[0]

    candidates.append({
        "video": filename,
        "remote_path": remote[filename],
        "question": "Q: what just happened?",
        "answer": answer,
        "source_split": split,
        "action": verb,
    })

groups = defaultdict(list)

for item in candidates:
    groups[item["action"]].append(item)

for group in groups.values():
    rng.shuffle(group)

# Sample round-robin across actions to reduce domination by
# the most frequent 'put' and 'place' descriptions.
selected = []

while len(selected) < sum(TARGETS.values()):
    progressed = False

    for action in sorted(
        groups,
        key=lambda a: (-len(groups[a]), a)
    ):
        if groups[action]:
            selected.append(groups[action].pop())
            progressed = True

            if len(selected) == sum(TARGETS.values()):
                break

    if not progressed:
        break

assert len(selected) == 200, (
    f"Only selected {len(selected)} candidates"
)

# Randomize assignment so each action is represented across splits.
rng.shuffle(selected)

manifest = []
cursor = 0

for split, count in TARGETS.items():
    for item in selected[cursor:cursor + count]:
        manifest.append({
            **item,
            "experiment_split": split,
        })
    cursor += count

# Reserve separate original-validation examples where available.
for (split, filename), answers in records.items():
    if split != "validation" or filename not in remote:
        continue
    if len({a.casefold() for a in answers}) != 1:
        continue

    answer = sorted(answers)[0]

    manifest.append({
        "video": filename,
        "remote_path": remote[filename],
        "question": "Q: what just happened?",
        "answer": answer,
        "source_split": "validation",
        "action": answer.lower().split()[0],
        "experiment_split": "source_validation",
    })

assert len({x["video"] for x in manifest}) == len(manifest)
assert not any(
    x["video"] in protected
    for x in manifest
    if x["experiment_split"] == "train"
)

OUTPUT.write_text(json.dumps(manifest, indent=2))

print("\n=== PAST ACTIONS MANIFEST ===")
for split in [*TARGETS, "source_validation"]:
    rows = [
        item for item in manifest
        if item["experiment_split"] == split
    ]
    print(
        f"{split}: {len(rows)} videos, "
        f"{len(set(x['action'] for x in rows))} action verbs"
    )

print("\nACTION DISTRIBUTION")
for action, count in Counter(
    x["action"] for x in manifest
    if x["experiment_split"] == "train"
).most_common(15):
    print(f"{action}: {count}")

print("\nSaved:", OUTPUT)
print("PAST ACTIONS MANIFEST COMPLETE")
