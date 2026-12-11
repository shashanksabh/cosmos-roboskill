import json
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO = "Tianli/robovqa"

targets = {
    "10000025344605353401.mp4",
    "10001646062959321964.mp4",
}

found = {}
errors = []
Path("results").mkdir(exist_ok=True)

for split, total in [("val", 21), ("train", 160)]:
    for i in range(total):
        filename = f"json/{split}/data-{i:05d}-of-{total:05d}.json"

        print(f"Scanning {filename}", flush=True)

        try:
            path = hf_hub_download(
                repo_id=REPO,
                repo_type="dataset",
                filename=filename,
                local_dir="data/raw/robovqa",
            )

            with open(path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    row = json.loads(line)
                    video = row.get("video")

                    if video in targets:
                        found[video] = {
                            "split": split,
                            "uid": row.get("uid"),
                            "text": row.get("text"),
                            "source": filename,
                        }

                        print(f"\nFOUND: {video}")
                        print("SPLIT:", split)
                        print("ANNOTATION:")
                        print(row.get("text", "")[:4000])
                        print()

        except Exception as e:
            errors.append(filename)
            print("ERROR:", type(e).__name__, str(e)[:150])

        Path("results/verified_annotations.json").write_text(
            json.dumps(found, indent=2)
        )

        if targets.issubset(found):
            break

    if targets.issubset(found):
        break

print("\n=== FINAL RESULTS ===")
for video in sorted(targets):
    print(video, "FOUND" if video in found else "NOT FOUND")

print("Files with errors:", len(errors))
print("Saved: results/verified_annotations.json")
print("SEARCH COMPLETE")
