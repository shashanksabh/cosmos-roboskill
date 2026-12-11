import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

API = "https://datasets-server.huggingface.co"
REPO = "Tianli/robovqa"

videos = [
    "16817431784783565478.mp4",
    "10000025344605353401.mp4",
    "10001646062959321964.mp4",
]

def fetch(endpoint, **params):
    url = f"{API}/{endpoint}?{urlencode(params)}"
    with urlopen(url, timeout=30) as response:
        return json.load(response)

print("=== DATASET SPLITS ===", flush=True)

info = fetch("splits", dataset=REPO)
splits = info.get("splits", [])

for s in splits:
    print(s["config"], s["split"])

found = []

for video in videos:
    print(f"\n=== {video} ===", flush=True)
    matches = []

    for s in splits:
        try:
            data = fetch(
                "filter",
                dataset=REPO,
                config=s["config"],
                split=s["split"],
                where=f'"video" = \'{video}\'',
                length=20,
            )

            if data.get("partial"):
                print("WARNING: Partial dataset index")

            for item in data.get("rows", []):
                row = item["row"]
                if row.get("video") == video:
                    matches.append({
                        "video": video,
                        "split": s["split"],
                        "uid": row.get("uid"),
                        "text": row.get("text"),
                    })
        except Exception as e:
            print("Lookup issue:", s["split"], str(e)[:160])

    if matches:
        for match in matches:
            print("SPLIT:", match["split"])
            print("ANNOTATION:", match["text"][:1200])
    else:
        print("No annotation retrieved; status UNVERIFIED")

    found.extend(matches)

Path("results").mkdir(exist_ok=True)
Path("results/annotations_found.json").write_text(
    json.dumps(found, indent=2)
)

print("\n=== LOOKUP COMPLETE ===")
print("Matched annotations:", len(found))
