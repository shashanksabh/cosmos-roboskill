import json
import shutil
from pathlib import Path

import av
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/past_actions_manifest.json"
VIDEO_DIR = ROOT / "data/raw/robovqa/videos"
REPORT = ROOT / "results/past_actions_download_report.json"

VIDEO_DIR.mkdir(parents=True, exist_ok=True)

items = json.loads(MANIFEST.read_text())

status = []
downloaded = 0
reused = 0
failed = 0


def verify_video(path):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            return frame.width > 0 and frame.height > 0
    return False


for index, item in enumerate(items, 1):
    name = Path(item["video"]).name
    target = VIDEO_DIR / name
    existed = target.is_file()

    try:
        if existed:
            if not verify_video(target):
                raise ValueError("Existing video could not be decoded")
            reused += 1
        else:
            cached = hf_hub_download(
                repo_id="Tianli/robovqa",
                repo_type="dataset",
                filename=item["remote_path"],
            )

            shutil.copy2(cached, target)

            if not verify_video(target):
                target.unlink(missing_ok=True)
                raise ValueError("Downloaded video could not be decoded")

            downloaded += 1

        result = "ready"

    except Exception as error:
        failed += 1
        result = f"failed: {error}"

    status.append({
        "video": name,
        "split": item["experiment_split"],
        "status": result,
    })

    if index % 10 == 0 or index == len(items):
        print(
            f"{index}/{len(items)} checked | "
            f"{downloaded} downloaded | "
            f"{reused} reused | "
            f"{failed} failed",
            flush=True,
        )

REPORT.write_text(json.dumps(status, indent=2))

print("\n=== PAST ACTION VIDEO DOWNLOAD ===")
print("Selected videos:", len(items))
print("New downloads:", downloaded)
print("Already available:", reused)
print("Failures:", failed)

print("Report:", REPORT)
print("PAST ACTION DOWNLOAD COMPLETE")
