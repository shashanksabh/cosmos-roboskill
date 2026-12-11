import json
import re
import torch
from pathlib import Path
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

MODEL = "nvidia/Cosmos3-Edge"
REV = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"

adapter_dir = Path("results/roboskill_lora_v1/best")
assert (adapter_dir / "adapter_config.json").is_file(), (
    "Best LoRA checkpoint not found"
)

manifest = json.loads(
    Path("results/task_success_manifest.json").read_text()
)
items = [x for x in manifest if x["experiment_split"] == "test"]
assert len(items) == 8

print("=== LOADING COSMOS + BEST LORA ===", flush=True)

processor = AutoProcessor.from_pretrained(
    MODEL, revision=REV, use_fast=False
)

base = AutoModelForImageTextToText.from_pretrained(
    MODEL,
    revision=REV,
    dtype=torch.bfloat16,
    device_map="auto"
)

model = PeftModel.from_pretrained(
    base, str(adapter_dir)
)
model.eval()

results = []

for i, item in enumerate(items, 1):
    video = (
        Path("data/raw/robovqa/videos") / item["video"]
    ).resolve()

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "path": str(video)},
            {
                "type": "text",
                "text": (
                    "Watch the video and answer yes or no "
                    "based on whether the specified task "
                    "was completed.\n" + item["question"]
                )
            }
        ]
    }]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
        processor_kwargs={
            "fps": 0.5,
            "do_sample_frames": True
        }
    ).to(base.device, torch.bfloat16)

    assert "pixel_values_videos" in inputs

    def predict():
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=16,
                do_sample=False
            )

        new_tokens = output[0, inputs["input_ids"].shape[1]:]
        raw = processor.tokenizer.decode(
            new_tokens, skip_special_tokens=True
        ).strip()

        match = re.match(
            r"^(?:answer\s*:\s*)?(yes|no)\b",
            raw,
            flags=re.IGNORECASE
        )

        return match.group(1).lower() if match else "unknown"

    # Disable LoRA to obtain the base Cosmos prediction.
    with model.disable_adapter():
        base_answer = predict()

    # Enable the trained LoRA adapter.
    lora_answer = predict()

    results.append({
        "video": item["video"],
        "question": item["question"],
        "expected": item["answer"],
        "base_prediction": base_answer,
        "lora_prediction": lora_answer,
        "base_correct": base_answer == item["answer"],
        "lora_correct": lora_answer == item["answer"]
    })

    print(
        f"[{i}/8] actual={item['answer']} "
        f"base={base_answer} "
        f"lora={lora_answer}",
        flush=True
    )

out = Path("results/final_test_comparison.json")
out.write_text(json.dumps(results, indent=2))

base_correct = sum(x["base_correct"] for x in results)
lora_correct = sum(x["lora_correct"] for x in results)

print("\n=== FINAL TEST RESULTS ===")
print(f"Base Cosmos: {base_correct}/8 ({base_correct/8:.1%})")
print(f"LoRA Cosmos: {lora_correct}/8 ({lora_correct/8:.1%})")
print("Difference:", lora_correct - base_correct, "videos")

print("\n=== BY LABEL ===")
for label in ["yes", "no"]:
    subset = [x for x in results if x["expected"] == label]
    b = sum(x["base_correct"] for x in subset)
    l = sum(x["lora_correct"] for x in subset)
    print(f"{label}: base={b}/{len(subset)} "
          f"lora={l}/{len(subset)}")

print("\nSaved:", out)
print("FINAL TEST COMPARISON COMPLETE")
