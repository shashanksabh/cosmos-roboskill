"""Evaluate Base Cosmos vs Past Actions LoRA on reserved test clips."""

import json
import re
import shutil
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parent
MODEL = "nvidia/Cosmos3-Edge"
REV = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"

MANIFEST = ROOT / "results/past_actions_manifest.json"
VIDEOS = ROOT / "data/raw/robovqa/videos"
ADAPTER = ROOT / "results/roboskill_past_actions_lora_v1/best"
OUTPUT = ROOT / "results/past_actions_test_comparison.json"

items = [
    x for x in json.loads(MANIFEST.read_text())
    if x["experiment_split"] == "test"
]

assert len(items) == 20
assert (ADAPTER / "adapter_config.json").is_file()
assert all((VIDEOS / x["video"]).is_file() for x in items)

def normalize(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())

def word_f1(expected, predicted):
    a = Counter(normalize(expected).split())
    b = Counter(normalize(predicted).split())
    overlap = sum((a & b).values())
    if not a or not b or not overlap:
        return 0.0
    precision = overlap / sum(b.values())
    recall = overlap / sum(a.values())
    return 2 * precision * recall / (precision + recall)

print("Loading Cosmos and Past Actions LoRA...", flush=True)

processor = AutoProcessor.from_pretrained(
    MODEL, revision=REV, use_fast=False
)

base = AutoModelForImageTextToText.from_pretrained(
    MODEL,
    revision=REV,
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

model = PeftModel.from_pretrained(
    base,
    str(ADAPTER),
    adapter_name="past_actions",
)
model.eval()

meta = [
    name for name, param in model.named_parameters()
    if param.device.type == "meta"
]
assert not meta, f"Uninitialized parameters: {meta[:5]}"

def generate(inputs):
    with torch.inference_mode():
        tokens = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=48,
        )
    continuation = tokens[
        0, inputs["input_ids"].shape[1]:
    ]
    return processor.tokenizer.decode(
        continuation, skip_special_tokens=True
    ).strip()

predictions = []

for index, item in enumerate(items, 1):
    video = (VIDEOS / item["video"]).resolve()

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "path": str(video)},
            {
                "type": "text",
                "text": (
                    "Watch the video and describe the action "
                    "that just happened in one short sentence.\n"
                    + item["question"]
                ),
            },
        ],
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
            "do_sample_frames": True,
        },
    ).to(model.device, torch.bfloat16)

    with model.disable_adapter():
        base_answer = generate(inputs)

    model.set_adapter("past_actions")
    lora_answer = generate(inputs)

    expected = item["answer"]

    record = {
        "video": item["video"],
        "question": item["question"],
        "action": item["action"],
        "expected": expected,
        "base_prediction": base_answer,
        "lora_prediction": lora_answer,
        "base_word_f1": word_f1(expected, base_answer),
        "lora_word_f1": word_f1(expected, lora_answer),
        "base_exact_match": (
            normalize(expected) == normalize(base_answer)
        ),
        "lora_exact_match": (
            normalize(expected) == normalize(lora_answer)
        ),
        "predictions_differ": (
            normalize(base_answer) != normalize(lora_answer)
        ),
    }

    predictions.append(record)
    OUTPUT.write_text(json.dumps(predictions, indent=2))

    print(f"\n[{index}/20] {item['video']}", flush=True)
    print("Expected:", expected, flush=True)
    print("Base:", base_answer, flush=True)
    print("LoRA:", lora_answer, flush=True)
    print(
        f"F1 Base={record['base_word_f1']:.3f} "
        f"LoRA={record['lora_word_f1']:.3f}",
        flush=True,
    )

def average(key):
    return sum(x[key] for x in predictions) / len(predictions)

print("\n=== FINAL TEST COMPARISON ===")
print("Test videos:", len(predictions))
print("Base mean word F1:", round(average("base_word_f1"), 3))
print("LoRA mean word F1:", round(average("lora_word_f1"), 3))
print("Base exact matches:", sum(x["base_exact_match"] for x in predictions))
print("LoRA exact matches:", sum(x["lora_exact_match"] for x in predictions))
print("Prediction disagreements:", sum(x["predictions_differ"] for x in predictions))
print("Saved:", OUTPUT)
print("Available SSD GiB:", round(shutil.disk_usage(ROOT).free / 1024**3, 2))
print("\nPAST ACTION TEST COMPLETE")
