"""Three-epoch, video-grounded LoRA SFT for Cosmos 3 Edge on RoboVQA.

Run from ~/cosmos-roboskill with its .venv active:
    python train_roboskill_lora.py
"""
import json
import random
import re
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "nvidia/Cosmos3-Edge"
REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"
SEED = 42
EPOCHS = 3
LEARNING_RATE = 1e-4

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "results/task_success_manifest.json"
VIDEO_DIR = ROOT / "data/raw/robovqa/videos"
OUTPUT = ROOT / "results/roboskill_lora_v1"
OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)
items = json.loads(MANIFEST.read_text())
train_items = [x for x in items if x["experiment_split"] == "train"]
dev_items = [x for x in items if x["experiment_split"] == "dev"]
test_items = [x for x in items if x["experiment_split"] == "test"]
assert (len(train_items), len(dev_items), len(test_items)) == (48, 8, 8)
assert len({x["video"] for x in items}) == len(items), "Duplicate video IDs"
assert all((VIDEO_DIR / x["video"]).is_file() for x in items), "Missing MP4"

config = {
    "model": MODEL_ID, "revision": REVISION, "seed": SEED,
    "epochs": EPOCHS, "learning_rate": LEARNING_RATE,
    "batch_size": 1, "lora_rank": 8, "lora_alpha": 16,
    "video_fps": 0.5, "train_videos": len(train_items),
    "dev_videos": len(dev_items),
    "selection_metric": "lowest development cross-entropy loss",
}
(OUTPUT / "run_config.json").write_text(json.dumps(config, indent=2))

print("=== LOADING COSMOS 3 EDGE ===", flush=True)
processor = AutoProcessor.from_pretrained(
    MODEL_ID, revision=REVISION, use_fast=False
)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID, revision=REVISION,
    dtype=torch.bfloat16, device_map="auto"
)
targets = [
    name for name, module in model.named_modules()
    if isinstance(module, torch.nn.Linear)
    and "language_model" in name
    and "self_attn" in name
    and name.endswith((".q_proj", ".v_proj"))
    and "vision" not in name
]
assert len(targets) == 56, f"Unexpected attention projections: {len(targets)}"
model = get_peft_model(
    model,
    LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.0,
        target_modules=targets, bias="none",
    ),
    adapter_name="default",
)
assert all(
    "lora_" in name for name, p in model.named_parameters() if p.requires_grad
), "Unexpected pretrained weights are trainable"
model.print_trainable_parameters()
optimizer = torch.optim.AdamW(
    (p for p in model.parameters() if p.requires_grad), lr=LEARNING_RATE
)

COMMON = dict(
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,
    processor_kwargs={"fps": 0.5, "do_sample_frames": True},
)
INSTRUCTION = (
    "Watch the video and answer yes or no based on whether "
    "the specified task was completed.\n"
)


def encode(item, with_answer):
    video = (VIDEO_DIR / item["video"]).resolve()
    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "path": str(video)},
            {"type": "text", "text": INSTRUCTION + item["question"]},
        ],
    }]
    if with_answer:
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": item["answer"]}],
        })
    return processor.apply_chat_template(
        messages, add_generation_prompt=not with_answer, **COMMON
    )


def prepared_example(item):
    prompt = encode(item, with_answer=False)
    full = encode(item, with_answer=True)
    n = prompt["input_ids"].shape[1]
    assert torch.equal(
        full["input_ids"][0, :n], prompt["input_ids"][0]
    ), f"Prompt mismatch: {item['video']}"
    assert "pixel_values_videos" in full, "Video tensors missing"
    labels = full["input_ids"].clone()
    labels[:, :n] = -100
    assert (labels != -100).sum().item() > 0
    return prompt, full, labels


def evaluate(epoch):
    model.eval()
    total_loss = 0.0
    predictions = []
    with torch.inference_mode():
        for item in dev_items:
            prompt, full, labels = prepared_example(item)
            input_full = full.to(model.device, torch.bfloat16)
            output = model(
                **input_full, labels=labels.to(model.device), use_cache=False
            )
            loss_value = float(output.loss)
            assert torch.isfinite(output.loss).item()
            total_loss += loss_value

            input_prompt = prompt.to(model.device, torch.bfloat16)
            generated = model.generate(
                **input_prompt, do_sample=False, max_new_tokens=16
            )
            continuation = generated[0, input_prompt["input_ids"].shape[1]:]
            raw = processor.tokenizer.decode(
                continuation, skip_special_tokens=True
            ).strip()
            cleaned = re.sub(r"^answer\s*:\s*", "", raw, flags=re.I).strip()
            match = re.match(r"^(yes|no)\b", cleaned, flags=re.I)
            pred = match.group(1).lower() if match else "unknown"
            predictions.append({
                "video": item["video"], "expected": item["answer"],
                "predicted": pred, "raw_output": raw,
                "correct": pred == item["answer"],
                "loss": loss_value,
            })
            del prompt, full, labels, input_full, output, input_prompt, generated

    avg_loss = total_loss / len(dev_items)
    correct = sum(p["correct"] for p in predictions)
    (OUTPUT / f"dev_predictions_epoch_{epoch:02d}.json").write_text(
        json.dumps(predictions, indent=2)
    )
    model.train()
    return avg_loss, correct


print("\n=== TRAINING: THREE EPOCHS ===", flush=True)
model.train()
torch.cuda.reset_peak_memory_stats()
all_steps = []
epoch_metrics = []
best_val_loss = float("inf")
best_epoch = None

for epoch in range(1, EPOCHS + 1):
    epoch_items = train_items.copy()
    random.shuffle(epoch_items)
    epoch_losses = []
    print(f"\n=== EPOCH {epoch}/{EPOCHS} ===", flush=True)
    for index, item in enumerate(epoch_items, 1):
        prompt, full, labels = prepared_example(item)
        inputs = full.to(model.device, torch.bfloat16)
        optimizer.zero_grad(set_to_none=True)
        output = model(
            **inputs, labels=labels.to(model.device), use_cache=False
        )
        loss = output.loss
        assert torch.isfinite(loss).item(), f"Nonfinite loss: {item['video']}"
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            (p for p in model.parameters() if p.requires_grad), 1.0
        )
        assert torch.isfinite(grad_norm).item(), "Nonfinite gradients"
        optimizer.step()

        loss_value = float(loss.detach())
        epoch_losses.append(loss_value)
        all_steps.append({
            "epoch": epoch, "step_in_epoch": index,
            "video": item["video"], "answer": item["answer"],
            "training_loss": loss_value, "gradient_norm": float(grad_norm),
        })
        print(
            f"Epoch {epoch} [{index:02d}/48] "
            f"label={item['answer']} loss={loss_value:.4f} "
            f"grad={float(grad_norm):.3f}", flush=True
        )
        del prompt, full, labels, inputs, output, loss

    checkpoint = OUTPUT / f"epoch_{epoch:02d}"
    model.save_pretrained(checkpoint)
    print(f"Saved adapter: {checkpoint}", flush=True)

    print(f"Evaluating epoch {epoch} on 8 development videos...", flush=True)
    val_loss, val_correct = evaluate(epoch)
    mean_train = sum(epoch_losses) / len(epoch_losses)
    epoch_metrics.append({
        "epoch": epoch,
        "mean_training_loss": mean_train,
        "mean_validation_loss": val_loss,
        "dev_correct": val_correct,
        "dev_accuracy": val_correct / len(dev_items),
    })
    print(
        f"EPOCH {epoch} RESULTS: train_loss={mean_train:.4f} "
        f"dev_loss={val_loss:.4f} "
        f"dev_accuracy={val_correct}/8 ({val_correct/8:.0%})",
        flush=True,
    )
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_epoch = epoch
        model.save_pretrained(OUTPUT / "best")
        print(f"New best adapter: epoch {epoch}", flush=True)

    (OUTPUT / "training_history.json").write_text(
        json.dumps({"steps": all_steps, "epochs": epoch_metrics}, indent=2)
    )

print("\n=== FINAL SUMMARY ===")
for m in epoch_metrics:
    print(
        f"Epoch {m['epoch']}: train_loss={m['mean_training_loss']:.4f}, "
        f"dev_loss={m['mean_validation_loss']:.4f}, "
        f"dev_accuracy={m['dev_correct']}/8"
    )
print("Base Cosmos development accuracy: 6/8 (75%)")
print(f"Best epoch by validation loss: {best_epoch}")
print("Best adapter:", OUTPUT / "best")
print("History:", OUTPUT / "training_history.json")
print("Peak GPU allocated GiB:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2))
print("Available SSD GiB:",
      round(shutil.disk_usage(ROOT).free / 1024**3, 2))
print("\nTHREE-EPOCH ROBOSKILL TRAINING COMPLETE")
