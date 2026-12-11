"""Video-grounded Past Actions LoRA for Cosmos 3 Edge."""

import json
import random
import re
import shutil
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor

ROOT = Path(__file__).resolve().parent
MODEL_ID = "nvidia/Cosmos3-Edge"
REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"

SEED = 42
EPOCHS = 3
LEARNING_RATE = 1e-4

MANIFEST = ROOT / "results/past_actions_manifest.json"
VIDEO_DIR = ROOT / "data/raw/robovqa/videos"
OUTPUT = ROOT / "results/roboskill_past_actions_lora_v1"

OUTPUT.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
torch.manual_seed(SEED)

items = json.loads(MANIFEST.read_text())

train_items = [
    x for x in items if x["experiment_split"] == "train"
]
dev_items = [
    x for x in items if x["experiment_split"] == "dev"
]
test_items = [
    x for x in items if x["experiment_split"] == "test"
]

assert (len(train_items), len(dev_items), len(test_items)) == (
    160, 20, 20
)

assert len({x["video"] for x in items}) == len(items)
assert all(
    (VIDEO_DIR / x["video"]).is_file()
    for x in items
), "Missing training or evaluation video"

config = {
    "skill": "past_actions",
    "model": MODEL_ID,
    "revision": REVISION,
    "seed": SEED,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "batch_size": 1,
    "lora_rank": 8,
    "lora_alpha": 16,
    "video_fps": 0.5,
    "train_videos": len(train_items),
    "dev_videos": len(dev_items),
    "test_videos_reserved": len(test_items),
    "selection_metric": "lowest development cross-entropy loss",
}

(OUTPUT / "run_config.json").write_text(
    json.dumps(config, indent=2)
)

print("=== LOADING COSMOS 3 EDGE ===", flush=True)

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    use_fast=False,
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.bfloat16,
    device_map="cuda:0",
)

targets = [
    name
    for name, module in model.named_modules()
    if isinstance(module, torch.nn.Linear)
    and "language_model" in name
    and "self_attn" in name
    and name.endswith((".q_proj", ".v_proj"))
    and "vision" not in name
]

assert len(targets) == 56, (
    f"Unexpected projection count: {len(targets)}"
)

model = get_peft_model(
    model,
    LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=targets,
        bias="none",
    ),
    adapter_name="default",
)

assert all(
    "lora_" in name
    for name, param in model.named_parameters()
    if param.requires_grad
)

model.print_trainable_parameters()

optimizer = torch.optim.AdamW(
    (param for param in model.parameters() if param.requires_grad),
    lr=LEARNING_RATE,
)

COMMON = dict(
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
    enable_thinking=False,
    processor_kwargs={
        "fps": 0.5,
        "do_sample_frames": True,
    },
)

INSTRUCTION = (
    "Watch the video and describe the action that "
    "just happened in one short sentence.\n"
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
            "content": [
                {"type": "text", "text": item["answer"]}
            ],
        })

    return processor.apply_chat_template(
        messages,
        add_generation_prompt=not with_answer,
        **COMMON,
    )


def prepared_example(item):
    prompt = encode(item, with_answer=False)
    full = encode(item, with_answer=True)

    prompt_length = prompt["input_ids"].shape[1]

    assert torch.equal(
        full["input_ids"][0, :prompt_length],
        prompt["input_ids"][0],
    ), f"Prompt mismatch: {item['video']}"

    assert "pixel_values_videos" in full

    labels = full["input_ids"].clone()
    labels[:, :prompt_length] = -100

    assert (labels != -100).sum().item() > 0

    return prompt, full, labels


def normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def word_f1(expected, predicted):
    from collections import Counter

    gold = Counter(normalize(expected).split())
    guess = Counter(normalize(predicted).split())

    overlap = sum((gold & guess).values())

    if not gold and not guess:
        return 1.0
    if not gold or not guess or overlap == 0:
        return 0.0

    precision = overlap / sum(guess.values())
    recall = overlap / sum(gold.values())

    return 2 * precision * recall / (precision + recall)


def evaluate(epoch):
    model.eval()

    total_loss = 0.0
    predictions = []

    with torch.inference_mode():
        for index, item in enumerate(dev_items, 1):
            prompt, full, labels = prepared_example(item)

            inputs = full.to(
                model.device, torch.bfloat16
            )

            output = model(
                **inputs,
                labels=labels.to(model.device),
                use_cache=False,
            )

            assert torch.isfinite(output.loss).item()

            loss_value = float(output.loss)
            total_loss += loss_value

            prompt_inputs = prompt.to(
                model.device, torch.bfloat16
            )

            generated = model.generate(
                **prompt_inputs,
                do_sample=False,
                max_new_tokens=48,
            )

            continuation = generated[
                0, prompt_inputs["input_ids"].shape[1]:
            ]

            prediction = processor.tokenizer.decode(
                continuation,
                skip_special_tokens=True,
            ).strip()

            expected = item["answer"]

            predictions.append({
                "video": item["video"],
                "question": item["question"],
                "expected": expected,
                "predicted": prediction,
                "exact_match": (
                    normalize(expected) == normalize(prediction)
                ),
                "word_f1": word_f1(expected, prediction),
                "loss": loss_value,
            })

            print(
                f"Dev [{index:02d}/{len(dev_items)}] "
                f"F1={predictions[-1]['word_f1']:.3f}",
                flush=True,
            )

            del (
                prompt, full, labels, inputs,
                output, prompt_inputs, generated
            )

    (OUTPUT / f"dev_predictions_epoch_{epoch:02d}.json").write_text(
        json.dumps(predictions, indent=2)
    )

    metrics = {
        "mean_validation_loss": total_loss / len(dev_items),
        "dev_exact_matches": sum(
            x["exact_match"] for x in predictions
        ),
        "dev_mean_word_f1": sum(
            x["word_f1"] for x in predictions
        ) / len(predictions),
    }

    model.train()
    return metrics


print("\n=== TRAINING PAST ACTIONS LORA ===", flush=True)

model.train()
torch.cuda.reset_peak_memory_stats()

all_steps = []
epoch_metrics = []

best_loss = float("inf")
best_epoch = None

for epoch in range(1, EPOCHS + 1):
    epoch_items = train_items.copy()
    random.shuffle(epoch_items)

    epoch_losses = []

    print(f"\n=== EPOCH {epoch}/{EPOCHS} ===", flush=True)

    for index, item in enumerate(epoch_items, 1):
        prompt, full, labels = prepared_example(item)

        inputs = full.to(
            model.device, torch.bfloat16
        )

        optimizer.zero_grad(set_to_none=True)

        output = model(
            **inputs,
            labels=labels.to(model.device),
            use_cache=False,
        )

        loss = output.loss

        assert torch.isfinite(loss).item()

        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(
            (
                param for param in model.parameters()
                if param.requires_grad
            ),
            1.0,
        )

        assert torch.isfinite(grad_norm).item()

        optimizer.step()

        value = float(loss.detach())
        epoch_losses.append(value)

        all_steps.append({
            "epoch": epoch,
            "step_in_epoch": index,
            "video": item["video"],
            "answer": item["answer"],
            "training_loss": value,
            "gradient_norm": float(grad_norm),
        })

        if index % 10 == 0 or index == 1:
            print(
                f"Epoch {epoch} "
                f"[{index}/{len(train_items)}] "
                f"loss={value:.4f}",
                flush=True,
            )

        del prompt, full, labels, inputs, output, loss

    checkpoint = OUTPUT / f"epoch_{epoch:02d}"
    model.save_pretrained(checkpoint)

    print(
        f"\nEvaluating epoch {epoch}...",
        flush=True,
    )

    dev = evaluate(epoch)

    mean_train_loss = (
        sum(epoch_losses) / len(epoch_losses)
    )

    metrics = {
        "epoch": epoch,
        "mean_training_loss": mean_train_loss,
        **dev,
    }

    epoch_metrics.append(metrics)

    print(
        f"Epoch {epoch}: "
        f"train_loss={mean_train_loss:.4f}, "
        f"dev_loss={dev['mean_validation_loss']:.4f}, "
        f"exact={dev['dev_exact_matches']}/{len(dev_items)}, "
        f"word_f1={dev['dev_mean_word_f1']:.3f}",
        flush=True,
    )

    if dev["mean_validation_loss"] < best_loss:
        best_loss = dev["mean_validation_loss"]
        best_epoch = epoch

        model.save_pretrained(OUTPUT / "best")

        print(
            f"New best adapter: epoch {epoch}",
            flush=True,
        )

    (OUTPUT / "training_history.json").write_text(
        json.dumps({
            "steps": all_steps,
            "epochs": epoch_metrics,
            "best_epoch": best_epoch,
        }, indent=2)
    )

print("\n=== FINAL SUMMARY ===")

for metrics in epoch_metrics:
    print(
        f"Epoch {metrics['epoch']}: "
        f"train_loss={metrics['mean_training_loss']:.4f}, "
        f"dev_loss={metrics['mean_validation_loss']:.4f}, "
        f"word_f1={metrics['dev_mean_word_f1']:.3f}"
    )

print("Best epoch:", best_epoch)
print("Best adapter:", OUTPUT / "best")
print("Training history:", OUTPUT / "training_history.json")

print(
    "Peak GPU allocated GiB:",
    round(
        torch.cuda.max_memory_allocated() / 1024**3,
        2,
    ),
)

print(
    "Available SSD GiB:",
    round(shutil.disk_usage(ROOT).free / 1024**3, 2),
)

print("\nPAST ACTIONS LORA TRAINING COMPLETE")
