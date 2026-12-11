import time
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL_ID = "nvidia/Cosmos3-Edge"
REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"

VIDEO = Path(
    "data/raw/robovqa/videos/16817431784783565478.mp4"
).resolve()

assert VIDEO.is_file(), f"Missing video: {VIDEO}"

print("=== LOADING COSMOS ===", flush=True)

processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    use_fast=False,
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()

print("=== PREPROCESSING VIDEO ===", flush=True)

messages = [{
    "role": "user",
    "content": [
        {"type": "video", "path": str(VIDEO)},
        {
            "type": "text",
            "text": (
                "Watch this video carefully. "
                "Describe the main physical action, "
                "the object being manipulated, "
                "and where the object ends up. "
                "Provide a concise final answer."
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
    processor_kwargs={
        "fps": 1,
        "do_sample_frames": True,
    },
)

print("Input keys:", list(inputs.keys()), flush=True)

inputs = inputs.to(model.device, torch.bfloat16)

print("=== RUNNING VIDEO INFERENCE ===", flush=True)

torch.cuda.reset_peak_memory_stats()
start = time.perf_counter()

with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False,
    )

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

generated = output[:, inputs["input_ids"].shape[1]:]

response = processor.batch_decode(
    generated,
    skip_special_tokens=True,
    clean_up_tokenization_spaces=False,
)[0]

final_answer = response.split("</think>")[-1].strip()

print("\n=== COSMOS FINAL ANSWER ===")
print(final_answer)

print("\n=== METRICS ===")
print("Generated tokens:", generated.shape[1])
print("Inference seconds:", round(elapsed, 2))
print("Reached token limit:", generated.shape[1] == 512)
print(
    "Peak PyTorch GPU memory GiB:",
    round(torch.cuda.max_memory_allocated() / 1024**3, 2),
)
