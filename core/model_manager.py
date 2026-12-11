import json
import threading
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "nvidia/Cosmos3-Edge"
REVISION = "6afc1256321c3a8e623d89be3bc5117a1e90f96b"

PROMPTS = {
    "task_success": (
        "Watch the video and answer yes or no based on "
        "whether the specified task was completed.\n"
    ),
    "past_actions": (
        "Watch the video and describe the action that "
        "just happened in one short sentence.\n"
    ),
}


class RoboSkillModelManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.registry = json.loads(
            (ROOT / "configs/skills.json").read_text()
        )

        print("Loading Cosmos 3 Edge...", flush=True)

        self.processor = AutoProcessor.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            use_fast=False,
        )

        base = AutoModelForImageTextToText.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            dtype=torch.bfloat16,
            device_map="cuda:0",
        )

        self.model = None
        self.loaded_adapters = set()

        for skill_id in ["task_success", "past_actions"]:
            config = self.registry[skill_id]
            adapter = ROOT / config["adapter"]

            if not (adapter / "adapter_config.json").is_file():
                raise FileNotFoundError(adapter)

            if self.model is None:
                self.model = PeftModel.from_pretrained(
                    base,
                    str(adapter),
                    adapter_name=skill_id,
                )
            else:
                self.model.load_adapter(
                    str(adapter),
                    adapter_name=skill_id,
                )

            self.loaded_adapters.add(skill_id)

        self.model.eval()

        meta = [
            name for name, param in self.model.named_parameters()
            if param.device.type == "meta"
        ]
        if meta:
            raise RuntimeError(
                "Uninitialized model parameters: "
                + ", ".join(meta[:5])
            )

        tokenizer = self.processor.tokenizer

        self.yes_ids = tokenizer.encode(
            "yes", add_special_tokens=False
        )
        self.no_ids = tokenizer.encode(
            "no", add_special_tokens=False
        )

        assert len(self.yes_ids) == 1
        assert len(self.no_ids) == 1

        print(
            "RoboSkill ready with adapters:",
            sorted(self.loaded_adapters),
            flush=True,
        )

    def prepare(self, video_path, question, skill_id):
        video = Path(video_path).resolve()

        if not video.is_file():
            raise FileNotFoundError(video)

        messages = [{
            "role": "user",
            "content": [
                {"type": "video", "path": str(video)},
                {
                    "type": "text",
                    "text": PROMPTS[skill_id] + question,
                },
            ],
        }]

        return self.processor.apply_chat_template(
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
        ).to(self.model.device, torch.bfloat16)

    def binary_scores(self, inputs):
        with torch.inference_mode():
            output = self.model(
                **inputs,
                use_cache=False,
            )
            logits = output.logits[0, -1]

            probabilities = torch.softmax(
                torch.stack([
                    logits[self.yes_ids[0]],
                    logits[self.no_ids[0]],
                ]).float(),
                dim=0,
            )

            yes = probabilities[0].item()
            no = probabilities[1].item()

        return {
            "prediction": "yes" if yes >= no else "no",
            "yes_score": round(yes, 4),
            "no_score": round(no, 4),
        }

    def generate_text(self, inputs):
        with torch.inference_mode():
            tokens = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=48,
            )

        continuation = tokens[
            0, inputs["input_ids"].shape[1]:
        ]

        return {
            "prediction": self.processor.tokenizer.decode(
                continuation,
                skip_special_tokens=True,
            ).strip()
        }

    def compare(self, video_path, question,
                skill_id="task_success"):

        if skill_id not in self.loaded_adapters:
            raise ValueError(f"Unknown skill: {skill_id}")

        with self.lock:
            self.model.set_adapter(skill_id)

            inputs = self.prepare(
                video_path, question, skill_id
            )

            output_type = self.registry[skill_id]["output_type"]
            infer = (
                self.binary_scores
                if output_type == "binary"
                else self.generate_text
            )

            with self.model.disable_adapter():
                base_result = infer(inputs)

            self.model.set_adapter(skill_id)
            lora_result = infer(inputs)

            return {
                "skill": skill_id,
                "video": Path(video_path).name,
                "question": question,
                "base": base_result,
                "lora": lora_result,
            }

    def compare_both(self, video_path, task_question):
        results = {}

        results["task_success"] = self.compare(
            video_path,
            task_question,
            skill_id="task_success",
        )

        results["past_actions"] = self.compare(
            video_path,
            "Q: what just happened?",
            skill_id="past_actions",
        )

        return results
