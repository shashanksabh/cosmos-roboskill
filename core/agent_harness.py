import json
import sqlite3
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "results/agent_report.json"
DB = ROOT / "results/annotations.sqlite"
OUTPUT = ROOT / "results/nemotron_agent_analysis.json"

MODEL = "nemotron-3.5-lightning:latest"
API = "http://127.0.0.1:11434/api/chat"


def get_roboskill_benchmark():
    data = json.loads(REPORT.read_text())
    return {
        "skill": data["skill"],
        "evaluation_videos": data["evaluation_videos"],
        "base_correct": data["base_correct"],
        "lora_correct": data["lora_correct"],
        "disagreements": len(data["disagreements"]),
        "limitations": data["limitations"],
    }


def get_model_disagreements():
    data = json.loads(REPORT.read_text())
    return {
        "disagreements": data["disagreements"],
        "lora_errors": data["lora_errors"],
    }


def get_dataset_coverage():
    data = json.loads(REPORT.read_text())
    return data["dataset_coverage"]


def find_training_examples(keyword, limit=5):
    """Read-only search of real training annotations."""
    keyword = str(keyword).strip()[:80]
    if not keyword:
        return {"error": "Keyword must not be empty"}

    limit = max(1, min(int(limit), 10))

    # Treat search words literally in SQL LIKE.
    escaped = (
        keyword.replace("\\", "\\\\")
        .replace("%", "\\%")
        .replace("_", "\\_")
    )

    with sqlite3.connect(
        f"file:{DB}?mode=ro", uri=True
    ) as conn:
        rows = conn.execute(
            """
            SELECT question, answer, video
            FROM task_examples
            WHERE split = 'train'
              AND lower(question) LIKE ? ESCAPE '\'
            LIMIT ?
            """,
            (f"%{escaped.lower()}%", limit),
        ).fetchall()

    return {
        "keyword": keyword,
        "examples": [
            {
                "question": question,
                "answer": answer,
                "video": video,
            }
            for question, answer, video in rows
        ],
        "note": (
            "Examples come from SQLite annotations. "
            "Video files may not be locally available."
        ),
    }



def get_live_predictions():
    path = ROOT / "results/live_analyses/latest.json"
    if not path.is_file():
        return {"error": "No live analysis saved yet"}
    return json.loads(path.read_text())


def get_training_history(skill):
    paths = {
        "task_success": ROOT / "results/roboskill_lora_v1/training_history.json",
        "past_actions": ROOT / "results/roboskill_past_actions_lora_v1/training_history.json",
    }
    if skill not in paths:
        return {"error": "Unknown skill"}

    path = paths[skill]
    if not path.is_file():
        return {"error": "Training history missing"}

    data = json.loads(path.read_text())

    # Return epoch metrics rather than every optimizer step.
    return {
        "skill": skill,
        "epochs": data.get("epochs", []),
        "best_epoch": data.get("best_epoch") or (
            min(
                data.get("epochs", []),
                key=lambda e: e.get(
                    "mean_validation_loss",
                    float("inf")
                ),
            )["epoch"]
            if data.get("epochs") else None
        ),
    }


def get_skill_evaluation(skill):
    paths = {
        "task_success": ROOT / "results/final_test_comparison.json",
        "past_actions": ROOT / "results/past_actions_test_comparison.json",
    }
    if skill not in paths:
        return {"error": "Unknown skill"}

    path = paths[skill]
    if not path.is_file():
        return {"error": "Evaluation missing"}

    records = json.loads(path.read_text())

    if skill == "task_success":
        summary = {
            "videos": len(records),
            "base_correct": sum(x["base_correct"] for x in records),
            "lora_correct": sum(x["lora_correct"] for x in records),
        }
    else:
        summary = {
            "videos": len(records),
            "base_mean_word_f1": round(
                sum(x["base_word_f1"] for x in records) / len(records), 3
            ),
            "lora_mean_word_f1": round(
                sum(x["lora_word_f1"] for x in records) / len(records), 3
            ),
            "note": "Word F1 measures wording overlap, not action correctness.",
        }

    return {
        "skill": skill,
        "summary": summary,
        "examples": records[:5],
    }

FUNCTIONS = {
    "get_roboskill_benchmark": get_roboskill_benchmark,
    "get_live_predictions": get_live_predictions,
    "get_training_history": get_training_history,
    "get_skill_evaluation": get_skill_evaluation,
    "get_model_disagreements": get_model_disagreements,
    "get_dataset_coverage": get_dataset_coverage,
    "find_training_examples": find_training_examples,
}

TOOLS = [

    {
        "type": "function",
        "function": {
            "name": "get_live_predictions",
            "description": "Get live predictions from both Cosmos LoRA skills.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_training_history",
            "description": "Retrieve training and development metrics for a robotics skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "enum": ["task_success", "past_actions"]
                    }
                },
                "required": ["skill"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_skill_evaluation",
            "description": "Get measured Base-versus-LoRA evaluation for a robotics skill.",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill": {
                        "type": "string",
                        "enum": ["task_success", "past_actions"]
                    }
                },
                "required": ["skill"],
            },
        },
    },

    {
        "type": "function",
        "function": {
            "name": "get_roboskill_benchmark",
            "description": "Get real Base vs LoRA evaluation results.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_disagreements",
            "description": (
                "Get individual videos where Base Cosmos "
                "and post-trained LoRA disagree."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_dataset_coverage",
            "description": (
                "Get RoboVQA yes/no annotation counts "
                "by task category and dataset split."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_training_examples",
            "description": (
                "Search actual RoboVQA training annotations "
                "for a task keyword."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string"},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10,
                    },
                },
                "required": ["keyword"],
            },
        },
    },
]


def chat(messages):
    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "stream": False,
        "options": {"num_predict": 1200},
    }

    request = urllib.request.Request(
        API,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(
        request, timeout=600
    ) as response:
        return json.load(response)["message"]


def run_agent():
    messages = [
        {
            "role": "system",
            "content": (
                "You are RoboSkill's robotics post-training "
                "investigation agent. Use available tools "
                "to investigate actual evidence. "
                "Distinguish measured facts from hypotheses. "
                "Do not invent statistics. "
                "Do not claim that annotation counts prove "
                "data quality or model generalization. "
                "Produce three prioritized training/evaluation "
                "recommendations. Include the evidence, "
                "a proposed experiment, and how to validate it. "
                "Do not train models or modify datasets."
            ),
        },
        {
            "role": "user",
            "content": (
                "Investigate the RoboSkill task-success model. "
                "Check evaluation performance, examine "
                "disagreements, and inspect dataset coverage. "
                "Use tools before making recommendations. "
                "What should we do next to improve and "
                "validate the post-trained model?"
            ),
        },
    ]

    messages.append({
        "role": "user",
        "content": (
            "Investigate BOTH registered robotics skills: "
            "task_success and past_actions. "
            "Use get_live_predictions to inspect the selected video. "
            "Use get_training_history for EACH skill. "
            "Use get_skill_evaluation for EACH skill. "
            "Inspect disagreements and dataset coverage when useful. "
            "For task_success, distinguish classification accuracy "
            "from relative Yes/No scores. "
            "For past_actions, remember word F1 measures token overlap, "
            "not semantic action correctness. "
            "Identify cross-skill inconsistencies as hypotheses, "
            "not proven model failures. "
            "Give three prioritized, evidence-backed recommendations "
            "and describe how each would be validated."
        ),
    })

    trace = []
    final_answer = ""

    for round_number in range(1, 7):
        response = chat(messages)
        calls = response.get("tool_calls") or []

        if not calls:
            final_answer = response.get("content", "")
            if final_answer.strip():
                break
            messages.append(response)
            messages.append({
                "role": "user",
                "content": (
                    "Please provide the final evidence-backed "
                    "recommendations now."
                ),
            })
            continue

        messages.append(response)

        for call in calls:
            function = call["function"]
            name = function["name"]
            args = function.get("arguments") or {}

            if isinstance(args, str):
                args = json.loads(args)

            print(f"Agent requested: {name}({args})", flush=True)

            if name not in FUNCTIONS:
                result = {"error": "Tool not permitted"}
            else:
                try:
                    result = FUNCTIONS[name](**args)
                except Exception as error:
                    result = {"error": str(error)}

            trace.append({
                "round": round_number,
                "tool": name,
                "arguments": args,
                "result": result,
            })

            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result),
            })

    if not final_answer.strip():
        messages.append({
            "role": "user",
            "content": (
                "Stop calling tools. Summarize your findings "
                "and three prioritized recommendations."
            ),
        })
        # Final response without additional tool requests.
        payload = {
            "model": MODEL,
            "messages": messages,
            "stream": False,
            "options": {"num_predict": 1600},
        }
        request = urllib.request.Request(
            API,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(
            request, timeout=600
        ) as response:
            final_answer = json.load(response)["message"].get(
                "content", ""
            )

    output = {
        "model": MODEL,
        "skill": "task_success",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tool_trace": trace,
        "analysis": final_answer,
    }

    OUTPUT.write_text(json.dumps(output, indent=2))
    return output


if __name__ == "__main__":
    print("=== ROBOSKILL NEMOTRON AGENT ===", flush=True)

    report = run_agent()

    print("\n=== AGENT ANALYSIS ===")
    print(report["analysis"])

    print("\nTool calls:", len(report["tool_trace"]))
    print("Saved:", OUTPUT)
    print("STEP 44 COMPLETE")
