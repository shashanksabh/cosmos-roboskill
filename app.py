import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Cosmos RoboSkill",
    page_icon="🤖",
    layout="wide",
)

@st.cache_resource(show_spinner=False)
def get_model_manager():
    from core.model_manager import RoboSkillModelManager
    return RoboSkillModelManager()

def load_json(path):
    return json.loads((ROOT / path).read_text())

registry = load_json("configs/skills.json")
manifest = load_json("results/task_success_manifest.json")
test_results = load_json("results/final_test_comparison.json")

st.title("🤖 Cosmos RoboSkill")
st.caption(
    "Robotics Task Success Intelligence | "
    "NVIDIA Cosmos 3 Edge | DGX Spark"
)

st.sidebar.header("Skill Registry")

for skill_id, config in registry.items():
    marker = "✅" if config["status"] == "ready" else "🔜"
    st.sidebar.write(f"{marker} {config['name']}")

st.sidebar.divider()
st.sidebar.caption("Inference backend: Transformers")
st.sidebar.caption("LoRA: RoboSkill v1")
st.sidebar.caption("Future backend: vLLM")

st.subheader("Post-Training Performance")

import json as _rb_json
from pathlib import Path as _RBPath

_rb_root = _RBPath(__file__).resolve().parent

_rb_success = _rb_json.loads(
    (_rb_root / "results/final_test_comparison.json").read_text()
)

_rb_actions = _rb_json.loads(
    (_rb_root / "results/past_actions_test_comparison.json").read_text()
)

_rb_base_correct = sum(
    int(x["base_correct"]) for x in _rb_success
)
_rb_lora_correct = sum(
    int(x["lora_correct"]) for x in _rb_success
)

_rb_base_f1 = sum(
    x["base_word_f1"] for x in _rb_actions
) / len(_rb_actions)

_rb_lora_f1 = sum(
    x["lora_word_f1"] for x in _rb_actions
) / len(_rb_actions)

_rb_col1, _rb_col2 = st.columns(2)

with _rb_col1:
    st.markdown("#### Task Success")
    _rb_a, _rb_b = st.columns(2)
    _rb_a.metric(
        "Base Cosmos",
        f"{_rb_base_correct}/{len(_rb_success)}"
    )
    _rb_b.metric(
        "Cosmos + LoRA",
        f"{_rb_lora_correct}/{len(_rb_success)}",
        delta=f"+{_rb_lora_correct - _rb_base_correct} correct"
    )
    st.caption("Correct task judgments on held-out videos")

with _rb_col2:
    st.markdown("#### Past Actions")
    _rb_c, _rb_d = st.columns(2)
    _rb_c.metric(
        "Base Cosmos",
        f"{_rb_base_f1:.3f}"
    )
    _rb_d.metric(
        "Cosmos + LoRA",
        f"{_rb_lora_f1:.3f}",
        delta=f"+{_rb_lora_f1 - _rb_base_f1:.3f}"
    )
    st.caption("Mean word F1 on held-out videos")

st.caption(
    "Proof-of-concept evaluations: 8 Task Success videos "
    "and 20 Past Actions videos. Word F1 measures text overlap, "
    "not semantic correctness or generalization."
)

st.divider()

st.subheader("Live Video Analysis")

selected = st.selectbox(
    "Select a RoboVQA video",
    range(len(manifest)),
    format_func=lambda i: (
        f"[{manifest[i]['experiment_split'].upper()}] "
        f"{manifest[i]['question']} "
        f"({manifest[i]['video']})"
    ),
)

item = manifest[selected]
video = ROOT / "data/raw/robovqa/videos" / item["video"]

left, right = st.columns([3, 2])

with left:
    if video.is_file():
        st.video(str(video))
    else:
        st.error("Video file not found")

with right:
    st.markdown("#### Intended Task")
    st.write(item["question"])

    st.markdown("#### RoboVQA Ground Truth")
    st.write(item["answer"].upper())

    st.caption(
        f"Dataset: {item['experiment_split']} | "
        f"Video: {item['video']}"
    )

    run = st.button(
        "🚀 Run Live Analysis",
        type="primary",
        use_container_width=True,
        disabled=not video.is_file(),
    )

if run:
    try:
        with st.spinner(
            "Running Base Cosmos and RoboSkill LoRA..."
        ):
            manager = get_model_manager()
            comparison = manager.compare_both(
                video,
                item["question"],
            )

        st.session_state["live_comparison"] = comparison

        # Persist evidence for the Nemotron Agent Harness.
        from datetime import datetime, timezone

        evidence_dir = ROOT / "results/live_analyses"
        evidence_dir.mkdir(parents=True, exist_ok=True)

        evidence = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "video": item["video"],
            "task_question": item["question"],
            "task_success_ground_truth": item["answer"],
            "experiment_split": item["experiment_split"],
            "skills": comparison,
        }

        latest = evidence_dir / "latest.json"
        latest.write_text(json.dumps(evidence, indent=2))

        st.session_state["live_evidence_path"] = str(latest)

    except Exception as exc:
        st.error("Live inference failed")
        st.exception(exc)


comparison = st.session_state.get("live_comparison")

if comparison is not None:
    success = comparison["task_success"]
    actions = comparison["past_actions"]

    is_current = (
        success["video"] == item["video"]
        and success["question"] == item["question"]
    )

    if is_current:
        st.divider()
        st.subheader("Live Multi-Skill Analysis")

        st.markdown("### Skill 1 — Task Success Detection")

        c1, c2 = st.columns(2)

        with c1:
            st.markdown("**Base Cosmos**")
            st.metric(
                "Task completed?",
                success["base"]["prediction"].upper()
            )
            st.progress(
                success["base"]["yes_score"],
                text=(
                    "Yes score: "
                    f"{success['base']['yes_score']:.1%}"
                )
            )

        with c2:
            st.markdown("**Task Success LoRA**")
            st.metric(
                "Task completed?",
                success["lora"]["prediction"].upper()
            )
            st.progress(
                success["lora"]["yes_score"],
                text=(
                    "Yes score: "
                    f"{success['lora']['yes_score']:.1%}"
                )
            )

        st.caption(
            "Yes/No scores are relative scores, "
            "not calibrated confidence probabilities."
        )

        if success["lora"]["prediction"] == item["answer"]:
            st.success("Task Success LoRA matches ground truth.")
        else:
            st.warning("Task Success LoRA disagrees with ground truth.")

        st.divider()
        st.markdown("### Skill 2 — Past Action Recognition")

        a1, a2 = st.columns(2)

        with a1:
            st.markdown("**Base Cosmos**")
            st.info(actions["base"]["prediction"])

        with a2:
            st.markdown("**Past Actions LoRA**")
            st.info(actions["lora"]["prediction"])

        st.caption(
            "Action descriptions are generated from the video. "
            "No Past Actions ground-truth label is assumed here."
        )

        st.divider()
        st.markdown("### Cross-Skill Investigation")

        st.write(
            "Both skills analyzed the same video using "
            "one shared Cosmos model and separate LoRA adapters."
        )

        pass

    else:
        st.info(
            "Select Run Live Analysis to analyze this video "
            "with both skills."
        )

st.divider()
pass

pass

st.divider()
st.subheader("🚀 Run a New AI Investigation")

st.write(
    "Ask Nemotron 3.5 Lightning to investigate "
    "Cosmos post-training performance using "
    "our real evaluation and dataset tools."
)

if st.button(
    "🧠 Run AI Agent Analysis",
    type="primary",
    key="run_agent_analysis",
    use_container_width=True,
):
    try:
        with st.spinner(
            "Nemotron is investigating RoboSkill..."
        ):
            from core.agent_harness import run_agent

            new_report = run_agent()

            st.session_state["agent_analysis"] = new_report

        st.success("AI investigation completed!")

    except Exception as error:
        st.error("Agent investigation failed")
        st.exception(error)

if "agent_analysis" in st.session_state:
    report = st.session_state["agent_analysis"]

    st.markdown("### New Agent Recommendations")
    st.markdown(report.get("analysis", ""))

    st.caption(
        f"Model: {report.get('model')} | "
        f"Tool calls: {len(report.get('tool_trace', []))}"
    )

    with st.expander("View Agent Investigation"):
        for call in report.get("tool_trace", []):
            st.markdown(f"**{call['tool']}**")
            st.json({
                "arguments": call["arguments"],
                "result": call["result"],
            })
