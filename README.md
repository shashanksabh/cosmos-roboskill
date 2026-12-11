# Cosmos RoboSkill

A local physical-AI post-training and agentic evaluation
proof of concept built on NVIDIA DGX Spark.

## Architecture

- Base: NVIDIA Cosmos 3 Edge
- Training: PyTorch, Hugging Face Transformers and PEFT
- Dataset: RoboVQA
- Skills: Task Success and Past Actions
- Application: Streamlit
- Agent: Nemotron 3.5 Lightning via Ollama

## Post-training results

| Skill | Base | LoRA | Evaluation |
|---|---:|---:|---|
| Task Success | 5/8 | 8/8 | Correct predictions |
| Past Actions | 0.300 | 0.452 | Mean word F1 |

These are small proof-of-concept evaluations.
Word F1 is not semantic action correctness.
Results do not establish out-of-distribution generalization.

## Model adapters

The two PEFT adapters are published separately at:
https://huggingface.co/shashanksabhlok/cosmos-roboskill-lora

Download their contents to the corresponding
`results/*/best` paths referenced by `configs/skills.json`.

The original NVIDIA Cosmos 3 Edge model weights,
RoboVQA dataset and videos are not included.

## Implementation

- `train_roboskill_lora.py`: Task Success SFT
- `train_past_actions_lora.py`: Past Actions SFT
- `core/model_manager.py`: Multi-adapter inference
- `core/agent_harness.py`: Nemotron tool-calling agent
- `app.py`: Streamlit user interface

The current implementation uses Hugging Face PEFT,
not Cosmos Framework-native training.

This is a research demonstration, not a production
robotics safety or control system.
