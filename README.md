# OpenEnv Customer Support Routing

## Project Overview

`openenv-customer-support-routing` is a production-ready OpenEnv project for training and evaluating agents that route real-world customer support tickets. The environment models a realistic support workflow in which the agent must select the correct department, assign a priority, and then decide whether the case should be escalated along with the most appropriate resolution path.

The project is designed for hackathon use but is structured for repeatable benchmarking and deployment. It includes typed models, deterministic datasets, a multi-step environment, a flexible grader, a baseline rule-based agent, Docker packaging, and an interactive Gradio demo suitable for local use or Hugging Face Spaces.

## Environment Design

Each task simulates a customer support ticket with:

- `ticket_text`
- `customer_tier` (`free` or `premium`)
- `sentiment` (`positive`, `neutral`, or `angry`)
- optional `history`

The environment is a three-step episode:

1. Choose `department`
2. Choose `priority`
3. Choose `escalate` and `resolution_type`

Available decision values:

- Departments: `billing`, `technical`, `shipping`, `general`
- Priorities: `low`, `medium`, `high`
- Escalation: `true`, `false`
- Resolution types: `refund`, `troubleshoot`, `follow_up`, `manual_review`

## Observation Space

Every call to `reset()` or `state()` returns a typed `State` object containing:

- task metadata (`task_id`, `difficulty`)
- ticket fields (`ticket_text`, `customer_tier`, `sentiment`, `history`)
- episode progress (`step_index`, `current_step`, `allowed_fields`, `done`)
- current accumulated score
- any previously chosen action fields

This gives agents enough context to reason step by step without exposing the gold label.

## Action Space

Actions are validated with a Pydantic `Action` model. The same schema is used across all steps, but only the fields required for the current step are applied:

- Step 1: `department`
- Step 2: `priority`
- Step 3: `escalate`, `resolution_type`

Extra fields are ignored and reported in `info`, which makes the environment safer for external agent integrations.

## Reward Logic

The total score is normalized to the range `0.0` to `1.0`.

- Correct department: `+0.4`
- Correct priority: `+0.2`
- Correct escalation: `+0.2`
- Correct resolution: `+0.2`

Difficulty-aware grading:

- `easy`: exact matching only
- `medium`: partial credit for near misses
- `hard`: flexible scoring for plausible alternate routes on ambiguous tickets

The environment returns partial rewards at each step and the final normalized episode score once all three steps are complete.

## Project Structure

```text
openenv-customer-support-routing/
├── app/
│   ├── __init__.py
│   ├── baseline.py
│   ├── env.py
│   ├── grader.py
│   ├── models.py
│   ├── tasks.py
│   └── utils.py
├── data/
│   ├── easy_tasks.json
│   ├── medium_tasks.json
│   └── hard_tasks.json
├── scripts/
│   └── run_baseline.py
├── openenv.yaml
├── README.md
├── requirements.txt
├── Dockerfile
└── main.py
```

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the reproducible baseline benchmark:

```bash
python scripts/run_baseline.py
```

Run the interactive demo:

```bash
python main.py
```

The demo starts on `http://0.0.0.0:7860` by default.

## Structured Logging

The baseline benchmark prints per-task logs in this exact format:

```text
START
task_id: <id>

STEP
action: <details>
reward: <value>

END
final_score: <value>
```

After the per-task episode logs, the runner prints deterministic average score lines for `easy`, `medium`, and `hard`.

## Environment Variables

The project reads runtime configuration entirely from environment variables:

```bash
export API_BASE_URL="https://your-api-endpoint"
export MODEL_NAME="your-model-name"
export HF_TOKEN="your-hugging-face-token"
```

These values are loaded in `app/utils.py`. No API values are hardcoded.

## Docker Instructions

Build the image:

```bash
docker build -t openenv-customer-support-routing .
```

Run the baseline benchmark inside Docker:

```bash
docker run --rm openenv-customer-support-routing
```

## Hugging Face Deployment

`main.py` launches a Gradio app and is ready for Hugging Face Spaces deployment. Set `HF_TOKEN` through the Space secrets if needed for downstream integrations. The interactive UI exposes the full three-step environment so you can manually test routing decisions, inspect rewards, and review the structured log output.

## Reproducibility

- Global random seed is fixed at `42`
- Task loading is deterministic
- Baseline evaluation iterates tasks in a stable sorted order
- Step rewards and final scores are deterministic for the same code and data
