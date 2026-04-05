from __future__ import annotations

import os

import gradio as gr

from app.env import SupportRoutingEnv
from app.models import Action, State
from app.tasks import load_tasks
from app.utils import DEFAULT_SEED, format_action_for_log, get_runtime_config


def _render_state(state: State, last_reward: float | None = None) -> str:
    history_text = "\n".join(f"- {item}" for item in state.history) if state.history else "- No prior history"
    reward_line = f"\nLast reward: {last_reward:.4f}" if last_reward is not None else ""
    chosen = state.chosen_action.compact() if state.chosen_action else {}
    chosen_text = ", ".join(f"{key}={value}" for key, value in chosen.items()) if chosen else "None yet"
    return (
        f"Task: {state.task_id}\n"
        f"Difficulty: {state.difficulty}\n"
        f"Current step: {state.current_step}\n"
        f"Allowed fields: {', '.join(state.allowed_fields) if state.allowed_fields else 'None'}\n"
        f"Score: {state.score:.4f}{reward_line}\n\n"
        f"Ticket:\n{state.ticket_text}\n\n"
        f"Customer tier: {state.customer_tier}\n"
        f"Sentiment: {state.sentiment}\n"
        f"Chosen action: {chosen_text}\n\n"
        f"History:\n{history_text}\n"
    )


def _render_status(info: dict, done: bool) -> str:
    lines = []
    if "validation_error" in info:
        lines.append(f"Validation error: {info['validation_error']}")
    if "step_name" in info:
        lines.append(f"Completed step: {info['step_name']}")
    if "component_scores" in info:
        lines.append(f"Component scores: {info['component_scores']}")
    if "ignored_fields" in info:
        lines.append(f"Ignored fields: {info['ignored_fields']}")
    if done:
        lines.append(f"Final score: {info.get('final_score', 0.0):.4f}")
        lines.append(f"Expected action: {info.get('expected_action', {})}")
    return "\n".join(lines) if lines else "Session ready."


def start_episode(difficulty: str, seed: int):
    env = SupportRoutingEnv(tasks=load_tasks(difficulty), seed=seed)
    state = env.reset()
    intro = _render_state(state)
    status = "Environment reset. Submit the department first, then priority, then escalation and resolution."
    structured_log = f"START\ntask_id: {state.task_id}\n"
    return env, intro, status, structured_log


def submit_action(
    env: SupportRoutingEnv | None,
    department: str,
    priority: str,
    escalate: bool,
    resolution_type: str,
    log_output: str,
):
    if env is None:
        return None, "No active session. Click Reset Environment first.", "No active session.", log_output

    state = env.state()
    if state.current_step == "department":
        action = Action(department=department)
    elif state.current_step == "priority":
        action = Action(priority=priority)
    else:
        action = Action(escalate=escalate, resolution_type=resolution_type)

    next_state, reward, done, info = env.step(action)
    new_log = (
        f"{log_output}\nSTEP\naction: {format_action_for_log(action)}\nreward: {reward:.4f}\n".strip()
        + "\n"
    )
    if done:
        new_log += f"\nEND\nfinal_score: {info.get('final_score', 0.0):.4f}\n"
    return env, _render_state(next_state, last_reward=reward), _render_status(info, done), new_log


def build_demo() -> gr.Blocks:
    runtime_config = get_runtime_config()
    with gr.Blocks(title="OpenEnv Customer Support Routing") as demo:
        gr.Markdown(
            "# OpenEnv Customer Support Routing\n"
            "Interactive three-step environment for customer support ticket routing."
        )
        gr.Markdown(
            f"API_BASE_URL: `{runtime_config.api_base_url}` | "
            f"MODEL_NAME: `{runtime_config.model_name}` | "
            f"HF_TOKEN set: `{runtime_config.hf_token is not None}`"
        )
        env_state = gr.State(value=None)

        with gr.Row():
            difficulty = gr.Dropdown(choices=["easy", "medium", "hard"], value="easy", label="Difficulty")
            seed = gr.Number(value=DEFAULT_SEED, precision=0, label="Seed")
            reset_button = gr.Button("Reset Environment", variant="primary")

        state_box = gr.Textbox(label="Environment State", lines=18)
        status_box = gr.Textbox(label="Status", lines=6)
        log_box = gr.Textbox(label="Structured Log", lines=14)

        with gr.Row():
            department = gr.Dropdown(
                choices=["billing", "technical", "shipping", "general"],
                value="general",
                label="Department",
            )
            priority = gr.Dropdown(choices=["low", "medium", "high"], value="medium", label="Priority")

        with gr.Row():
            escalate = gr.Checkbox(value=False, label="Escalate")
            resolution_type = gr.Dropdown(
                choices=["refund", "troubleshoot", "follow_up", "manual_review"],
                value="follow_up",
                label="Resolution Type",
            )
            submit_button = gr.Button("Submit Action", variant="secondary")

        reset_button.click(
            start_episode,
            inputs=[difficulty, seed],
            outputs=[env_state, state_box, status_box, log_box],
        )
        submit_button.click(
            submit_action,
            inputs=[env_state, department, priority, escalate, resolution_type, log_box],
            outputs=[env_state, state_box, status_box, log_box],
        )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
