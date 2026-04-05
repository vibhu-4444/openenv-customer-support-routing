from __future__ import annotations

from statistics import mean

from app.env import SupportRoutingEnv
from app.models import Action, State
from app.tasks import load_all_tasks
from app.utils import (
    DEFAULT_SEED,
    combine_ticket_text,
    format_action_for_log,
    has_refund_intent,
    infer_department_scores,
    looks_like_policy_question,
    set_random_seed,
    severity_score,
)


class RuleBasedSupportAgent:
    def __init__(self, seed: int = DEFAULT_SEED):
        self.seed = seed

    def act(self, state: State) -> Action:
        text = combine_ticket_text(state.ticket_text, state.history)
        chosen_action = state.chosen_action.compact() if state.chosen_action else {}

        if state.current_step == "department":
            return Action(department=self._choose_department(text))

        if state.current_step == "priority":
            department = chosen_action.get("department", "general")
            return Action(priority=self._choose_priority(text, state, department))

        department = chosen_action.get("department", "general")
        priority = chosen_action.get("priority", "medium")
        escalate = self._should_escalate(text, state, priority)
        resolution_type = self._choose_resolution(text, state, department, priority, escalate)
        return Action(escalate=escalate, resolution_type=resolution_type)

    def _choose_department(self, text: str) -> str:
        if "damaged" in text and any(keyword in text for keyword in ("package", "shipment", "monitor", "claim")):
            return "shipping"
        if "tax id" in text or "corrected copy" in text:
            return "billing"
        if any(pattern in text for pattern in ("is there a way", "do you offer", "can you tell", "can you confirm")):
            if any(keyword in text for keyword in ("credit", "downgrade", "prorated", "refund", "invoice")):
                return "billing"
            if not any(
                failure in text
                for failure in (
                    "error",
                    "failed",
                    "failing",
                    "cannot",
                    "can't",
                    "blocked",
                    "damaged",
                    "double charged",
                    "not arrived",
                )
            ):
                return "general"

        scores = infer_department_scores(text)
        ranked_departments = ("billing", "technical", "shipping", "general")
        return max(ranked_departments, key=lambda department: (scores[department], -ranked_departments.index(department)))

    def _choose_priority(self, text: str, state: State, department: str) -> str:
        if "tax id" in text and "blocked" not in text:
            return "low"
        if any(pattern in text for pattern in ("is there a way", "do you offer", "can you tell", "can you confirm")) and not any(
            failure in text
            for failure in ("error", "failed", "failing", "cannot", "can't", "blocked", "damaged", "missing")
        ):
            return "low"
        if state.sentiment == "angry" and department != "general":
            return "high"
        if department == "shipping" and any(keyword in text for keyword in ("damaged", "label", "reroute", "wrong sku", "broken")):
            return "high"
        if department == "technical" and any(keyword in text for keyword in ("tomorrow", "deadline", "production")):
            return "high"

        severity = severity_score(text, state.customer_tier, state.sentiment, state.history)
        if department == "technical" and "production" in text:
            severity += 1
        if department == "shipping" and any(keyword in text for keyword in ("damaged", "missing", "wrong sku")):
            severity += 1
        if department == "billing" and any(keyword in text for keyword in ("chargeback", "double charged", "blocked")):
            severity += 1

        if severity >= 4:
            return "high"
        if severity >= 2 or department in {"billing", "technical", "shipping"}:
            return "medium"
        return "low"

    def _should_escalate(self, text: str, state: State, priority: str) -> bool:
        if "tax id" in text and "blocked" not in text:
            return False
        if any(
            keyword in text
            for keyword in (
                "chargeback",
                "manager",
                "supervisor",
                "unknown login",
                "security",
                "wrong sku",
                "reroute",
                "damaged",
                "label",
                "broken",
                "cannot find the box",
            )
        ):
            return True
        if priority == "high" and (state.customer_tier == "premium" or state.sentiment == "angry"):
            return True
        if len(state.history) >= 2 and priority in {"medium", "high"}:
            return True
        return False

    def _choose_resolution(
        self,
        text: str,
        state: State,
        department: str,
        priority: str,
        escalate: bool,
    ) -> str:
        shipping_manual_signals = ("damaged", "broken", "claim", "cannot find the box", "wrong sku", "label", "reroute", "event")
        technical_manual_signals = ("security", "unknown login", "deadline")
        billing_manual_signals = ("chargeback", "manager", "supervisor", "promised")

        if department == "billing":
            if escalate and (any(keyword in text for keyword in billing_manual_signals) or len(state.history) >= 2):
                return "manual_review"
            if "discount" in text and "quote" in text:
                return "refund"
            if has_refund_intent(text) and not looks_like_policy_question(text):
                return "refund"
            return "follow_up"

        if department == "technical":
            if escalate and any(keyword in text for keyword in technical_manual_signals):
                return "manual_review"
            return "troubleshoot"

        if department == "shipping":
            if priority == "high" and any(keyword in text for keyword in shipping_manual_signals):
                return "manual_review"
            return "follow_up"

        if escalate and state.customer_tier == "premium":
            return "manual_review"
        return "follow_up"


def run_baseline(seed: int = DEFAULT_SEED) -> dict[str, float]:
    set_random_seed(seed)
    task_sets = load_all_tasks()
    agent = RuleBasedSupportAgent(seed=seed)
    level_scores: dict[str, list[float]] = {"easy": [], "medium": [], "hard": []}

    for level, tasks in task_sets.items():
        env = SupportRoutingEnv(tasks=tasks, seed=seed)
        for task in tasks:
            state = env.reset(task=task)
            print("START")
            print(f"task_id: {task.id}")
            print()

            done = False
            final_score = 0.0
            while not done:
                action = agent.act(state)
                state, reward, done, info = env.step(action)
                print("STEP")
                print(f"action: {format_action_for_log(action)}")
                print(f"reward: {reward:.4f}")
                print()
                final_score = info.get("final_score", info.get("episode_score", 0.0))

            level_scores[level].append(final_score)
            print("END")
            print(f"final_score: {final_score:.4f}")
            print()

    averages = {level: round(mean(scores), 4) for level, scores in level_scores.items()}
    for level in ("easy", "medium", "hard"):
        print(f"average_score[{level}]: {averages[level]:.4f}")

    return averages
