from __future__ import annotations

from app.models import Action, Task
from app.utils import (
    COMPONENT_WEIGHTS,
    combine_ticket_text,
    infer_plausible_departments,
    priority_distance,
    requires_manual_review,
    severity_score,
)

RELATED_RESOLUTION_SCORES: dict[str, dict[str, float]] = {
    "refund": {"manual_review": 0.5, "follow_up": 0.25},
    "troubleshoot": {"follow_up": 0.5, "manual_review": 0.25},
    "follow_up": {"manual_review": 0.5, "refund": 0.25, "troubleshoot": 0.25},
    "manual_review": {"follow_up": 0.5, "refund": 0.25, "troubleshoot": 0.25},
}


class SupportRoutingGrader:
    def grade_component(self, task: Task, action: Action, component: str) -> float:
        predicted = getattr(action, component)
        if predicted is None:
            return 0.0

        normalized = self._normalized_component_score(task, component, predicted)
        return normalized * COMPONENT_WEIGHTS[component]

    def grade_action(self, task: Task, action: Action) -> float:
        total = 0.0
        for component in COMPONENT_WEIGHTS:
            total += self.grade_component(task, action, component)
        return round(total, 4)

    def score_breakdown(self, task: Task, action: Action) -> dict[str, float]:
        return {
            component: round(self.grade_component(task, action, component), 4)
            for component in COMPONENT_WEIGHTS
        }

    def _normalized_component_score(self, task: Task, component: str, predicted: object) -> float:
        if component == "department":
            return self._score_department(task, str(predicted))
        if component == "priority":
            return self._score_priority(task, str(predicted))
        if component == "escalate":
            return self._score_escalation(task, bool(predicted))
        if component == "resolution_type":
            return self._score_resolution(task, str(predicted))
        return 0.0

    def _score_department(self, task: Task, predicted: str) -> float:
        expected = task.expected_action.department
        if predicted == expected:
            return 1.0

        if task.difficulty == "easy":
            return 0.0

        text = combine_ticket_text(task.ticket_text, task.history)
        plausible_departments = infer_plausible_departments(text)

        if task.difficulty == "medium":
            if "general" in {predicted, expected} and predicted in plausible_departments:
                return 0.5
            if len(plausible_departments) > 1 and predicted in plausible_departments and expected in plausible_departments:
                return 0.25
            return 0.0

        if predicted in plausible_departments and expected in plausible_departments:
            if "general" in {predicted, expected}:
                return 0.75
            return 0.5
        return 0.0

    def _score_priority(self, task: Task, predicted: str) -> float:
        expected = task.expected_action.priority
        if predicted == expected:
            return 1.0

        if task.difficulty == "easy":
            return 0.0

        distance = priority_distance(expected, predicted)
        if task.difficulty == "medium":
            return 0.5 if distance == 1 else 0.0

        return 0.75 if distance == 1 else 0.0

    def _score_escalation(self, task: Task, predicted: bool) -> float:
        expected = task.expected_action.escalate
        if predicted == expected:
            return 1.0

        if task.difficulty == "easy":
            return 0.0

        text = combine_ticket_text(task.ticket_text, task.history)
        severity = severity_score(text, task.customer_tier, task.sentiment, task.history)

        if task.difficulty == "medium":
            if expected and not predicted:
                return 0.5 if task.expected_action.priority == "medium" else 0.0
            return 0.5 if severity >= 3 else 0.25

        if expected and not predicted:
            return 0.75 if task.expected_action.priority == "medium" else 0.5
        return 0.75 if severity >= 3 else 0.5

    def _score_resolution(self, task: Task, predicted: str) -> float:
        expected = task.expected_action.resolution_type
        if predicted == expected:
            return 1.0

        if task.difficulty == "easy":
            return 0.0

        base_score = RELATED_RESOLUTION_SCORES.get(expected, {}).get(predicted, 0.0)
        if task.difficulty == "medium":
            return base_score

        text = combine_ticket_text(task.ticket_text, task.history)
        hard_bonus = 0.0
        if predicted == "manual_review" and requires_manual_review(text):
            hard_bonus = 0.25
        if predicted == "follow_up" and task.customer_tier == "premium":
            hard_bonus = max(hard_bonus, 0.1)
        return min(0.75, base_score + hard_bonus)
