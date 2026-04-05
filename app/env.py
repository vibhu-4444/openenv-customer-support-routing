from __future__ import annotations

import random
from typing import Any

from pydantic import ValidationError

from app.grader import SupportRoutingGrader
from app.models import Action, State, StepResult, Task
from app.utils import STEP_SEQUENCE


class SupportRoutingEnv:
    def __init__(self, tasks: list[Task], seed: int = 42):
        if not tasks:
            raise ValueError("SupportRoutingEnv requires at least one task.")

        self._tasks = list(tasks)
        self._rng = random.Random(seed)
        self._grader = SupportRoutingGrader()
        self._current_task: Task | None = None
        self._current_step_index = 0
        self._episode_score = 0.0
        self._chosen_action: Action | None = None
        self._done = False

    def reset(self, task: Task | None = None) -> State:
        self._current_task = task or self._rng.choice(self._tasks)
        self._current_step_index = 0
        self._episode_score = 0.0
        self._chosen_action = None
        self._done = False
        return self.state()

    def state(self) -> State:
        if self._current_task is None:
            raise RuntimeError("Environment is not initialized. Call reset() first.")
        return self._build_state()

    def step(self, action: Action | dict[str, Any]) -> tuple[State, float, bool, dict[str, Any]]:
        if self._current_task is None:
            raise RuntimeError("Environment is not initialized. Call reset() first.")

        if self._done:
            info = {"message": "Episode already completed.", "episode_score": round(self._episode_score, 4)}
            return self.state(), 0.0, True, info

        try:
            validated_action = action if isinstance(action, Action) else Action.model_validate(action)
        except ValidationError as exc:
            info = {"validation_error": str(exc), "episode_score": round(self._episode_score, 4)}
            return self.state(), 0.0, False, info

        step_name, required_fields = STEP_SEQUENCE[self._current_step_index]
        missing_fields = [field for field in required_fields if getattr(validated_action, field) is None]
        if missing_fields:
            info = {
                "validation_error": f"Missing required fields for step '{step_name}': {', '.join(missing_fields)}",
                "episode_score": round(self._episode_score, 4),
            }
            return self.state(), 0.0, False, info

        reward = 0.0
        component_scores: dict[str, float] = {}
        applied_payload: dict[str, Any] = {}
        ignored_fields: list[str] = []
        for field_name, field_value in validated_action.compact().items():
            if field_name in required_fields:
                applied_payload[field_name] = field_value
            else:
                ignored_fields.append(field_name)

        step_action = Action.model_validate(applied_payload)
        for field_name in required_fields:
            component_reward = self._grader.grade_component(self._current_task, step_action, field_name)
            component_scores[field_name] = round(component_reward, 4)
            reward += component_reward

        merged_payload = self._chosen_action.compact() if self._chosen_action is not None else {}
        merged_payload.update(applied_payload)
        self._chosen_action = Action.model_validate(merged_payload)
        self._episode_score += reward
        self._current_step_index += 1
        self._done = self._current_step_index >= len(STEP_SEQUENCE)

        if self._done:
            self._episode_score = self._grader.grade_action(self._current_task, self._chosen_action)

        info = {
            "step_name": step_name,
            "component_scores": component_scores,
            "episode_score": round(self._episode_score, 4),
        }
        if ignored_fields:
            info["ignored_fields"] = ignored_fields
        if self._done:
            info["final_score"] = round(self._episode_score, 4)
            info["expected_action"] = self._current_task.expected_action.compact()
            info["score_breakdown"] = self._grader.score_breakdown(self._current_task, self._chosen_action)

        result = StepResult(
            next_state=self._build_state(),
            reward=round(reward, 4),
            done=self._done,
            info=info,
        )
        return result.next_state, result.reward, result.done, result.info

    def _build_state(self) -> State:
        if self._current_task is None:
            raise RuntimeError("Environment is not initialized. Call reset() first.")

        if self._done:
            step_index = 4
            current_step = "completed"
            allowed_fields: list[str] = []
            notes = ["Episode completed. Call reset() to load a new ticket."]
        else:
            step_name, fields = STEP_SEQUENCE[self._current_step_index]
            step_index = self._current_step_index + 1
            current_step = step_name
            allowed_fields = list(fields)
            notes = [f"Submit values for: {', '.join(fields)}"]

        return State(
            task_id=self._current_task.id,
            difficulty=self._current_task.difficulty,
            ticket_text=self._current_task.ticket_text,
            customer_tier=self._current_task.customer_tier,
            sentiment=self._current_task.sentiment,
            history=list(self._current_task.history),
            step_index=step_index,
            current_step=current_step,
            allowed_fields=allowed_fields,
            chosen_action=self._chosen_action.model_copy(deep=True) if self._chosen_action else None,
            score=round(self._episode_score, 4),
            done=self._done,
            notes=notes,
        )
