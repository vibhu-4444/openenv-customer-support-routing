from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CustomerTier = Literal["free", "premium"]
Sentiment = Literal["positive", "neutral", "angry"]
Department = Literal["billing", "technical", "shipping", "general"]
Priority = Literal["low", "medium", "high"]
ResolutionType = Literal["refund", "troubleshoot", "follow_up", "manual_review"]
Difficulty = Literal["easy", "medium", "hard"]


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: Department | None = None
    priority: Priority | None = None
    escalate: bool | None = None
    resolution_type: ResolutionType | None = None

    @model_validator(mode="after")
    def ensure_at_least_one_field(self) -> "Action":
        if all(
            value is None
            for value in (
                self.department,
                self.priority,
                self.escalate,
                self.resolution_type,
            )
        ):
            raise ValueError("Action must contain at least one decision field.")
        return self

    def compact(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    difficulty: Difficulty
    ticket_text: str = Field(min_length=10)
    customer_tier: CustomerTier
    sentiment: Sentiment
    history: list[str] = Field(default_factory=list)
    expected_action: Action
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def ensure_expected_action_is_complete(self) -> "Task":
        expected = self.expected_action
        required_values = (
            expected.department,
            expected.priority,
            expected.escalate,
            expected.resolution_type,
        )
        if any(value is None for value in required_values):
            raise ValueError("expected_action must define all routing fields.")
        return self


class State(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    difficulty: Difficulty
    ticket_text: str
    customer_tier: CustomerTier
    sentiment: Sentiment
    history: list[str] = Field(default_factory=list)
    step_index: int = Field(ge=1, le=4)
    current_step: str
    allowed_fields: list[str] = Field(default_factory=list)
    chosen_action: Action | None = None
    score: float = Field(ge=0.0, le=1.0)
    done: bool = False
    notes: list[str] = Field(default_factory=list)


class StepResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    next_state: State
    reward: float = Field(ge=0.0, le=1.0)
    done: bool
    info: dict[str, Any] = Field(default_factory=dict)
