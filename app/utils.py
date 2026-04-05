from __future__ import annotations

import json
import os
import random
from typing import TYPE_CHECKING

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from app.models import Action, CustomerTier, Sentiment

API_BASE_URL = os.getenv("API_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME")
HF_TOKEN = os.getenv("HF_TOKEN")

DEFAULT_SEED = 42
COMPONENT_WEIGHTS: dict[str, float] = {
    "department": 0.4,
    "priority": 0.2,
    "escalate": 0.2,
    "resolution_type": 0.2,
}
STEP_SEQUENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("department", ("department",)),
    ("priority", ("priority",)),
    ("resolution", ("escalate", "resolution_type")),
)

BILLING_KEYWORDS = {
    "charge",
    "charged",
    "billing",
    "invoice",
    "refund",
    "payment",
    "subscription",
    "renewal",
    "credit",
    "coupon",
    "discount",
    "tax id",
    "tax",
    "overage",
    "prorated",
    "downgrade",
    "cancel",
    "card",
    "billed",
}
TECHNICAL_KEYWORDS = {
    "error",
    "bug",
    "login",
    "password",
    "reset",
    "api",
    "app",
    "dashboard",
    "sync",
    "integration",
    "500",
    "failed",
    "failing",
    "timeout",
    "auth",
    "authentication",
    "export",
    "crash",
    "upload",
    "analytics",
    "report",
    "website",
}
SHIPPING_KEYWORDS = {
    "delivery",
    "delivered",
    "shipment",
    "shipping",
    "package",
    "tracking",
    "label",
    "warehouse",
    "damaged",
    "missing",
    "late",
    "arrive",
    "arrived",
    "reroute",
    "address",
    "carrier",
    "sku",
    "slip",
    "order",
    "box",
}
GENERAL_KEYWORDS = {
    "question",
    "whether",
    "timeline",
    "how",
    "what",
    "do you offer",
    "can you tell",
    "availability",
    "support importing",
}
CRITICAL_KEYWORDS = {
    "chargeback",
    "fraud",
    "security",
    "unknown login",
    "manager",
    "supervisor",
    "blocked",
    "production",
    "outage",
    "damaged",
    "missing",
    "wrong sku",
    "today",
    "tomorrow",
    "urgent",
    "immediate",
    "deadline",
}
MANUAL_REVIEW_KEYWORDS = {
    "chargeback",
    "fraud",
    "manager",
    "supervisor",
    "damaged",
    "missing",
    "wrong sku",
    "unknown login",
    "security",
    "promised",
    "blocked",
    "reroute",
    "event",
    "deadline",
}
QUESTION_ONLY_KEYWORDS = {
    "can you confirm",
    "do you offer",
    "whether",
    "what is",
    "what's",
    "how do",
    "tell me",
}
REFUND_INTENT_KEYWORDS = {
    "refund",
    "charged",
    "double charged",
    "billed",
    "credit",
    "overage",
    "cancel",
    "invoice higher",
    "partial refund",
}


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_base_url: str | None = API_BASE_URL
    model_name: str | None = MODEL_NAME
    hf_token: str | None = HF_TOKEN


def get_runtime_config() -> RuntimeConfig:
    return RuntimeConfig()


def create_openai_client() -> OpenAI:
    client = OpenAI()
    return client


def set_random_seed(seed: int = DEFAULT_SEED) -> None:
    random.seed(seed)


def normalize_text(value: str) -> str:
    return " ".join(value.lower().strip().split())


def combine_ticket_text(ticket_text: str, history: list[str] | None = None) -> str:
    history = history or []
    joined_history = " ".join(history)
    return normalize_text(f"{ticket_text} {joined_history}")


def keyword_score(text: str, keywords: set[str]) -> int:
    return sum(1 for keyword in keywords if keyword in text)


def infer_department_scores(text: str) -> dict[str, int]:
    scores = {
        "billing": keyword_score(text, BILLING_KEYWORDS),
        "technical": keyword_score(text, TECHNICAL_KEYWORDS),
        "shipping": keyword_score(text, SHIPPING_KEYWORDS),
        "general": keyword_score(text, GENERAL_KEYWORDS),
    }
    if all(score == 0 for score in scores.values()):
        scores["general"] = 1
    elif sum(1 for department, score in scores.items() if department != "general" and score > 0) > 1:
        scores["general"] = max(scores["general"], 1)
    return scores


def infer_plausible_departments(text: str) -> set[str]:
    scores = infer_department_scores(text)
    return {department for department, score in scores.items() if score > 0} or {"general"}


def severity_score(
    text: str,
    customer_tier: "CustomerTier",
    sentiment: "Sentiment",
    history: list[str] | None = None,
) -> int:
    history = history or []
    score = 0
    if sentiment == "angry":
        score += 2
    elif sentiment == "neutral":
        score += 1

    if customer_tier == "premium":
        score += 1

    if len(history) >= 2:
        score += 1

    score += keyword_score(text, CRITICAL_KEYWORDS)
    return score


def requires_manual_review(text: str) -> bool:
    return keyword_score(text, MANUAL_REVIEW_KEYWORDS) > 0


def looks_like_policy_question(text: str) -> bool:
    return keyword_score(text, QUESTION_ONLY_KEYWORDS) > 0


def has_refund_intent(text: str) -> bool:
    return keyword_score(text, REFUND_INTENT_KEYWORDS) > 0


def priority_distance(expected: str, predicted: str) -> int:
    ordering = {"low": 0, "medium": 1, "high": 2}
    return abs(ordering[expected] - ordering[predicted])


def format_action_for_log(action: "Action") -> str:
    return json.dumps(action.compact(), sort_keys=False)
