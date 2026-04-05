from __future__ import annotations

import json
from pathlib import Path

from app.models import Difficulty, Task

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILES: dict[Difficulty, str] = {
    "easy": "easy_tasks.json",
    "medium": "medium_tasks.json",
    "hard": "hard_tasks.json",
}


def _load_raw_json(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_tasks(level: Difficulty, data_dir: Path | None = None) -> list[Task]:
    resolved_dir = data_dir or DATA_DIR
    path = resolved_dir / DATA_FILES[level]
    raw_tasks = _load_raw_json(path)
    tasks = [Task.model_validate(raw_task) for raw_task in raw_tasks]

    if len(tasks) < 10:
        raise ValueError(f"{path.name} must contain at least 10 tasks.")

    task_ids = [task.id for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError(f"{path.name} contains duplicate task ids.")

    for task in tasks:
        if task.difficulty != level:
            raise ValueError(f"Task {task.id} has difficulty {task.difficulty}, expected {level}.")

    return sorted(tasks, key=lambda item: item.id)


def load_all_tasks(data_dir: Path | None = None) -> dict[Difficulty, list[Task]]:
    return {level: load_tasks(level, data_dir=data_dir) for level in ("easy", "medium", "hard")}
