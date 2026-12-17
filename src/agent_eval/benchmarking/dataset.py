"""Load benchmark cases and human annotations from separate files."""

import json
from pathlib import Path

from pydantic import ValidationError

from src.agent_eval.benchmarking.models import BenchmarkCase, HumanAnnotation


def load_benchmark_dataset(path: str | Path) -> list[BenchmarkCase]:
    """Load JSONL cases and report parse/validation failures with line numbers."""
    source = Path(path)
    cases: list[BenchmarkCase] = []
    seen: set[str] = set()
    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                case = BenchmarkCase.model_validate(json.loads(line))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid benchmark record at {source}:{line_number}: {exc}") from exc
            if case.trajectory_id in seen:
                raise ValueError(f"Duplicate trajectory_id {case.trajectory_id!r} at {source}:{line_number}")
            seen.add(case.trajectory_id)
            cases.append(case)
    return cases


def load_annotations(path: str | Path) -> list[HumanAnnotation]:
    """Load reviewer annotations from a JSON array, independent of case loading."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid annotation JSON in {source}: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError(f"Human annotation file must contain a JSON array: {source}")
    annotations: list[HumanAnnotation] = []
    seen: set[str] = set()
    for index, item in enumerate(raw, start=1):
        try:
            annotation = HumanAnnotation.model_validate(item)
        except ValidationError as exc:
            raise ValueError(f"Invalid annotation record #{index} in {source}: {exc}") from exc
        if annotation.trajectory_id in seen:
            raise ValueError(f"Duplicate trajectory_id {annotation.trajectory_id!r} in {source}")
        seen.add(annotation.trajectory_id)
        annotations.append(annotation)
    return annotations
