"""Structured results shared across the CLI and tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def _serialize_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, list):
        return [_serialize_value(item) for item in value]
    if isinstance(value, tuple):
        return [_serialize_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _serialize_value(item) for key, item in value.items()}
    return value


@dataclass(slots=True)
class DecodeResult:
    valid: bool
    value: int | None
    rotation: int | None
    confidence: float
    sampled_grid: np.ndarray
    binary_grid: np.ndarray
    threshold: float | None
    rejection_reason: str | None = None
    codeword_distance: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))


@dataclass(slots=True)
class SimulationCaseResult:
    name: str
    valid: bool
    value: int | None
    confidence: float
    rejection_reason: str | None
    output_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))


@dataclass(slots=True)
class SimulationReport:
    input_path: Path
    robust: bool
    cases: list[SimulationCaseResult]
    successful_cases: int

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))


@dataclass(slots=True)
class BenchmarkReport:
    robust: bool
    trials_per_value: int
    total_trials: int
    success_rate: float
    median_confidence: float
    false_positive_rate: float
    per_value_success: dict[int, float]

    def to_dict(self) -> dict[str, Any]:
        return _serialize_value(asdict(self))
