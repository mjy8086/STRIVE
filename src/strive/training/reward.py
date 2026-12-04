"""Progression-aware reward for the reinforcement stage of the Temporal Change Agent."""

from __future__ import annotations

import json
from typing import Any, Mapping

from ..constants import DISEASE_FINDINGS
from ..parsing import parse_temporal_response
from ..schemas import ChangeState

DETECTION_LEVEL: dict[ChangeState, str] = {
    ChangeState.NEW: "change",
    ChangeState.INCREASED: "change",
    ChangeState.STABLE: "change",
    ChangeState.DECREASED: "change",
    ChangeState.RESOLVED: "change",
    ChangeState.NONE: "none",
}

COARSE_LEVEL: dict[ChangeState, str] = {
    ChangeState.NEW: "worsening",
    ChangeState.INCREASED: "worsening",
    ChangeState.DECREASED: "improving",
    ChangeState.RESOLVED: "improving",
    ChangeState.STABLE: "stable",
    ChangeState.NONE: "none",
}

FINE_LEVEL: dict[ChangeState, str] = {state: state.value for state in ChangeState}

REWARD_LEVELS: tuple[dict[ChangeState, str], ...] = (
    DETECTION_LEVEL,
    COARSE_LEVEL,
    FINE_LEVEL,
)


def _macro_f1(predicted: list[str], target: list[str]) -> float:
    """Average the per-class F1 over the classes that the response or the target uses."""

    labels = sorted(set(target) | set(predicted))
    scores = []
    for label in labels:
        true_positive = sum(
            1
            for expected, actual in zip(target, predicted, strict=True)
            if expected == label == actual
        )
        false_positive = sum(
            1
            for expected, actual in zip(target, predicted, strict=True)
            if actual == label and expected != label
        )
        false_negative = sum(
            1
            for expected, actual in zip(target, predicted, strict=True)
            if expected == label and actual != label
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(0.0 if denominator == 0 else 2 * true_positive / denominator)
    return sum(scores) / len(scores) if scores else 0.0


def progression_reward(
    predicted: Mapping[str, ChangeState], target: Mapping[str, ChangeState]
) -> float:
    """Average the detection, coarse-direction, and fine-state agreement."""

    scores = [
        _macro_f1(
            [level[predicted[finding]] for finding in DISEASE_FINDINGS],
            [level[target[finding]] for finding in DISEASE_FINDINGS],
        )
        for level in REWARD_LEVELS
    ]
    return sum(scores) / len(scores)


def _completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    return str(completion[-1]["content"])


def _decode_target(value: Any) -> dict[str, ChangeState]:
    raw = json.loads(value) if isinstance(value, str) else value
    return {
        finding: ChangeState(raw.get(finding, ChangeState.NONE.value))
        for finding in DISEASE_FINDINGS
    }


def temporal_reward(
    completions: list[Any], target: list[Any], **kwargs: Any
) -> list[float]:
    """Reward callable for GRPO over sampled Temporal Change Agent responses."""

    rewards = []
    for completion, encoded in zip(completions, target, strict=True):
        try:
            predicted = parse_temporal_response(_completion_text(completion))
        except ValueError:
            # A sample that does not follow the response format earns no reward.
            rewards.append(0.0)
            continue
        rewards.append(progression_reward(predicted, _decode_target(encoded)))
    return rewards
