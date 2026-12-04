import json

from strive.constants import DISEASE_FINDINGS
from strive.schemas import ChangeState
from strive.training.reward import progression_reward, temporal_reward


def _states(**overrides):
    states = {finding: ChangeState.NONE for finding in DISEASE_FINDINGS}
    for finding, value in overrides.items():
        states[finding.replace("_", " ")] = ChangeState(value)
    return states


def test_an_exact_prediction_reaches_the_maximum_reward():
    target = _states(Edema="increased", Atelectasis="stable")
    assert progression_reward(target, target) == 1.0


def test_direction_preserving_errors_outrank_reversals_and_omissions():
    target = _states(Edema="new")
    preserved = progression_reward(_states(Edema="increased"), target)
    reversed_direction = progression_reward(_states(Edema="decreased"), target)
    omitted = progression_reward(_states(), target)
    assert preserved > reversed_direction
    assert preserved > omitted
    assert 0.0 < reversed_direction


def test_reward_callable_scores_sampled_completions():
    target = json.dumps({"Edema": "increased"})
    completions = [
        [
            {
                "role": "assistant",
                "content": '<think>x</think><answer>[{"finding":"Edema","direction":"increased"}]</answer>',
            }
        ],
        [{"role": "assistant", "content": "not a valid response"}],
    ]
    rewards = temporal_reward(completions, [target, target])
    assert rewards[0] == 1.0
    assert rewards[1] == 0.0
