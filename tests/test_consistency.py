from strive.consistency import reconcile_change
from strive.schemas import ChangeState, DiagnosisState


def test_negative_worsening_preserves_improving_direction_when_prior_present():
    assert (
        reconcile_change(DiagnosisState.NEG, ChangeState.INCREASED, prior_present=True)
        == ChangeState.DECREASED
    )


def test_negative_worsening_becomes_none_without_prior_presence():
    assert (
        reconcile_change(DiagnosisState.NEG, ChangeState.NEW, prior_present=False)
        == ChangeState.NONE
    )


def test_positive_resolved_becomes_decreased():
    assert (
        reconcile_change(DiagnosisState.POS, ChangeState.RESOLVED, prior_present=True)
        == ChangeState.DECREASED
    )


def test_unlabeled_positive_is_completed_as_stable():
    assert (
        reconcile_change(DiagnosisState.POS, ChangeState.NONE, prior_present=False)
        == ChangeState.STABLE
    )


def test_uncertain_state_abstains():
    assert (
        reconcile_change(DiagnosisState.UNC, ChangeState.NEW, prior_present=False)
        == ChangeState.NEW
    )
