from voxshield.risk.context_engine import ContextEngine
from voxshield.risk.schemas import ContextInput


def test_context_engine_emits_only_explicit_positive_indicators() -> None:
    context = ContextInput(
        "s",
        financial_action_requested=True,
        sensitive_information_requested=None,
        urgency_indicator=False,
        context_source="operator",
        context_timestamp=12.0,
    )
    indicators = ContextEngine().analyze(context)
    assert [indicator.indicator_id for indicator in indicators] == ["FINANCIAL_ACTION_REQUESTED"]
    assert indicators[0].reliability == 0.8
    assert indicators[0].timestamp == 12.0


def test_context_engine_preserves_role_mismatch_as_supporting_evidence() -> None:
    context = ContextInput(
        "s",
        claimed_speaker_role="finance_manager",
        expected_speaker_role="employee",
    )
    indicators = ContextEngine().analyze(context)
    assert indicators[0].indicator_id == "CLAIMED_EXPECTED_ROLE_MISMATCH"
    assert indicators[0].relevance < 1.0
