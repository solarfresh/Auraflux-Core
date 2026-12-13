"""State-machine tests for the Forward Exploration routing gate (#71).

Unified routing rule: each framing item is audited independently; at
least one qualified (non-paraphrase) item proceeds to Stage 3
(synthesis), rejected items are discarded and do not veto qualified
ones, and the run ends only when zero items were produced or all items
were rejected.
"""

import pytest

from auraflux_core.canvases.exploration.agents import (
    ForwardExplorationQueryAgent,
)
from auraflux_core.core.schemas.pipelines import ValidationResult


@pytest.fixture
def agent(mock_agent_config, mock_client_manager):
    return ForwardExplorationQueryAgent(
        config=mock_agent_config, client_manager=mock_client_manager
    )


def _item(name, paraphrase=False):
    return {"perspective": name, "sub_question": f"{name}?", "_paraphrase": paraphrase}


def _merged(agent, items):
    verdicts = [
        {"item_id": f"item-{i + 1}", "verdict": "rejected" if item["_paraphrase"] else "qualified"}
        for i, item in enumerate(items)
    ]
    return agent.merge_refined_plan(
        {}, {"items": items}, {"verdicts": verdicts},
        ValidationResult(is_valid=False, reasons=[]),
    )


@pytest.mark.parametrize(
    "items, expect_bypass",
    [
        ([], True),  # 0 items -> end
        ([_item("a", paraphrase=True)], True),  # 1 rejected -> end
        ([_item("a")], False),  # 1 qualified -> Stage 3
        (
            [_item("a", paraphrase=True), _item("b", paraphrase=True)],
            True,
        ),  # 2 rejected -> end
        (
            [_item("a"), _item("b", paraphrase=True)],
            False,
        ),  # 1 qualified + 1 rejected -> Stage 3 with the qualified item
        ([_item("a"), _item("b")], False),  # 2 qualified -> Stage 3
    ],
)
def test_routing_gate_six_cases(agent, items, expect_bypass):
    plan_output = _merged(agent, items)
    assert agent.should_bypass_synthesis({}, plan_output, []) is expect_bypass


def test_rejected_item_not_in_stage3_input(agent):
    plan_output = _merged(agent, [_item("kept"), _item("dropped", paraphrase=True)])
    context = agent.get_synthesis_context({"query": "q"}, plan_output, [])
    perspectives = [item["perspective"] for item in context["kept_framing_items"]]
    assert perspectives == ["kept"]


def test_audit_context_is_blind_and_invalid_verdicts_end_run(agent):
    context = agent.get_plan_refinement_context(
        {"query": "q"}, {"items": [_item("a")]},
        ValidationResult(is_valid=False, reasons=[]),
    )
    assert context["items"] == [{"item_id": "item-1", "sub_question": "a?"}]
    plan_output = agent.merge_refined_plan(
        {}, {"items": [_item("a")]}, {"verdicts": []},
        ValidationResult(is_valid=False, reasons=[]),
    )
    assert plan_output["kept_framing_items"] == []


def test_final_output_envelope(agent):
    proposal = {"type": "claim", "proposition": "p", "extension_question": "q?"}
    assert agent.parse_final_output({}, {}, '{"proposals": [%s]}' % __import__("json").dumps(proposal)) == {
        "proposals": [proposal], "termination_reason": "completed"}
    assert agent.parse_final_output({}, {}, '{"proposals": []}') == {
        "proposals": [], "termination_reason": "no_proposals"}
    assert agent.parse_final_output({}, {"raw_items": []}, "") == {
        "proposals": [], "termination_reason": "no_framing_items"}
    assert agent.parse_final_output({}, {"raw_items": [_item("a")]}, "") == {
        "proposals": [], "termination_reason": "all_rejected"}


def test_config_defaults_and_registry():
    from auraflux_core.agents import AGENT_REGISTRY
    from auraflux_core.canvases.exploration.schemas import (
        ForwardExplorationQueryAgentConfig,
    )

    config = ForwardExplorationQueryAgentConfig(provider="p", model="m")
    assert config.name == "ForwardExplorationQueryAgent"
    assert config.max_refine_retries == 2
    assert config.audit_validation_retries == 1
    assert list(config.prompt_config.stages) == ["plan", "plan_refinement", "synthesis"]
    impl = AGENT_REGISTRY["ForwardExplorationQueryAgent"]
    assert impl.agent_class is ForwardExplorationQueryAgent
    assert impl.config_class is ForwardExplorationQueryAgentConfig


@pytest.mark.parametrize(
    "verdicts",
    [
        [{"item_id": "item-9", "verdict": "qualified"}],  # unknown id
        [{"item_id": "item-1", "verdict": "qualified"},
         {"item_id": "item-1", "verdict": "rejected"}],  # duplicate / wrong count
        [{"item_id": "item-1", "verdict": "maybe"}],  # invalid value
    ],
)
def test_invalid_verdicts_end_run(agent, verdicts):
    plan_output = agent.merge_refined_plan(
        {}, {"items": [_item("a")]}, {"verdicts": verdicts},
        ValidationResult(is_valid=False, reasons=[]),
    )
    assert plan_output["kept_framing_items"] == []


@pytest.mark.asyncio
async def test_invalid_verdicts_retry_with_feedback_then_succeed(agent):
    invalid = agent.merge_refined_plan(
        {}, {"items": [_item("a")]}, {"verdicts": []},
        ValidationResult(is_valid=False, reasons=[]),
    )
    assert invalid["audit_attempts"] == 1
    assert "exactly one verdict" in invalid["audit_error"]
    validation = await agent.inspect_plan_output({}, invalid)
    assert validation.is_valid is False
    context = agent.get_plan_refinement_context({}, invalid, validation)
    assert "exactly one verdict" in context["audit_feedback"]
    retried = agent.merge_refined_plan(
        {}, invalid, {"verdicts": [{"item_id": "item-1", "verdict": "qualified"}]},
        validation,
    )
    assert len(retried["kept_framing_items"]) == 1
    assert agent.should_bypass_synthesis({}, retried, []) is False


@pytest.mark.asyncio
async def test_invalid_verdicts_exhaust_retry_as_audit_failed(agent):
    plan = {"items": [_item("a")]}
    for _ in range(2):
        plan = agent.merge_refined_plan(
            {}, plan, {"verdicts": []},
            ValidationResult(is_valid=False, reasons=[]),
        )
    validation = await agent.inspect_plan_output({}, plan)
    assert validation.is_valid is True
    assert agent.parse_final_output({}, plan, "") == {
        "proposals": [], "termination_reason": "audit_failed"}
