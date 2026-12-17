"""Stage output_schema reaches the provider API (US-032).

The stage schema is the single source of truth: pipelines pass it into
generate, generate puts it on LLMRequest, and each handler converts it
to its provider's structured-output parameter. No schema means nothing
is passed (prompt-only), and there is no config-level fallback.
"""
import copy
import importlib
import pkgutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

import auraflux_core
from auraflux_core.core.agents.base import BaseAgent
from auraflux_core.core.clients.handlers.gemini_handler import GeminiHandler
from auraflux_core.core.clients.handlers.openai_handler import (
    OpenAIHandler, _strict_output_schema)
from auraflux_core.core.schemas.agents import AgentConfig
from auraflux_core.core.schemas.clients import LLMRequest, LLMResponse
from auraflux_core.core.schemas.messages import (Message, OutputFormat,
                                                 PromptConfig, StageSpec,
                                                 SystemPromptSpec)

SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def _config(with_schema=True):
    stages = {
        "plan": StageSpec(
            templates={"default": "Plan {topic}"},
            template_variables={"topic": "t"},
            output_format=OutputFormat.JSON,
            output_schema=SCHEMA,
        ),
        "free": StageSpec(
            templates={"default": "Free {topic}"},
            template_variables={"topic": "t"},
        ),
    } if with_schema else {}
    return AgentConfig(
        name="SchemaAgent",
        provider="test",
        model="test-model",
        pipeline_name="plan_and_execute",
        prompt_config=PromptConfig(
            system=SystemPromptSpec(templates={"default": "sys"}),
            stages=stages,
        ),
    )


class _Agent(BaseAgent):
    pass


def _agent(with_schema=True):
    client_manager = MagicMock()
    client_manager.generate = AsyncMock(
        return_value=LLMResponse(text='{"answer": "ok"}', token_usage=1)
    )
    return _Agent(config=_config(with_schema), client_manager=client_manager)


def test_stage_output_schema_lookup():
    agent = _agent()
    assert agent.stage_output_schema("plan") == SCHEMA
    # Stage without a schema passes nothing (prompt-only).
    assert agent.stage_output_schema("free") is None
    assert agent.stage_output_schema("missing") is None
    assert agent.stage_output_schema(None) is None


def test_config_has_no_output_schema():
    assert "output_schema" not in AgentConfig.model_fields


@pytest.mark.asyncio
async def test_generate_puts_stage_schema_on_request():
    agent = _agent()
    await agent.generate(
        [Message(role="user", content="hi", name="User")],
        output_schema=agent.stage_output_schema("plan"),
    )
    request = agent.client_manager.generate.call_args[0][0]
    assert request.output_schema == SCHEMA
    assert request.output_format == "JSON"


@pytest.mark.asyncio
async def test_generate_without_schema_passes_nothing():
    agent = _agent()
    await agent.generate([Message(role="user", content="hi", name="User")])
    request = agent.client_manager.generate.call_args[0][0]
    assert request.output_schema is None


def _request(output_schema=SCHEMA):
    return LLMRequest(
        provider="test",
        model="test-model",
        messages=[Message(role="user", content="hi", name="User")],
        output_format="JSON" if output_schema else None,
        output_schema=output_schema,
    )


def test_gemini_handler_uses_response_schema():
    handler = GeminiHandler.__new__(GeminiHandler)
    config = handler._generate_content_config(_request())
    assert config.response_schema == SCHEMA
    assert config.response_mime_type == "application/json"
    config = handler._generate_content_config(_request(output_schema=None))
    assert config.response_schema is None


@pytest.mark.asyncio
async def test_openai_handler_uses_response_format_json_schema():
    handler = OpenAIHandler.__new__(OpenAIHandler)
    handler.config = SimpleNamespace(id="test")
    handler.logger = MagicMock()
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"answer": "ok"}'))],
        usage=SimpleNamespace(total_tokens=1),
    )
    handler.client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=AsyncMock(return_value=completion))
        )
    )
    await handler.generate(_request())
    kwargs = handler.client.chat.completions.create.call_args.kwargs
    assert kwargs["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "stage_output", "schema": SCHEMA, "strict": True},
    }

    await handler.generate(_request(output_schema=None))
    kwargs = handler.client.chat.completions.create.call_args.kwargs
    assert "response_format" not in kwargs


def test_strict_conversion_makes_optional_nullable_and_closes_objects():
    loose = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "required": ["name"],
        "properties": {
            "name": {"type": "string"},
            "kind": {"type": "string", "enum": ["a", "b"]},
            "nested": {
                "type": "object",
                "properties": {"flag": {"type": "boolean"}},
            },
            "free": {"type": "object"},
        },
    }
    original = copy.deepcopy(loose)
    converted = _strict_output_schema(loose)

    assert loose == original  # input schema is not mutated
    assert "$schema" not in converted
    assert converted["required"] == ["name", "kind", "nested", "free"]
    assert converted["additionalProperties"] is False
    assert converted["properties"]["name"] == {"type": "string"}
    assert converted["properties"]["kind"] == {
        "type": ["string", "null"], "enum": ["a", "b", None],
    }
    nested = converted["properties"]["nested"]
    assert nested["type"] == ["object", "null"]
    assert nested["required"] == ["flag"]
    assert nested["additionalProperties"] is False
    assert nested["properties"]["flag"] == {"type": ["boolean", "null"]}
    # Free-form objects cannot be expressed in strict mode; they close
    # to an empty object (null remains allowed because it was optional).
    assert converted["properties"]["free"] == {
        "type": ["object", "null"],
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }


def _all_stage_output_schemas():
    """Every *_OUTPUT_SCHEMA constant in the package, deduped by identity.

    Discovery (instead of a hand-kept list) means a future stage schema
    is compliance-checked as soon as it is defined.
    """
    found = {}
    for module_info in pkgutil.walk_packages(
        auraflux_core.__path__, prefix="auraflux_core."
    ):
        module = importlib.import_module(module_info.name)
        for name in dir(module):
            if name.endswith("OUTPUT_SCHEMA"):
                value = getattr(module, name)
                if isinstance(value, dict):
                    found[id(value)] = (name, value)
    return sorted(found.values())


def _is_nullable(schema):
    schema_type = schema.get("type")
    if isinstance(schema_type, list) and "null" in schema_type:
        return True
    if None in schema.get("enum", []):
        return True
    return {"type": "null"} in schema.get("anyOf", [])


def _assert_strict(original, converted, path="$"):
    assert "$schema" not in converted, path
    schema_type = converted.get("type")
    is_object = (
        schema_type == "object"
        or (isinstance(schema_type, list) and "object" in schema_type)
        or "properties" in converted
    )
    if is_object:
        assert converted.get("additionalProperties") is False, path
        assert converted.get("required") == list(
            converted.get("properties", {})
        ), path
    original_required = original.get("required") or []
    for name, prop in converted.get("properties", {}).items():
        original_prop = original.get("properties", {})[name]
        if name not in original_required:
            assert _is_nullable(prop), f"{path}.{name} must allow null"
        _assert_strict(original_prop, prop, f"{path}.{name}")
    if isinstance(converted.get("items"), dict):
        _assert_strict(original["items"], converted["items"], f"{path}[]")
    for index, branch in enumerate(converted.get("anyOf", [])):
        if isinstance(branch, dict) and branch != {"type": "null"}:
            _assert_strict(
                original["anyOf"][index], branch, f"{path}.anyOf[{index}]"
            )


def test_all_stage_schemas_convert_to_openai_strict():
    schemas = _all_stage_output_schemas()
    # Guard against discovery silently finding nothing.
    assert len(schemas) >= 19
    for name, schema in schemas:
        original = copy.deepcopy(schema)
        converted = _strict_output_schema(schema)
        assert schema == original, f"{name} was mutated"
        assert converted["type"] == "object", name
        _assert_strict(schema, converted, name)
