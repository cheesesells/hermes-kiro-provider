"""Prompt-caching wire format, capability catalog, profile hooks and the cachePoint-rejection retry."""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from types import SimpleNamespace

import pytest

from provider import client, credentials
from provider.credentials import KiroAuthError
from provider.translate import body_has_cache_points, build_request, strip_cache_points

CP = {"cachePoint": {"type": "default"}}
CP_VALUE = {"type": "default"}


def _caps():
    """The capabilities module the client actually uses (other tests reload the module object)."""
    return sys.modules[client.cache_point_supported.__module__]


@pytest.fixture
def profile_home(tmp_path):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    caps = _caps()
    caps._CATALOG.clear()
    token = set_hermes_home_override(tmp_path / "profile")
    try:
        yield caps
    finally:
        reset_hermes_home_override(token)
        caps._CATALOG.clear()


def _expected_id(scope: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"hermes-kiro:{scope}").hex


def _tools(chars: int = 200) -> list[dict]:
    return [{"type": "function", "function": {"name": "read_file", "description": "x" * chars, "parameters": {"type": "object", "properties": {}}}}]


def _conversation(turns: int, size: int = 50) -> list[dict]:
    """``turns`` messages alternating user/assistant, ending with a user message (the current one)."""
    return [{"role": "user" if index % 2 == 0 else "assistant", "content": f"{index}:" + "y" * size} for index in range(turns)]


def _marked(body: dict) -> list[str]:
    """Where a cachePoint sits in the body, as stable labels."""
    state = body["conversationState"]
    found = []
    current = state["currentMessage"]["userInputMessage"]
    if "cachePoint" in current:
        found.append("current")
    tools = current.get("userInputMessageContext", {}).get("tools", [])
    if tools and tools[-1] == CP:
        found.append("tools")
    for index, item in enumerate(state.get("history", [])):
        inner = item.get("userInputMessage") or item.get("assistantResponseMessage")
        if "cachePoint" in inner:
            found.append(f"history[{index}]")
    return found


# ---- profile hooks -------------------------------------------------------------------------


def test_profile_conversation_id_is_stable_per_scope_and_prefers_cache_scope():
    import provider

    profile = provider.KiroProfile(name="kiro-test")
    extra, top = profile.build_api_kwargs_extras(session_id="s1", cache_scope_id="lineage")
    assert top == {}
    assert extra["conversation_id"] == _expected_id("lineage")
    # compression rotates session_id but keeps the lineage scope: the id must not move.
    rotated, _ = profile.build_api_kwargs_extras(session_id="s2", cache_scope_id="lineage")
    assert rotated["conversation_id"] == extra["conversation_id"]
    assert profile.build_api_kwargs_extras(session_id="s1")[0]["conversation_id"] == _expected_id("s1")
    assert profile.build_api_kwargs_extras(session_id="s1")[0] == profile.build_api_kwargs_extras(session_id="s1")[0]
    assert provider._conversation_id_for_scope("s1") == _expected_id("s1")
    assert len(extra["conversation_id"]) == 32


@pytest.mark.parametrize("kwargs", [{}, {"session_id": None}, {"session_id": ""}, {"session_id": "   ", "cache_scope_id": ""}])
def test_profile_omits_conversation_id_without_a_scope(kwargs):
    import provider

    profile = provider.KiroProfile(name="kiro-test")
    assert profile.build_api_kwargs_extras(**kwargs) == ({}, {})


def test_profile_forwards_reasoning_config_and_copies_it():
    import provider

    profile = provider.KiroProfile(name="kiro-test")
    config = {"enabled": True, "effort": "high"}
    extra, top = profile.build_api_kwargs_extras(reasoning_config=config)
    assert (extra, top) == ({"reasoning": config}, {})
    assert extra["reasoning"] is not config
    assert profile.build_api_kwargs_extras(reasoning_config={})[0] == {}
    assert profile.build_api_kwargs_extras(reasoning_config=None)[0] == {}
    both = profile.build_api_kwargs_extras(reasoning_config=config, session_id="s")[0]
    assert both == {"reasoning": config, "conversation_id": _expected_id("s")}


def test_profile_build_extra_body_adds_conversation_id_for_session():
    import provider

    profile = provider.KiroProfile(name="kiro-test")
    assert profile.build_extra_body(session_id="abc") == {"conversation_id": _expected_id("abc")}
    assert profile.build_extra_body(session_id="") == {}
    assert profile.build_extra_body() == {}
    assert profile.build_extra_body(session_id=None, model="x") == {}


# ---- KiroClient._create --------------------------------------------------------------------


def _create_bodies(instance, **kwargs):
    bodies = []

    def fake_events(body):
        bodies.append(body)
        yield "assistantResponseEvent", {"content": "OK"}

    instance._events = fake_events
    instance.chat.completions.create(**kwargs)
    return bodies


def _conversation_id(body: dict) -> str:
    return body["conversationState"]["conversationId"]


def test_create_forwards_conversation_id_from_extra_body(profile_home):
    instance = client.KiroClient()
    messages = [{"role": "user", "content": "hi"}]
    bodies = _create_bodies(instance, model="gpt-5.6-terra", messages=messages, extra_body={"conversation_id": "fixed-id"})
    assert _conversation_id(bodies[0]) == "fixed-id"


def test_create_derives_conversation_id_from_prompt_cache_key(profile_home):
    instance = client.KiroClient()
    messages = [{"role": "user", "content": "hi"}]
    bodies = _create_bodies(instance, model="gpt-5.6-terra", messages=messages, extra_body={"prompt_cache_key": "thread-9"})
    assert _conversation_id(bodies[0]) == _expected_id("thread-9")
    # an explicit conversation_id wins over the key
    bodies = _create_bodies(instance, model="gpt-5.6-terra", messages=messages, extra_body={"prompt_cache_key": "thread-9", "conversation_id": "explicit"})
    assert _conversation_id(bodies[0]) == "explicit"


def test_create_without_scope_mints_a_fresh_id_each_call(profile_home):
    instance = client.KiroClient()
    messages = [{"role": "user", "content": "hi"}]
    ids = [_conversation_id(_create_bodies(instance, model="claude-haiku-4.5", messages=messages, extra_body=extra)[0]) for extra in (None, {}, {"reasoning": {"enabled": False}})]
    assert len(set(ids)) == 3
    assert all(len(value) == 32 and int(value, 16) >= 0 for value in ids)
    assert uuid.UUID(ids[0]).version == 4


def test_create_never_sends_top_level_system_prompt(profile_home):
    instance = client.KiroClient()
    messages = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    body = _create_bodies(instance, model="gpt-5.6-terra", messages=messages, extra_body={"conversation_id": "c"})[0]
    assert "systemPrompt" not in body
    assert "systemPrompt" not in json.dumps(body)


def test_create_places_cache_points_only_for_supported_models(profile_home):
    instance = client.KiroClient()
    big = [{"role": "user", "content": "z" * 4000}]
    supported = _create_bodies(instance, model="claude-sonnet-5.5", messages=big)[0]
    assert _marked(supported) == ["current"]
    unsupported = _create_bodies(instance, model="deepseek-3.2", messages=big)[0]
    assert "cachePoint" not in json.dumps(unsupported)
    # claude-opus-4.5 needs 4096 tokens (12288 chars) per checkpoint
    opus = _create_bodies(instance, model="claude-opus-4.5", messages=big)[0]
    assert "cachePoint" not in json.dumps(opus)
    opus_large = _create_bodies(instance, model="claude-opus-4.5", messages=[{"role": "user", "content": "z" * 13000}])[0]
    assert _marked(opus_large) == ["current"]


def test_create_uses_catalog_limits(profile_home):
    caps = profile_home
    caps.record_prompt_caching_capabilities([
        {"modelId": "tiny-cache", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 4, "minimumTokensPerCacheCheckpoint": 10}},
    ])
    instance = client.KiroClient()
    body = _create_bodies(instance, model="tiny-cache", messages=[{"role": "user", "content": "q" * 40}])[0]
    assert _marked(body) == ["current"]


# ---- capabilities --------------------------------------------------------------------------


def test_builtin_unsupported_models_and_default_limits(profile_home):
    caps = profile_home
    for model in ("deepseek-3.2", "minimax-m2.5", "minimax-m2.1", "glm-5", "qwen3-coder-next"):
        assert caps.cache_point_supported(model) is False
        assert caps.prompt_caching_limits(model)[0] == 0
    assert caps.cache_point_supported("claude-sonnet-5.5") is True
    assert caps.cache_point_supported("never-heard-of-it") is True
    assert caps.prompt_caching_limits("claude-sonnet-5.5") == (4, 1024)
    for model in ("claude-opus-4.5", "claude-opus-4.6", "claude-haiku-4.5"):
        assert caps.prompt_caching_limits(model) == (4, 4096)


def test_list_available_models_records_prompt_caching(profile_home):
    caps = profile_home
    caps.record_prompt_caching_capabilities([
        {"modelId": "gpt-5.6-terra", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 2, "minimumTokensPerCacheCheckpoint": 2048}},
        {"modelId": "huge-max", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 99, "minimumTokensPerCacheCheckpoint": 1}},
        {"modelId": "odd-values", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": "many", "minimumTokensPerCacheCheckpoint": -5}},
        {"modelId": "deepseek-3.2", "promptCaching": {"supportsPromptCaching": False}},
        {"modelId": "glm-5", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 4, "minimumTokensPerCacheCheckpoint": 1024}},
        {"modelId": "no-block"},
        "junk",
        {"promptCaching": {"supportsPromptCaching": True}},
    ])
    assert caps.prompt_caching_limits("gpt-5.6-terra") == (2, 2048)
    assert caps.prompt_caching_limits("huge-max") == (4, 1)
    assert caps.prompt_caching_limits("odd-values") == (4, 1024)
    assert caps.cache_point_supported("deepseek-3.2") is False
    assert caps.prompt_caching_limits("deepseek-3.2")[0] == 0
    # the live catalog overrides the built-in default
    assert caps.cache_point_supported("glm-5") is True
    assert caps.cache_point_supported("no-block") is True


def test_list_model_ids_records_catalog_capabilities(profile_home, monkeypatch):
    caps = profile_home
    payload = {"models": [
        {"modelId": "gpt-5.6-terra", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 3, "minimumTokensPerCacheCheckpoint": 512}},
        {"modelId": "deepseek-3.2", "promptCaching": {"supportsPromptCaching": False}},
    ]}
    monkeypatch.setattr(client, "get_credentials", lambda **_: SimpleNamespace(profile_arn="arn:x", api_region="us-east-1"))
    monkeypatch.setattr(client, "_rest", lambda *_args, **_kwargs: payload)
    assert client.list_model_ids() == ["gpt-5.6-terra", "deepseek-3.2"]
    assert caps.prompt_caching_limits("gpt-5.6-terra") == (3, 512)
    assert caps.cache_point_supported("deepseek-3.2") is False


def test_mark_cache_point_unsupported_persists_and_survives_restart(profile_home):
    caps = profile_home
    assert caps.cache_point_supported("claude-sonnet-5.5") is True
    caps.mark_cache_point_unsupported("claude-sonnet-5.5")
    assert caps.cache_point_supported("claude-sonnet-5.5") is False
    assert caps.prompt_caching_limits("claude-sonnet-5.5")[0] == 0
    cache_file = credentials.state_dir() / "model-capabilities.json"
    data = json.loads(cache_file.read_text())
    assert data == {"additionalModelRequestFieldsUnsupportedModels": [], "cachePointUnsupportedModels": ["claude-sonnet-5.5"]}
    assert oct(cache_file.stat().st_mode & 0o777) == "0o600"
    caps._MEMORY.clear()  # a fresh process reads the file again
    assert caps.cache_point_supported("claude-sonnet-5.5") is False
    assert caps.cache_point_supported("claude-haiku-4.5") is True


def test_cache_point_list_is_only_written_when_non_empty(profile_home):
    caps = profile_home
    caps.mark_additional_model_request_fields_unsupported("minimax-m2.5")
    cache_file = credentials.state_dir() / "model-capabilities.json"
    assert json.loads(cache_file.read_text()) == {"additionalModelRequestFieldsUnsupportedModels": ["minimax-m2.5"]}
    caps.mark_cache_point_unsupported("some-model")
    assert json.loads(cache_file.read_text()) == {
        "additionalModelRequestFieldsUnsupportedModels": ["minimax-m2.5"],
        "cachePointUnsupportedModels": ["some-model"],
    }
    # marking additional-fields later must keep the cachePoint list
    caps.mark_additional_model_request_fields_unsupported("other")
    data = json.loads(cache_file.read_text())
    assert data["cachePointUnsupportedModels"] == ["some-model"]
    assert data["additionalModelRequestFieldsUnsupportedModels"] == ["minimax-m2.5", "other"]


def test_atomic_write_signature_stays_backwards_compatible(tmp_path):
    caps = _caps()
    target = tmp_path / "model-capabilities.json"
    caps._atomic_write(target, {"b", "a"})
    assert json.loads(target.read_text()) == {"additionalModelRequestFieldsUnsupportedModels": ["a", "b"]}


@pytest.mark.parametrize("payload", [
    {"cachePointUnsupportedModels": 42},
    {"cachePointUnsupportedModels": "nope"},
    {"cachePointUnsupportedModels": ["ok", 7]},
    ["not-an-object"],
])
def test_invalid_cache_point_schema_is_ignored(profile_home, payload):
    caps = profile_home
    cache_file = credentials.state_dir() / "model-capabilities.json"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text(json.dumps(payload))
    assert caps.cache_point_supported("ok") is True


def test_cache_point_list_is_read_from_disk_alongside_additional_fields(profile_home):
    caps = profile_home
    cache_file = credentials.state_dir() / "model-capabilities.json"
    cache_file.parent.mkdir(parents=True)
    cache_file.write_text(json.dumps({"additionalModelRequestFieldsUnsupportedModels": ["a"], "cachePointUnsupportedModels": ["b"]}))
    assert caps.additional_model_request_fields_supported("a") is False
    assert caps.additional_model_request_fields_supported("b") is True
    assert caps.cache_point_supported("b") is False
    assert caps.cache_point_supported("a") is True


def test_cache_point_write_failure_keeps_process_memory(profile_home, monkeypatch):
    caps = profile_home
    monkeypatch.setattr(caps, "_atomic_write", lambda *_args: (_ for _ in ()).throw(OSError("disk full")))
    caps.mark_cache_point_unsupported("claude-sonnet-5.5")
    assert caps.cache_point_supported("claude-sonnet-5.5") is False


# ---- 400 cachePoint fallback ---------------------------------------------------------------


def _reject(message: str) -> client.KiroHTTPError:
    return client.KiroHTTPError(400, json.dumps({"reason": "REQUEST_BODY_INVALID", "message": message}).encode())


def _ok_response():
    return SimpleNamespace(read=lambda _: b"", release_conn=lambda: None)


def _cacheable_body(model="claude-sonnet-5.5", effort=None):
    return build_request([{"role": "user", "content": "z" * 4000}], [], model, effort, "cid", cache_point=True)


@pytest.mark.parametrize("message", ["Unknown field cachePoint in userInputMessage", "unexpected property 'cache_point'"])
def test_cache_point_rejection_is_cached_and_retried_once(profile_home, monkeypatch, message):
    caps = profile_home
    instance = client.KiroClient()
    bodies = []

    def fake_open(body, **_):
        bodies.append(json.loads(json.dumps(body)))
        if len(bodies) == 1:
            raise _reject(message)
        return _ok_response()

    monkeypatch.setattr(instance, "_open", fake_open)
    original = _cacheable_body()
    assert body_has_cache_points(original)
    assert list(instance._events(original)) == []
    assert len(bodies) == 2
    assert "cachePoint" in json.dumps(bodies[0])
    assert "cachePoint" not in json.dumps(bodies[1])
    assert bodies[1]["conversationState"]["conversationId"] == "cid"
    assert caps.cache_point_supported("claude-sonnet-5.5") is False
    assert "cachePoint" in json.dumps(original)  # caller's body is not mutated


def test_cache_point_retry_happens_only_once(profile_home, monkeypatch):
    instance = client.KiroClient()
    bodies = []

    def fake_open(body, **_):
        bodies.append(body)
        raise _reject("bad cachePoint")

    monkeypatch.setattr(instance, "_open", fake_open)
    with pytest.raises(KiroAuthError, match="Kiro runtime failed"):
        list(instance._events(_cacheable_body()))
    assert len(bodies) == 2


def test_unrelated_400_with_cache_points_is_not_retried_or_cached(profile_home, monkeypatch):
    caps = profile_home
    instance = client.KiroClient()
    bodies = []

    def fake_open(body, **_):
        bodies.append(body)
        raise _reject("tool schema is invalid")

    monkeypatch.setattr(instance, "_open", fake_open)
    with pytest.raises(KiroAuthError):
        list(instance._events(_cacheable_body()))
    assert len(bodies) == 1
    assert caps.cache_point_supported("claude-sonnet-5.5") is True


def test_cache_point_400_without_cache_points_in_body_is_not_retried(profile_home, monkeypatch):
    instance = client.KiroClient()
    calls = []

    def fake_open(body, **_):
        calls.append(body)
        raise _reject("bad cachePoint")

    monkeypatch.setattr(instance, "_open", fake_open)
    body = build_request([{"role": "user", "content": "short"}], [], "claude-sonnet-5.5", None, "cid")
    with pytest.raises(KiroAuthError):
        list(instance._events(body))
    assert len(calls) == 1


def test_cache_point_and_additional_fields_rejections_combine(profile_home, monkeypatch):
    caps = profile_home
    instance = client.KiroClient()
    bodies = []

    def fake_open(body, **_):
        bodies.append(json.loads(json.dumps(body)))
        if len(bodies) == 1:
            raise _reject("Unknown field cachePoint")
        if len(bodies) == 2:
            raise _reject("additionalModelRequestFields is not supported for this model")
        return _ok_response()

    monkeypatch.setattr(instance, "_open", fake_open)
    body = _cacheable_body(effort={"reasoningEffort": "high"})
    assert list(instance._events(body)) == []
    assert len(bodies) == 3
    assert "cachePoint" in json.dumps(bodies[0]) and "additionalModelRequestFields" in bodies[0]
    assert "cachePoint" not in json.dumps(bodies[1]) and "additionalModelRequestFields" in bodies[1]
    assert "cachePoint" not in json.dumps(bodies[2]) and "additionalModelRequestFields" not in bodies[2]
    assert caps.cache_point_supported("claude-sonnet-5.5") is False
    assert caps.additional_model_request_fields_supported("claude-sonnet-5.5") is False


def test_additional_fields_rejection_first_then_cache_point(profile_home, monkeypatch):
    instance = client.KiroClient()
    bodies = []

    def fake_open(body, **_):
        bodies.append(json.loads(json.dumps(body)))
        if len(bodies) == 1:
            raise _reject("additionalModelRequestFields is not supported for this model")
        if len(bodies) == 2:
            raise _reject("Unknown field cachePoint")
        return _ok_response()

    monkeypatch.setattr(instance, "_open", fake_open)
    assert list(instance._events(_cacheable_body(effort={"reasoningEffort": "high"}))) == []
    assert len(bodies) == 3
    assert "cachePoint" not in json.dumps(bodies[2]) and "additionalModelRequestFields" not in bodies[2]


def test_cached_cache_point_rejection_omits_cache_points_sync_async_and_stream(profile_home):
    caps = profile_home
    caps.mark_cache_point_unsupported("claude-sonnet-5.5")
    instance = client.KiroClient()
    bodies = []

    def fake_events(body):
        bodies.append(body)
        yield "assistantResponseEvent", {"content": "OK"}

    instance._events = fake_events
    kwargs = {"model": "claude-sonnet-5.5", "messages": [{"role": "user", "content": "z" * 4000}]}
    assert instance.chat.completions.create(**kwargs).choices[0].message.content == "OK"

    async def nonstream():
        return await instance.chat.completions.create(**kwargs)

    assert asyncio.run(nonstream()).choices[0].message.content == "OK"
    assert list(instance.chat.completions.create(**kwargs, stream=True))[-1].choices[0].finish_reason == "stop"
    assert len(bodies) == 3
    assert all("cachePoint" not in json.dumps(body) for body in bodies)


# ---- translate: cachePoint placement -------------------------------------------------------


def _build(messages, tools=None, **kwargs):
    kwargs.setdefault("min_cache_tokens", 10)  # 30 characters
    return build_request(messages, tools, "claude-sonnet-5.5", None, "cid", **kwargs)


def test_cache_points_are_off_by_default():
    body = build_request(_conversation(5, 4000), _tools(5000), "claude-sonnet-5.5", None)
    assert "cachePoint" not in json.dumps(body)


def test_tools_checkpoint_is_the_last_tool_entry():
    body = _build([{"role": "user", "content": "hi"}], _tools(200), cache_point=True)
    tools = body["conversationState"]["currentMessage"]["userInputMessage"]["userInputMessageContext"]["tools"]
    assert tools[-1] == CP and len(tools) == 2
    assert "toolSpecification" in tools[0]
    assert _marked(body) == ["tools"]


def test_short_prefixes_get_no_checkpoint():
    body = _build([{"role": "user", "content": "hi"}], _tools(5), cache_point=True, min_cache_tokens=1024)
    assert _marked(body) == []
    assert "cachePoint" not in json.dumps(body)


def test_threshold_is_three_characters_per_token():
    below = _build([{"role": "user", "content": "a" * 29}], cache_point=True)
    assert _marked(below) == []
    at = _build([{"role": "user", "content": "a" * 30}], cache_point=True)
    assert _marked(at) == ["current"]
    assert at["conversationState"]["currentMessage"]["userInputMessage"]["cachePoint"] == CP_VALUE


def test_history_gets_last_message_and_sliding_anchor():
    body = _build(_conversation(5), _tools(200), cache_point=True)
    assert len(body["conversationState"]["history"]) == 4
    assert _marked(body) == ["tools", "history[1]", "history[3]"]
    last = body["conversationState"]["history"][3]["assistantResponseMessage"]
    assert last["cachePoint"] == CP_VALUE


def test_two_message_history_anchors_the_first_when_it_is_long_enough():
    messages = _conversation(3)
    long_first = _build([dict(messages[0], content="f" * 40), *messages[1:]], cache_point=True)
    assert _marked(long_first) == ["history[0]", "history[1]"]
    short_first = _build([dict(messages[0], content="f"), messages[1], dict(messages[2], content="z" * 100)], cache_point=True)
    assert _marked(short_first) == ["history[1]"]


def test_single_history_message_is_marked():
    body = _build([{"role": "assistant", "content": "a" * 100}, {"role": "user", "content": "go"}], cache_point=True)
    assert len(body["conversationState"]["history"]) == 1
    assert _marked(body) == ["history[0]"]


def test_empty_history_marks_current_user_message_only():
    body = _build([{"role": "user", "content": "q" * 100}], _tools(200), cache_point=True)
    assert sorted(_marked(body)) == ["current", "tools"]


def test_budget_limits_checkpoints():
    full = _build(_conversation(7), _tools(200), cache_point=True)
    assert _marked(full) == ["tools", "history[3]", "history[5]"]
    one = _build(_conversation(7), _tools(200), cache_point=True, max_cache_checkpoints=1)
    assert _marked(one) == ["tools"]
    two = _build(_conversation(7), _tools(200), cache_point=True, max_cache_checkpoints=2)
    assert _marked(two) == ["tools", "history[5]"]
    none = _build(_conversation(7), _tools(200), cache_point=True, max_cache_checkpoints=0)
    assert "cachePoint" not in json.dumps(none)
    negative = _build(_conversation(7), _tools(200), cache_point=True, max_cache_checkpoints=-3)
    assert "cachePoint" not in json.dumps(negative)


def test_never_more_than_four_checkpoints():
    body = _build(_conversation(21, 5000), _tools(5000), cache_point=True, max_cache_checkpoints=50)
    assert json.dumps(body).count('"cachePoint"') <= 4


def test_cache_point_requires_flag_even_with_budget():
    body = _build(_conversation(5), _tools(200), cache_point=False, max_cache_checkpoints=4)
    assert "cachePoint" not in json.dumps(body)


def test_tool_result_turns_can_carry_checkpoints():
    messages = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "t1", "content": "r" * 100},
        {"role": "assistant", "content": "done " * 10},
        {"role": "user", "content": "again"},
    ]
    body = _build(messages, _tools(200), cache_point=True)
    assert _marked(body)[0] == "tools"
    assert "history[3]" in _marked(body)


def test_system_prompt_is_never_a_top_level_field():
    body = _build([{"role": "system", "content": "s" * 100}, {"role": "user", "content": "hi"}], cache_point=True)
    assert "systemPrompt" not in body


# ---- translate: strip_cache_points ---------------------------------------------------------


def test_strip_cache_points_matches_a_request_built_without_them():
    messages, tools = _conversation(5), _tools(200)
    with_points = _build(messages, tools, cache_point=True)
    without = _build(messages, tools, cache_point=False)
    assert body_has_cache_points(with_points) is True
    stripped = strip_cache_points(with_points)
    assert stripped == without
    assert body_has_cache_points(stripped) is False
    assert body_has_cache_points(without) is False


def test_strip_cache_points_does_not_mutate_the_input():
    body = _build(_conversation(5), _tools(200), cache_point=True)
    snapshot = json.loads(json.dumps(body))
    stripped = strip_cache_points(body)
    assert body == snapshot
    assert stripped is not body
    assert "cachePoint" not in json.dumps(stripped)


def test_strip_cache_points_handles_current_message_marker_and_foreign_bodies():
    body = _build([{"role": "user", "content": "q" * 100}], cache_point=True)
    assert "cachePoint" in body["conversationState"]["currentMessage"]["userInputMessage"]
    assert "cachePoint" not in json.dumps(strip_cache_points(body))
    assert strip_cache_points({}) == {}
    assert strip_cache_points({"conversationState": "odd"}) == {"conversationState": "odd"}


def test_strip_cache_points_keeps_tool_schema_properties_named_cache_point():
    tools = [{"type": "function", "function": {"name": "t", "description": "d" * 100, "parameters": {"type": "object", "properties": {"cachePoint": {"type": "string"}}}}}]
    body = _build([{"role": "user", "content": "hi"}], tools, cache_point=True)
    stripped = strip_cache_points(body)
    schema = stripped["conversationState"]["currentMessage"]["userInputMessage"]["userInputMessageContext"]["tools"]
    assert len(schema) == 1
    assert schema[0]["toolSpecification"]["inputSchema"]["json"]["properties"] == {"cachePoint": {"type": "string"}}


def test_top_level_prompt_cache_key(profile_home):
    instance = client.KiroClient()
    kwargs = dict(model="gpt-5.6-terra", messages=_conversation(1), prompt_cache_key="scope")
    assert _conversation_id(_create_bodies(instance, **kwargs)[0]) == _expected_id("scope")
    body = _create_bodies(instance, **kwargs, extra_body={"conversation_id": "explicit"})[0]
    assert _conversation_id(body) == "explicit"


def test_sliding_anchor_checks_its_own_prefix():
    messages = _conversation(5, 2)
    messages[2]["content"] = "x" * 5000
    assert _marked(_build(messages, cache_point=True, min_cache_tokens=1024)) == ["history[3]"]


def test_catalog_follows_profile(profile_home, tmp_path, monkeypatch):
    import provider
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    caps = profile_home
    monkeypatch.setattr(provider, "list_model_ids", lambda: [credentials.state_dir().parent.name])
    caps.record_prompt_caching_capabilities([{"modelId": "a", "promptCaching": {"supportsPromptCaching": False}}])
    assert provider.profile.fallback_models == ("profile",)
    other = tmp_path / "other"
    other.mkdir()
    token = set_hermes_home_override(other)
    try:
        assert caps.cache_point_supported("a")
        assert provider.profile.fallback_models == ("other",)
        caps.record_prompt_caching_capabilities([{"modelId": "a", "promptCaching": {"supportsPromptCaching": True}}])
    finally:
        reset_hermes_home_override(token)
    assert not caps.cache_point_supported("a")
    assert provider.profile.fallback_models == ("profile",)


def test_new_catalog_can_restore_support_and_respects_zero_budget(profile_home):
    caps = profile_home
    catalog = [{"modelId": "a", "promptCaching": {"supportsPromptCaching": True}},
               {"modelId": "b", "promptCaching": {"supportsPromptCaching": True, "maximumCacheCheckpointsPerRequest": 0}}]
    caps.record_prompt_caching_capabilities(catalog)
    caps.mark_cache_point_unsupported("a")
    assert not caps.cache_point_supported("a")
    caps.record_prompt_caching_capabilities(catalog)
    caps._MEMORY.clear()
    assert caps.cache_point_supported("a")
    assert caps.prompt_caching_limits("b")[0] == 0


@pytest.mark.parametrize("failure", ["open", "read", "short"])
def test_no_model_veto_for_failed_retry_or_short_prefix(profile_home, monkeypatch, failure):
    instance = client.KiroClient()
    attempts = []

    def fake_open(body, **_):
        attempts.append(body_has_cache_points(body))
        if attempts[-1] or failure == "open":
            raise _reject("cachePoint prefix below minimum tokens" if failure == "short" else "Unknown field cachePoint")
        if failure == "read":
            return SimpleNamespace(read=lambda _: (_ for _ in ()).throw(OSError("stream failed")))
        return _ok_response()

    monkeypatch.setattr(instance, "_open", fake_open)
    if failure != "short":
        with pytest.raises(KiroAuthError if failure == "open" else OSError):
            list(instance._events(_cacheable_body()))
    else:
        assert list(instance._events(_cacheable_body())) == []
    assert attempts == [True, False]
    assert profile_home.cache_point_supported("claude-sonnet-5.5")
