"""Small OpenAI-chat to Kiro conversationState translation layer."""
from __future__ import annotations

import base64
import binascii
import copy
import json
import uuid
from typing import Any

_EMPTY = "Please proceed with the task."
_TOOL = "Tool results provided."
_EMPTY_SCHEMA = {"type": "object", "properties": {}}
_SCHEMA_MAPS = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_CHILDREN = frozenset({
    "items", "additionalItems", "contains", "propertyNames", "not",
    "if", "then", "else", "unevaluatedItems", "unevaluatedProperties",
})


def _sanitize_schema(schema: Any) -> Any:
    """Drop JSON-Schema keys Kiro rejects with 400 REQUEST_BODY_INVALID.

    Kiro refuses any tool schema carrying ``additionalProperties`` (either
    value) and an empty ``required`` array; Hermes schemas include both.
    Neither key is needed for tool dispatch, so strip them recursively.
    Only schema-bearing keywords are traversed, so a property literally named
    ``additionalProperties``/``required`` and ``const``/``enum`` payloads
    survive untouched.
    """
    if not isinstance(schema, dict):
        return schema
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "additionalProperties":
            continue
        if key == "required" and isinstance(value, (list, tuple)) and not value:
            continue
        if key in _SCHEMA_MAPS and isinstance(value, dict):
            cleaned[key] = {name: _sanitize_schema(child) for name, child in value.items()}
        elif (key in _SCHEMA_LISTS or key == "items") and isinstance(value, list):
            cleaned[key] = [_sanitize_schema(child) for child in value]
        elif key in _SCHEMA_CHILDREN:
            cleaned[key] = _sanitize_schema(value)
        else:
            cleaned[key] = value
    return cleaned


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


# Kiro's ImageBlock formats (Bedrock Converse names); OpenAI parts carry a MIME type.
_IMAGE_FORMATS = {"image/png": "png", "image/jpeg": "jpeg", "image/jpg": "jpeg", "image/gif": "gif", "image/webp": "webp"}


def _image_block(part: Any) -> dict | None:
    """OpenAI ``image_url`` part with a base64 data URL -> Kiro image block; anything else -> None.

    Remote http(s) URLs are skipped: Kiro only takes inline bytes, and Hermes' vision tools
    already inline local and fetched images as data URLs before they reach the provider.
    """
    if not isinstance(part, dict) or part.get("type") not in {"image_url", "input_image"}:
        return None
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    if not isinstance(url, str) or not url.startswith("data:") or "," not in url:
        return None
    header, data = url[5:].split(",", 1)
    mime, _, encoding = header.partition(";")
    fmt = _IMAGE_FORMATS.get(mime.strip().lower())
    if fmt is None or encoding.strip().lower() != "base64":
        return None
    try:
        base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError):
        return None
    return {"format": fmt, "source": {"bytes": data}}


def _images(*messages: dict) -> list[dict]:
    """Image blocks from the content lists of ``messages``, in order."""
    blocks: list[dict] = []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            blocks.extend(block for part in content if (block := _image_block(part)) is not None)
    return blocks


def _tool_specs(tools: Any, messages: list[dict]) -> list[dict]:
    """Keep definitions for replayed tool calls; Kiro rejects orphaned results."""
    specs: dict[str, dict] = {}
    for tool in tools or []:
        fn = tool.get("function", {}) if isinstance(tool, dict) else {}
        name = fn.get("name")
        if name:
            specs[name] = {"toolSpecification": {"name": name, "description": fn.get("description") or name, "inputSchema": {"json": _sanitize_schema(fn.get("parameters") or _EMPTY_SCHEMA)}}}
    for message in messages:
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            name = fn.get("name")
            if name and name not in specs:
                specs[name] = {"toolSpecification": {"name": name, "description": name, "inputSchema": {"json": _EMPTY_SCHEMA}}}
    return list(specs.values())


def _assistant(message: dict) -> dict:
    uses = []
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        try:
            arguments = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            arguments = {}
        uses.append({"name": fn.get("name") or "", "toolUseId": call.get("id") or uuid.uuid4().hex, "input": arguments})
    item: dict[str, Any] = {"content": _text(message.get("content"))}
    if uses:
        item["toolUses"] = uses
    return {"assistantResponseMessage": item}


def _tool_result(message: dict) -> dict:
    return {"toolUseId": message.get("tool_call_id") or "", "status": "error" if message.get("is_error") else "success", "content": [{"text": _text(message.get("content")) or "(no output)"}]}


def _tool_turn(messages: list[dict], model: str) -> dict:
    item: dict[str, Any] = {"content": _TOOL, "modelId": model, "origin": "KIRO_CLI", "userInputMessageContext": {"toolResults": [_tool_result(message) for message in messages]}}
    if images := _images(*messages):
        item["images"] = images
    return {"userInputMessage": item}


def conversation_id_for_scope(scope: str) -> str:
    """Stable Kiro conversationId for a cache scope; Kiro routes prompt caches by it."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"hermes-kiro:{scope}").hex


_CACHE_POINT = {"type": "default"}
_CHARS_PER_TOKEN = 3
_MAX_CACHE_CHECKPOINTS = 4


def _cache_point() -> dict[str, dict[str, str]]:
    return {"cachePoint": dict(_CACHE_POINT)}


def _is_cache_point_entry(item: Any) -> bool:
    return isinstance(item, dict) and set(item) == {"cachePoint"}


def _history_message(item: dict) -> dict:
    """The inner message of a history item (``userInputMessage`` or ``assistantResponseMessage``)."""
    for key in ("userInputMessage", "assistantResponseMessage"):
        if isinstance(item.get(key), dict):
            return item[key]
    return {}


def _chars(value: Any) -> int:
    return len(json.dumps(value, separators=(",", ":"), ensure_ascii=False))


def _place_cache_points(user: dict, history: list[dict], specs: list[dict], max_checkpoints: int, min_tokens: int) -> None:
    """Mark stable prefixes of the request with Kiro ``cachePoint`` checkpoints, within the budget.

    Order of priority: end of the tool list, the last history message, a sliding anchor
    earlier in the history, then (with no history) the current user message. Prefixes shorter
    than ``min_tokens`` (estimated at 3 characters per token) are left unmarked.
    """
    budget = min(max(int(max_checkpoints), 0), _MAX_CACHE_CHECKPOINTS)
    threshold = max(int(min_tokens), 1) * _CHARS_PER_TOKEN
    if budget <= 0:
        return
    tools_chars = _chars(specs) if specs else 0
    if specs and tools_chars >= threshold:
        user["userInputMessageContext"]["tools"].append(_cache_point())
        budget -= 1
    if history:
        if budget > 0 and tools_chars + _chars(history) >= threshold:
            _history_message(history[-1])["cachePoint"] = dict(_CACHE_POINT)
            budget -= 1
            if budget > 0 and len(history) >= 3 and tools_chars + _chars(history[:-2]) >= threshold:
                _history_message(history[-3])["cachePoint"] = dict(_CACHE_POINT)
            elif budget > 0 and len(history) == 2:
                first = _history_message(history[0])
                if len(str(first.get("content") or "")) >= threshold:
                    first["cachePoint"] = dict(_CACHE_POINT)
    elif budget > 0 and len(str(user.get("content") or "")) >= threshold:
        user["cachePoint"] = dict(_CACHE_POINT)


def strip_cache_points(body: dict) -> dict:
    """Return a copy of ``body`` without any Kiro ``cachePoint`` marker.

    Only the places build_request writes to are touched, so a tool property that happens to be
    called ``cachePoint`` survives.
    """
    clean = copy.deepcopy(body)
    state = clean.get("conversationState")
    if not isinstance(state, dict):
        return clean
    messages = [item for item in state.get("history") or [] if isinstance(item, dict)]
    current = state.get("currentMessage")
    if isinstance(current, dict):
        messages.append(current)
    for item in messages:
        inner = _history_message(item)
        inner.pop("cachePoint", None)
        context = inner.get("userInputMessageContext")
        if isinstance(context, dict) and isinstance(context.get("tools"), list):
            context["tools"] = [tool for tool in context["tools"] if not _is_cache_point_entry(tool)]
    return clean


def body_has_cache_points(body: dict) -> bool:
    """True when ``body`` carries a Kiro ``cachePoint`` marker that strip_cache_points would remove."""
    return strip_cache_points(body) != body


def build_request(
    messages: list[dict],
    tools: Any,
    model: str,
    effort: dict | None,
    conversation_id: str | None = None,
    *,
    cache_point: bool = False,
    max_cache_checkpoints: int = _MAX_CACHE_CHECKPOINTS,
    min_cache_tokens: int = 1024,
) -> dict:
    instruction_roles = ("system", "developer")
    system = "\n\n".join(_text(m.get("content")) for m in messages if m.get("role") in instruction_roles).strip()
    conversation = [m for m in messages if m.get("role") not in instruction_roles]
    current = conversation.pop() if conversation and conversation[-1].get("role") in {"user", "tool"} else {"role": "user", "content": ""}
    current_tools = [current] if current.get("role") == "tool" else []
    while current_tools and conversation and conversation[-1].get("role") == "tool":
        current_tools.insert(0, conversation.pop())

    system_pending = system
    history: list[dict] = []
    index = 0
    while index < len(conversation):
        message = conversation[index]
        role = message.get("role")
        if role == "assistant":
            history.append(_assistant(message))
        elif role == "user":
            content = _text(message.get("content"))
            if system_pending:
                content = f"{system_pending}\n\n{content}".strip()
                system_pending = ""
            content = content or _EMPTY
            item = {"content": content, "modelId": model, "origin": "KIRO_CLI"}
            if images := _images(message):
                item["images"] = images
            history.append({"userInputMessage": item})
        elif role == "tool":
            grouped = [message]
            while index + 1 < len(conversation) and conversation[index + 1].get("role") == "tool":
                index += 1
                grouped.append(conversation[index])
            history.append(_tool_turn(grouped, model))
        index += 1

    context: dict[str, Any] = {}
    content = _TOOL if current_tools else _text(current.get("content"))
    if system_pending:
        content = f"{system_pending}\n\n{content}".strip()
    user: dict[str, Any] = {"content": content or _EMPTY, "modelId": model, "origin": "KIRO_CLI"}
    if current_tools:
        context["toolResults"] = [_tool_result(message) for message in current_tools]
    if images := _images(*(current_tools or [current])):
        user["images"] = images
    if specs := _tool_specs(tools, conversation + current_tools + ([] if current_tools else [current])):
        context["tools"] = specs
    if context:
        user["userInputMessageContext"] = context
    if cache_point:
        _place_cache_points(user, history, specs if "tools" in context else [], max_cache_checkpoints, min_cache_tokens)
    state: dict[str, Any] = {"chatTriggerType": "MANUAL", "agentTaskType": "vibe", "conversationId": conversation_id or uuid.uuid4().hex, "currentMessage": {"userInputMessage": user}}
    if history:
        state["history"] = history
    body: dict[str, Any] = {"conversationState": state, "agentMode": "vibe"}
    if effort:
        body["additionalModelRequestFields"] = effort
    return body
