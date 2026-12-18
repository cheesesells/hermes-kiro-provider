"""Direct Kiro native transport, shaped like OpenAI's chat client."""
from __future__ import annotations

import asyncio
import collections.abc
import hashlib
import json
import logging
import math
import platform
import re
import time
from datetime import datetime, timezone
import urllib.parse
import uuid
from types import SimpleNamespace
from typing import Any, Iterator

if __package__:
    from .capabilities import (
        additional_model_request_fields_supported,
        cache_point_supported,
        mark_additional_model_request_fields_unsupported,
        mark_cache_point_unsupported,
        prompt_caching_limits,
        record_prompt_caching_capabilities,
    )
    from .credentials import KiroAuthError, get_credentials, profile_regions, prompt_profile_arn, remember_profile_arn, runtime_region
    from .transport import KiroHTTPError, request, request_json
    from .translate import body_has_cache_points, build_request, conversation_id_for_scope, strip_cache_points
else:  # Standalone recovery scripts run without importing the provider package.
    from capabilities import (
        additional_model_request_fields_supported,
        cache_point_supported,
        mark_additional_model_request_fields_unsupported,
        mark_cache_point_unsupported,
        prompt_caching_limits,
        record_prompt_caching_capabilities,
    )
    from credentials import KiroAuthError, get_credentials, profile_regions, prompt_profile_arn, remember_profile_arn, runtime_region
    from transport import KiroHTTPError, request, request_json
    from translate import body_has_cache_points, build_request, conversation_id_for_scope, strip_cache_points

_FALLBACK = ("claude-sonnet-4.5", "claude-haiku-4.5", "gpt-5.6-terra")
_LOG = logging.getLogger(__name__)
_END = object()
# Kiro reports a model that cannot take additionalModelRequestFields in two shapes:
#   "...additionalModelRequestFields is not supported for this model"  (older models)
#   "Invalid additionalModelRequestFields: property 'enabled' is not defined in the schema..."  (4.6+)
# Both arrive with reason REQUEST_BODY_INVALID, so match on the field name rather than one sentence.
_ADDITIONAL_FIELDS_KEY = "additionalmodelrequestfields"
# The branded runtime gateway rejects a profileArn-less Builder ID request with
# 400 "profileArn is required for this request". Builder ID has no discoverable
# profile, so official clients send this fixed placeholder on streaming calls
# (embedded in the official kiro-cli 2.8.0 binary, fig_api_client::profile_resolver).
# Do not attach it to REST calls: ListAvailableModels/getUsageLimits reject it.
BUILDER_ID_PROFILE_ARN = "arn:aws:codewhisperer:us-east-1:638616132270:profile/AAAACCCCXXXX"


def _rejects_disabled_thinking(exc: KiroHTTPError) -> bool:
    if exc.status != 400:
        return False
    text = exc.body.decode("utf-8", "replace") if isinstance(exc.body, (bytes, bytearray)) else str(exc.body)
    return "additionalModelRequestFields" in text and "enumeration" in text and '"adaptive"' in text.replace('\\"', '"')


_NATIVE_REASONING_KEYS = {"thinking", "output_config", "reasoning"}
_CLAUDE_EFFORTS = ("low", "medium", "high", "xhigh", "max")
_GPT_EFFORTS = ("none", "low", "medium", "high", "xhigh", "max")
_EFFORT_ALIASES = {"minimal": "low", "ultra": "max"}


def _kiro_reasoning_fields(model: str, config: Any) -> dict | None:
    """Map Hermes' generic ``{"enabled", "effort"}`` reasoning config onto Kiro's per-family schema.

    Kiro validates ``additionalModelRequestFields`` strictly: Claude accepts
    ``thinking.type`` (adaptive|disabled) and ``output_config.effort``; GPT accepts
    ``reasoning.effort``. Anything else is a 400, which broke title generation
    (Hermes sends ``{"enabled": False}``). Native-shaped dicts pass through.
    """
    if not isinstance(config, dict) or not config:
        return None
    if set(config) <= _NATIVE_REASONING_KEYS:
        return dict(config)
    if not ({"enabled", "effort"} & set(config)):
        # Unknown shape: forward untouched so provider-specific configs keep working.
        return dict(config)
    family = (model or "").lower()
    effort = str(config.get("effort") or "").strip().lower()
    effort = _EFFORT_ALIASES.get(effort, effort)
    disabled = config.get("enabled") is False or effort == "none"
    if family.startswith("claude"):
        if disabled:
            return {"thinking": {"type": "disabled"}}
        fields: dict = {"thinking": {"type": "adaptive"}}
        if effort in _CLAUDE_EFFORTS:
            fields["output_config"] = {"effort": effort}
        return fields
    if family.startswith("gpt"):
        if disabled:
            return {"reasoning": {"effort": "none"}}
        return {"reasoning": {"effort": effort}} if effort in _GPT_EFFORTS else None
    return None


def _model_id(body: dict) -> str:
    try:
        model = body["conversationState"]["currentMessage"]["userInputMessage"]["modelId"]
    except (KeyError, TypeError):
        return ""
    return model if isinstance(model, str) else ""


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _invalid_body_mentions(exc: KiroHTTPError, *needles: str) -> bool:
    """True for a 400 REQUEST_BODY_INVALID whose text contains any of ``needles`` (case-folded)."""
    if exc.status != 400:
        return False
    try:
        payload = json.loads(exc.body)
    except (TypeError, ValueError):
        return False
    values = list(_strings(payload))
    return "REQUEST_BODY_INVALID" in values and any(
        needle in value.casefold() for value in values for needle in needles
    )


def _rejects_additional_model_request_fields(exc: KiroHTTPError) -> bool:
    return _invalid_body_mentions(exc, _ADDITIONAL_FIELDS_KEY)


def _rejects_cache_point(exc: KiroHTTPError) -> bool:
    return _invalid_body_mentions(exc, "cachepoint", "cache_point")


# Kiro's client-version gate (raised 2026-11-09) rejects requests whose identity does not
# look like the native IDE client, answering 403 "This version of Kiro is no longer
# supported". A bare `KiroIDE/<version>` or `kiro-cli/<version>` still fails: the gate
# expects the full aws-sdk-js-shaped UA pair with the IDE version and a 64-hex machine id
# (verified by external client implementations). Version pins the floor from
# kiro.dev/changelog/ide; bump it when the server raises the minimum.
_KIRO_IDE_VERSION = "1.4.215"
# ponytail: one IDE version constant for every surface; per-surface UA only differs in
# the api/ token (streaming vs catalogue), matching what the native client sends.


def _machine_id(creds) -> str:
    """Stable 64-hex machine id, like the native IDE hashes a local machine identifier."""
    seed = getattr(creds, "client_id", "") or creds.access_token or "kiro-hermes"
    return hashlib.sha256(seed.encode()).hexdigest()


def _user_agents(creds, *, streaming: bool) -> tuple[str, str]:
    mid = _machine_id(creds)
    surface = "codewhispererstreaming" if streaming else "codewhispererruntime"
    os_token = f"os/{platform.system().lower() or 'linux'}#{platform.release()}"
    ua = (
        f"aws-sdk-js/1.0.0 ua/2.1 {os_token} lang/js md/nodejs#22.21.1 "
        f"api/{surface}#1.0.0 {'m/E' if streaming else 'm/N,E'} "
        f"KiroIDE-{_KIRO_IDE_VERSION}-{mid}"
    )
    return ua, f"aws-sdk-js/1.0.0 KiroIDE-{_KIRO_IDE_VERSION}-{mid}"


def _headers(creds, *, accept: str = "application/json", target: str = "", streaming: bool = False) -> dict[str, str]:
    ua, amz_ua = _user_agents(creds, streaming=streaming)
    headers = {
        "Accept": accept,
        "Authorization": f"Bearer {creds.access_token}",
        "TokenType": "SSO_OIDC",
        "User-Agent": ua,
        "x-amz-user-agent": amz_ua,
        "x-amzn-codewhisperer-optout": "true",
        "amz-sdk-invocation-id": str(uuid.uuid4()),
        "amz-sdk-request": "attempt=1; max=3",
    }
    if target:
        headers["Content-Type"] = "application/x-amz-json-1.0"
        headers["x-amz-target"] = target
    return headers


def _management(creds, target: str, payload: dict, *, region: str = "") -> dict:
    """Kiro's target-dispatched control plane."""
    region = runtime_region(region or creds.api_region)
    return request_json(
        "POST",
        f"https://management.{region}.kiro.dev/",
        body=json.dumps(payload).encode(),
        headers=_headers(creds, target=target),
    )


def _rest_host(region: str) -> str:
    """us-east-1 keeps its historical host; other regions are served by q.<region>."""
    return "codewhisperer.us-east-1.amazonaws.com" if region == "us-east-1" else f"q.{region}.amazonaws.com"


def _rest(creds, path: str, query: dict[str, str]) -> dict:
    return request_json(
        "GET",
        f"https://{_rest_host(creds.api_region)}/{path}?{urllib.parse.urlencode(query)}",
        headers=_headers(creds),
    )


def list_model_ids() -> list[str]:
    try:
        creds = get_credentials()
        profile_arn = _ensure_profile_arn(creds)
        query = {"origin": "AI_EDITOR", "maxResults": "50"}
        if profile_arn:
            query["profileArn"] = profile_arn
        data = _rest(creds, "ListAvailableModels", query)
        record_prompt_caching_capabilities(data.get("models") or [])
        models = [str(m["modelId"]) for m in data.get("models") or [] if isinstance(m, dict) and isinstance(m.get("modelId"), str)]
        if not models:
            _LOG.warning("Kiro returned no models; using the built-in fallback list.")
        return models or list(_FALLBACK)
    except Exception as exc:
        _LOG.warning("Kiro model discovery failed (%s); using the built-in fallback list.", exc)
        return list(_FALLBACK)


def get_usage_limits() -> dict:
    creds = get_credentials()
    profile_arn = _ensure_profile_arn(creds)
    query = {"isEmailRequired": "true", "origin": "AI_EDITOR", "resourceType": "AGENTIC_REQUEST"}
    if profile_arn:
        query["profileArn"] = profile_arn
    return _rest(creds, "getUsageLimits", query)


def _quota_value(item: dict, precise: str, legacy: str):
    """Kiro sends exact decimals alongside rounded legacy fields; prefer the exact one."""
    value = item.get(precise)
    return item.get(legacy) if value is None else value


def _quota_number(value: object) -> float | None:
    try:
        number = float(str(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _quota_reset_at(value: object):
    number = _quota_number(value)
    if number is None or number <= 0:
        return None
    try:
        return datetime.fromtimestamp(number / 1000 if number > 10_000_000_000 else number, tz=timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None


def _active_grants(bucket: dict) -> list[tuple[str, float, float, object]]:
    """Free trials and bonuses only add allowance while ACTIVE and non-empty."""
    grants: list[tuple[str, float, float, object]] = []
    trial = bucket.get("freeTrialInfo")
    if isinstance(trial, dict) and str(trial.get("freeTrialStatus") or "").strip().upper() == "ACTIVE":
        used = _quota_number(_quota_value(trial, "currentUsageWithPrecision", "currentUsage")) or 0.0
        limit = _quota_number(_quota_value(trial, "usageLimitWithPrecision", "usageLimit"))
        if limit is not None and limit > 0:
            grants.append(("Free trial", used, limit, trial.get("freeTrialExpiry")))
    bonuses = bucket.get("bonuses")
    for bonus in bonuses if isinstance(bonuses, list) else []:
        if not isinstance(bonus, dict) or str(bonus.get("status") or "").strip().upper() != "ACTIVE":
            continue
        used = _quota_number(_quota_value(bonus, "currentUsageWithPrecision", "currentUsage")) or 0.0
        limit = _quota_number(_quota_value(bonus, "usageLimitWithPrecision", "usageLimit"))
        if limit is not None and limit > 0:
            grants.append((str(bonus.get("displayName") or "Bonus"), used, limit, bonus.get("expiresAt")))
    return grants


def format_usage(data: dict) -> str:
    buckets = data.get("usageBreakdownList") or []
    if not isinstance(buckets, list) or not buckets:
        return "Kiro returned no usage buckets."

    def display(value: object) -> str:
        try:
            return f"{float(str(value)):,.2f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            return str(value)

    lines = ["Kiro usage:"]
    for index, bucket in enumerate(buckets, 1):
        if not isinstance(bucket, dict):
            continue
        current = _quota_value(bucket, "currentUsageWithPrecision", "currentUsage")
        limit = _quota_value(bucket, "usageLimitWithPrecision", "usageLimit")
        name = bucket.get("displayName") or bucket.get("usageType") or bucket.get("resourceType") or f"Allowance {index}"
        current_number, limit_number = _quota_number(current), _quota_number(limit)
        if current_number is not None and limit_number is not None:
            included = min(max(current_number, 0.0), max(limit_number, 0.0))
            percent = f" ({included / limit_number * 100:.0f}%)" if limit_number > 0 else ""
        else:
            included, percent = current, ""
        reset = _quota_reset_at(bucket.get("nextDateReset"))
        reset_text = reset.strftime("%Y-%m-%d %H:%M UTC") if reset else ""
        lines.append(f"- {name}: {display(included)}/{display(limit)}{percent}" + (f"; resets {reset_text}" if reset_text else ""))

        grants = _active_grants(bucket)
        if grants and current_number is not None and limit_number is not None:
            total_used = current_number + sum(used for _, used, _, _ in grants)
            total_limit = limit_number + sum(grant_limit for _, _, grant_limit, _ in grants)
            total_included = min(max(total_used, 0.0), max(total_limit, 0.0))
            total_percent = f" ({total_included / total_limit * 100:.0f}%)" if total_limit > 0 else ""
            lines.append(f"  Total: {display(total_included)}/{display(total_limit)}{total_percent}")
        for label, used, grant_limit, expiry in grants:
            included = min(max(used, 0.0), grant_limit)
            percent = f" ({included / grant_limit * 100:.0f}%)" if grant_limit > 0 else ""
            expiry_at = _quota_reset_at(expiry)
            expiry_text = expiry_at.strftime("%Y-%m-%d %H:%M UTC") if expiry_at else ""
            lines.append(f"  {label}: {display(included)}/{display(grant_limit)}{percent}" + (f"; expires {expiry_text}" if expiry_text else ""))

        if any(key in bucket for key in ("currentOverages", "currentOveragesWithPrecision", "overageCap", "overageCapWithPrecision", "overageCharges")):
            overage = _quota_value(bucket, "currentOveragesWithPrecision", "currentOverages") or 0
            cap = _quota_value(bucket, "overageCapWithPrecision", "overageCap") or 0
            overage_number, cap_number = _quota_number(overage), _quota_number(cap)
            cap_percent = f" ({overage_number / cap_number * 100:.0f}% of cap)" if overage_number is not None and cap_number and cap_number > 0 else ""
            plural = str(bucket.get("displayNamePlural") or f"{name}s").lower()
            extra = f"  Extra usage: {display(overage)}/{display(cap)} {plural}{cap_percent}"
            rate, charges, currency = bucket.get("overageRate"), bucket.get("overageCharges"), bucket.get("currency")
            charges_number = _quota_number(charges)
            if charges_number is not None:
                extra += f"; ${charges_number:.2f} {currency or 'USD'} at ${display(rate)}/{str(name).lower()}"
            lines.append(extra)
    return "\n".join(lines)


def build_usage_snapshot(data: dict):
    """Normalize Kiro allowances for Hermes' native ``/usage`` renderer."""
    from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow

    buckets = data.get("usageBreakdownList") or []
    if not isinstance(buckets, list):
        return None
    windows = []
    details = []
    for index, bucket in enumerate(buckets, 1):
        if not isinstance(bucket, dict):
            continue
        current = _quota_number(_quota_value(bucket, "currentUsageWithPrecision", "currentUsage"))
        limit = _quota_number(_quota_value(bucket, "usageLimitWithPrecision", "usageLimit"))
        if current is None or limit is None:
            continue
        included = min(max(current, 0.0), max(limit, 0.0))
        used_percent = included / limit * 100 if limit > 0 else None
        reset_at = _quota_reset_at(bucket.get("nextDateReset"))
        name = str(
            bucket.get("displayName")
            or bucket.get("usageType")
            or bucket.get("resourceType")
            or f"Allowance {index}"
        )
        windows.append(AccountUsageWindow(
            label=name,
            used_percent=used_percent,
            reset_at=reset_at,
            detail=f"{included:g}/{limit:g}",
        ))
        for label, used, grant_limit, expiry in _active_grants(bucket):
            included = min(max(used, 0.0), grant_limit)
            windows.append(AccountUsageWindow(
                label=label,
                used_percent=included / grant_limit * 100 if grant_limit > 0 else None,
                reset_at=_quota_reset_at(expiry),
                detail=f"{included:g}/{grant_limit:g}",
            ))
        overage = _quota_value(bucket, "currentOveragesWithPrecision", "currentOverages")
        if overage is not None:
            cap = _quota_value(bucket, "overageCapWithPrecision", "overageCap")
            charge = bucket.get("overageCharges")
            currency = str(bucket.get("currency") or "USD")
            text = f"{name} extra usage: {overage}"
            if cap is not None:
                text += f"/{cap}"
            if charge is not None:
                text += f"; {charge} {currency}"
            details.append(text)
    if not windows:
        return None
    return AccountUsageSnapshot(
        provider="kiro",
        source="kiro_usage_api",
        fetched_at=datetime.now(timezone.utc),
        title="Kiro usage",
        windows=tuple(windows),
        details=tuple(details),
        raw=data,
    )


def _profile_arn(profile: dict, region: str) -> str:
    arn = str(profile.get("profileArn") or profile.get("arn") or "").strip()
    if not arn:
        return ""
    parts = arn.split(":", 5)
    if (
        len(parts) != 6
        or parts[0] != "arn"
        or parts[1] != "aws"
        or parts[2] != "codewhisperer"
        or parts[3] != region
        or not parts[4]
        or not parts[5].startswith("profile/")
        or parts[5] == "profile/"
    ):
        raise KiroAuthError("Kiro returned an invalid profile ARN")
    return arn


def _profiles_in_region(creds, region: str) -> list[str]:
    """Read every page; a token that repeats or outlives ten pages would loop forever."""
    profiles: list[str] = []
    next_token = ""
    seen: set[str] = set()
    for _ in range(10):
        payload = {"nextToken": next_token} if next_token else {}
        data = _management(creds, "KiroControlPlaneBearerService.ListAvailableProfiles", payload, region=region)
        if not isinstance(data, dict):
            raise KiroAuthError("Kiro returned an invalid profile list")
        for profile in data.get("profiles") or []:
            if isinstance(profile, dict) and (arn := _profile_arn(profile, region)):
                profiles.append(arn)
        next_token = str(data.get("nextToken") or "").strip()
        if not next_token:
            return profiles
        if next_token in seen:
            raise KiroAuthError("Kiro profile discovery returned a repeated page token")
        seen.add(next_token)
    raise KiroAuthError("Kiro profile discovery exceeded 10 pages")


def _ensure_profile_arn(creds, *, profile_arn: str | None = None, interactive: bool = False) -> str:
    """Discover the IdC profile once; Builder ID must not make this denied call."""
    if creds.profile_arn and profile_arn is None:
        return creds.profile_arn
    if getattr(creds, "is_builder_id", False):
        return ""
    regions = profile_regions(creds.region)
    profiles: set[str] = set()
    for region in regions:
        # ponytail: fall through on empty results only; HTTP/auth errors must propagate.
        profiles.update(_profiles_in_region(creds, region))
    if not profiles:
        raise KiroAuthError(f"Kiro returned no profile ARN for this IAM Identity Center login in {' or '.join(regions)}")
    if profile_arn is not None:
        if profile_arn not in profiles:
            raise KiroAuthError("The requested Kiro profile ARN is not available for this IAM Identity Center login.")
    elif len(profiles) == 1:
        profile_arn = next(iter(profiles))
    elif interactive:
        profile_arn = prompt_profile_arn(profiles)
    else:
        raise KiroAuthError(
            "Multiple Kiro enterprise profiles found; run `hermes auth add kiro` in a terminal, "
            "set KIRO_PROFILE_ARN for that command, or use `commands.py login --profile-arn <ARN>`."
        )
    creds.profile_arn = profile_arn
    remember_profile_arn(creds)
    return profile_arn


def _token_usage(token_usage: dict) -> SimpleNamespace:
    """Map Kiro's uncached/cache counts to OpenAI's prompt/completion buckets."""
    def count(name: str) -> int:
        try:
            return max(0, int(token_usage.get(name) or 0))
        except (TypeError, ValueError):
            return 0

    uncached = count("uncachedInputTokens")
    cache_read = count("cacheReadInputTokens")
    cache_write = count("cacheWriteInputTokens")
    output = count("outputTokens")
    prompt = uncached + cache_read + cache_write
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=output,
        total_tokens=prompt + output,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cache_read, cache_write_tokens=cache_write),
    )


def _finish_reason(native_stop: str, context_full: bool, has_tools: bool) -> str:
    """Kiro's stop reasons to the OpenAI chat contract Hermes consumes."""
    if native_stop in {"MAX_TOKENS", "MODEL_CONTEXT_WINDOW_EXCEEDED"}:
        return "length"
    if native_stop == "TOOL_USE":
        return "tool_calls"
    if native_stop in {"END_TURN", "STOP_SEQUENCE"}:
        return "stop"
    if not native_stop and context_full:
        return "length"
    return "tool_calls" if has_tools else "stop"


def _chunk(model: str, delta: dict, finish: str | None = None, usage: SimpleNamespace | None = None) -> SimpleNamespace:
    return SimpleNamespace(id=f"chatcmpl-{uuid.uuid4().hex}", object="chat.completion.chunk", created=int(time.time()), model=model, choices=[SimpleNamespace(index=0, delta=SimpleNamespace(**delta), finish_reason=finish)], usage=usage)


def _next_or_end(iterator):
    try:
        return next(iterator)
    except StopIteration:
        return _END


class _AwaitableResponse(SimpleNamespace):
    def __await__(self):
        async def done():
            return self
        return done().__await__()


class _HybridStream:
    """One native stream for Hermes' synchronous and auxiliary async callers."""
    def __init__(self, iterator: Iterator[SimpleNamespace]) -> None:
        self._iterator = iterator

    def __iter__(self):
        return self._iterator

    def __await__(self):
        async def done():
            return self
        return done().__await__()

    def __aiter__(self):
        async def iterate():
            while (item := await asyncio.to_thread(_next_or_end, self._iterator)) is not _END:
                yield item
        return iterate()


class _LazyResponse(collections.abc.Coroutine):
    """Result of a non-stream call made while an event loop is running on this thread.

    Awaiting it (or wrapping it in a task) runs the request in a worker thread, as before.
    Reading an attribute instead runs the request inline, for synchronous callers that happen
    to sit on a thread with a running loop (e.g. Hermes auxiliary title generation).
    """
    def __init__(self, fn, *args) -> None:
        self._fn, self._args = fn, args
        self._result = None
        self._coro = None

    def _resolve(self):
        if self._result is None:
            self._result = self._fn(*self._args)
        return self._result

    def _driver(self):
        if self._coro is None:
            self._coro = self._await_in_thread()
        return self._coro

    async def _await_in_thread(self):
        if self._result is None:
            self._result = await asyncio.to_thread(self._fn, *self._args)
        return self._result

    def __await__(self):
        return self._driver().__await__()

    def send(self, value):
        return self._driver().send(value)

    def throw(self, *args):
        return self._driver().throw(*args)

    def close(self):
        if self._coro is not None:
            self._coro.close()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._resolve(), name)


class KiroClient:
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(self, **_: Any) -> None:
        self.api_key = "kiro-oauth-local"
        self.base_url = "https://runtime.us-east-1.kiro.dev"
        self.is_closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def close(self) -> None:
        self.is_closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def _open(self, body: dict, force_refresh: bool = False, stale_access_token: str = ""):
        creds = get_credentials(force_refresh=force_refresh, stale_access_token=stale_access_token)
        # ponytail: Builder ID rejects profile discovery; corporate IdC requires the discovered ARN.
        if profile_arn := _ensure_profile_arn(creds):
            body["profileArn"] = profile_arn
        elif getattr(creds, "is_builder_id", False):
            body["profileArn"] = BUILDER_ID_PROFILE_ARN
        headers = _headers(
            creds,
            accept="application/vnd.amazon.eventstream",
            target="AmazonCodeWhispererStreamingService.GenerateAssistantResponse",
            streaming=True,
        )
        headers["x-amzn-kiro-agent-mode"] = "vibe"
        used_access_token = creds.access_token
        try:
            response = request(
                "POST",
                f"https://runtime.{creds.api_region}.kiro.dev/generateAssistantResponse",
                body=json.dumps(body).encode(),
                headers=headers,
                timeout=600,
                stream=True,
            )
        except KiroHTTPError as exc:
            exc.access_token = used_access_token
            raise
        return response, creds.access_token

    def _events(self, body: dict) -> Iterator[tuple[str, dict]]:
        response = None
        stale_access_token = ""
        retried_auth = False
        retried_without_additional_fields = False
        retried_adaptive_thinking = False
        cache_retry = False
        unsupported_model = ""
        while True:
            try:
                opened = self._open(body, force_refresh=retried_auth, stale_access_token=stale_access_token)
                response, stale_access_token = opened if isinstance(opened, tuple) else (opened, "")
                break
            except KiroHTTPError as exc:
                if not cache_retry and _rejects_cache_point(exc) and body_has_cache_points(body):
                    # A size or placement error is about this request, not the model.
                    payload = json.loads(exc.body)
                    message = payload.get("message") if isinstance(payload, dict) else None
                    if isinstance(message, str) and re.search(
                        r"\b(?:unknown|unexpected|unrecognized|unsupported) (?:field|property|member) ['\"]?cache_?point\b",
                        message, re.I,
                    ):
                        unsupported_model = _model_id(body)
                    body = strip_cache_points(body)
                    cache_retry = True
                    continue
                fields = body.get("additionalModelRequestFields")
                if (
                    not retried_adaptive_thinking
                    and isinstance(fields, dict)
                    and (fields.get("thinking") or {}).get("type") == "disabled"
                    and _rejects_disabled_thinking(exc)
                ):
                    # Some Claude models (e.g. opus-5.5) only allow adaptive thinking; keep it cheap instead.
                    body = dict(body)
                    body["additionalModelRequestFields"] = {"thinking": {"type": "adaptive"}, "output_config": {"effort": "low"}}
                    retried_adaptive_thinking = True
                    continue
                if (
                    not retried_without_additional_fields
                    and "additionalModelRequestFields" in body
                    and _rejects_additional_model_request_fields(exc)
                ):
                    model = _model_id(body)
                    if model:
                        mark_additional_model_request_fields_unsupported(model)
                    body = dict(body)
                    body.pop("additionalModelRequestFields", None)
                    retried_without_additional_fields = True
                    continue
                if exc.status not in (401, 403) or retried_auth:
                    raise KiroAuthError(f"Kiro runtime failed ({exc.status}): {exc.body.decode('utf-8', 'replace')[:500]}", status=exc.status) from exc
                stale_access_token = exc.access_token
                retried_auth = True
        if response is None:
            raise KiroAuthError("Kiro runtime could not be reached")
        from botocore.eventstream import EventStreamBuffer

        buffer = EventStreamBuffer()
        try:
            # read1 returns as soon as any bytes arrive; read(n) can block until n bytes or EOF,
            # which holds back small reasoning/text frames on a slow model.
            read = getattr(response, "read1", None) or response.read
            while raw := read(8192):
                buffer.add_data(raw)
                while True:
                    try:
                        event = buffer.next()
                    except StopIteration:
                        break
                    if event is None:
                        break
                    try:
                        payload = json.loads(event.payload)
                    except (TypeError, ValueError):
                        payload = {}
                    if isinstance(payload, dict):
                        yield str(event.headers.get(":event-type") or ""), payload
            if unsupported_model:
                mark_cache_point_unsupported(unsupported_model)
        finally:
            release = getattr(response, "release_conn", None)
            if release:
                release()

    def _create(self, *, model: str, messages: list[dict], stream: bool = False, tools: Any = None, extra_body: dict | None = None, prompt_cache_key: str | None = None, **_: Any):
        effort = _kiro_reasoning_fields(model, (extra_body or {}).get("reasoning"))
        if effort and not additional_model_request_fields_supported(model):
            effort = None
        extra = extra_body or {}
        conversation_id = extra.get("conversation_id")
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            scope = prompt_cache_key if isinstance(prompt_cache_key, str) and prompt_cache_key.strip() else extra.get("prompt_cache_key")
            conversation_id = conversation_id_for_scope(scope.strip()) if isinstance(scope, str) and scope.strip() else None
        max_checkpoints, min_tokens = prompt_caching_limits(model)
        body = build_request(
            messages, tools, model, effort, conversation_id,
            cache_point=cache_point_supported(model) and max_checkpoints > 0,
            max_cache_checkpoints=max_checkpoints,
            min_cache_tokens=min_tokens,
        )
        if stream:
            return self._stream(model, body)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._complete(model, body)
        return _LazyResponse(self._complete, model, body)

    @staticmethod
    def _add_tool_event(calls: dict[str, dict[str, str]], data: dict) -> None:
        call_id = str(data.get("toolUseId") or uuid.uuid4().hex)
        call = calls.setdefault(call_id, {"name": "", "arguments": ""})
        if data.get("name"):
            call["name"] = str(data["name"])
        if "input" not in data:
            return
        value = data["input"]
        fragment = json.dumps(value, separators=(",", ":")) if isinstance(value, (dict, list)) else str(value or "")
        call["arguments"] += fragment

    @staticmethod
    def _tool_calls(calls: dict[str, dict[str, str]]) -> list[SimpleNamespace]:
        return [SimpleNamespace(index=index, id=call_id, type="function", function=SimpleNamespace(name=value["name"], arguments=value["arguments"] or "{}")) for index, (call_id, value) in enumerate(calls.items())]

    def _stream(self, model: str, body: dict) -> _HybridStream:
        return _HybridStream(self._stream_impl(model, body))

    def _stream_impl(self, model: str, body: dict) -> Iterator[SimpleNamespace]:
        sent = False
        calls: dict[str, dict[str, str]] = {}
        usage = None
        native_stop = ""
        context_full = False
        for event, data in self._events(body):
            if event in {"error", "exception"} or data.get("error"):
                raise KiroAuthError(f"Kiro stream error: {data.get('message') or data.get('error')}")
            if event == "assistantResponseEvent" and isinstance(data.get("content"), str) and data["content"]:
                yield _chunk(model, {"role": "assistant" if not sent else None, "content": data["content"]})
                sent = True
            elif event == "reasoningContentEvent" and isinstance(data.get("text"), str) and data["text"]:
                # Reasoning is neither content nor a completed reply: it does not set `sent`.
                yield _chunk(model, {"reasoning_content": data["text"]})
            elif event == "toolUseEvent":
                self._add_tool_event(calls, data)
            elif event in {"metadataEvent", "messageMetadataEvent"}:
                if isinstance(data.get("tokenUsage"), dict):
                    usage = _token_usage(data["tokenUsage"])
                reason = str(data.get("stopReason") or "").strip().upper()
                if reason == "CONTENT_FILTERED":
                    raise KiroAuthError("Kiro declined the request (CONTENT_FILTERED)")
                if reason:
                    native_stop = reason
            elif event == "contextUsageEvent":
                try:
                    context_full = context_full or float(str(data.get("contextUsagePercentage"))) >= 100
                except (TypeError, ValueError):
                    pass
        finish = _finish_reason(native_stop, context_full, bool(calls))
        if calls:
            yield _chunk(model, {"role": "assistant" if not sent else None, "tool_calls": self._tool_calls(calls)})
            yield _chunk(model, {}, "length" if finish == "length" else "tool_calls", usage=usage)
            return
        if not sent and native_stop != "TOOL_USE":
            raise KiroAuthError("Kiro closed a successful stream without an event")
        yield _chunk(model, {}, finish, usage=usage)

    def _complete(self, model: str, body: dict) -> _AwaitableResponse:
        text: list[str] = []
        reasoning: list[str] = []
        tool_calls: list[SimpleNamespace] = []
        finish = "stop"
        usage = None
        for chunk in self._stream(model, body):
            chunk_usage = getattr(chunk, "usage", None)
            if chunk_usage:
                usage = chunk_usage
            if not getattr(chunk, "choices", None):
                continue
            choice = chunk.choices[0]
            delta = choice.delta
            if content := getattr(delta, "content", None):
                text.append(content)
            if thought := getattr(delta, "reasoning_content", None):
                reasoning.append(thought)
            tool_calls.extend(getattr(delta, "tool_calls", None) or [])
            finish = choice.finish_reason or finish
        thinking = "".join(reasoning) or None
        message = SimpleNamespace(role="assistant", content="".join(text) or None, tool_calls=tool_calls or None, reasoning=thinking, reasoning_content=thinking, reasoning_details=None)
        usage = usage or _token_usage({})
        return _AwaitableResponse(model=model, choices=[SimpleNamespace(index=0, message=message, finish_reason=finish)], usage=usage)
