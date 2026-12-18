"""Native Kiro provider for Hermes."""
from __future__ import annotations

import time
from pathlib import Path

from providers import register_provider
from providers.base import ProviderProfile

from .client import KiroClient, build_usage_snapshot, get_usage_limits, list_model_ids
from .credentials import auth_handler, refresh_credential, state_dir
# Rotation-stable Kiro conversationId; Kiro routes GPT/Grok/Kimi prompt caches by it.
from .translate import conversation_id_for_scope as _conversation_id_for_scope

_FALLBACK_MODELS = ("claude-sonnet-4.5", "claude-haiku-4.5", "gpt-5.6-terra")
_CATALOG_MODELS: dict[Path, tuple[float, tuple[str, ...]]] = {}
# Kiro rejects image blocks for its open-weight families; unknown ids default to
# text-only so Hermes summarizes the image instead of sending a block Kiro 400s.
_VISION_PREFIXES = ("claude", "gpt")


def _supports_vision(model: str) -> bool:
    """Claude and GPT models on Kiro accept inline images; ``auto`` routes to one of them."""
    name = str(model or "").strip().lower()
    return name == "auto" or name.startswith(_VISION_PREFIXES)


class _ModelCapabilities(dict):
    """Per-model capabilities, answered for any catalog id (the live catalog changes under us)."""

    def get(self, model, default=None):
        if model in self:
            return self[model]
        return {"supports_vision": _supports_vision(model), "supports_tools": True} if model else default


_MODEL_CAPABILITIES = _ModelCapabilities(
    {model: {"supports_vision": _supports_vision(model), "supports_tools": True} for model in _FALLBACK_MODELS}
)


def _catalog_models() -> tuple[str, ...]:
    """Cache the live catalog while keeping offline picker fallbacks."""
    home = state_dir()
    expires, models = _CATALOG_MODELS.get(home, (0.0, _FALLBACK_MODELS))
    if time.monotonic() >= expires:
        try:
            models = tuple(list_model_ids()) or models
        except Exception:
            pass
        _CATALOG_MODELS[home] = time.monotonic() + 300, models
    return models


class KiroProfile(ProviderProfile):
    def build_extra_body(self, *, session_id=None, **context):
        extra = dict(super().build_extra_body(session_id=session_id, **context) or {})
        if isinstance(session_id, str) and session_id.strip():
            extra["conversation_id"] = _conversation_id_for_scope(session_id.strip())
        return extra

    def build_api_kwargs_extras(self, *, reasoning_config=None, session_id=None, cache_scope_id=None, **context):
        # Overriding this hook makes Hermes treat the profile as handling reasoning itself,
        # so forward the config the way the client reads it (extra_body["reasoning"]).
        extra: dict = {}
        if isinstance(reasoning_config, dict) and reasoning_config:
            extra["reasoning"] = dict(reasoning_config)
        scope = cache_scope_id or session_id
        if isinstance(scope, str) and scope.strip():
            extra["conversation_id"] = _conversation_id_for_scope(scope.strip())
        return extra, {}

    @property
    def fallback_models(self) -> tuple[str, ...]:
        # Core reads fallback_models directly for non-api-key provider pickers.
        return _catalog_models()

    @fallback_models.setter
    def fallback_models(self, value: tuple[str, ...]) -> None:
        _CATALOG_MODELS[state_dir()] = 0.0, tuple(value or _FALLBACK_MODELS)

    def create_client(self, **kwargs):
        return KiroClient(**kwargs)

    def fetch_models(self, **kwargs):
        return list_model_ids() or list(_FALLBACK_MODELS)

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        return build_usage_snapshot(get_usage_limits())


profile = KiroProfile(
    name="kiro",
    aliases=("kiro-native",),
    display_name="Kiro (native)",
    description="Kiro via direct HTTPS; sign in with AWS Builder ID, IAM Identity Center, Google or GitHub.",
    signup_url="https://kiro.dev",
    auth_type="oauth_device_code",
    auth_handler=auth_handler,
    refresh_credential=refresh_credential,
    base_url="https://runtime.us-east-1.kiro.dev",
    hostname="runtime.us-east-1.kiro.dev",
    supports_health_check=False,
    # Image parts in tool results are forwarded as Kiro image blocks (see translate._images).
    supports_vision=True,
    fallback_models=_FALLBACK_MODELS,
    model_capabilities=_MODEL_CAPABILITIES,
    default_aux_model="claude-haiku-4.5",
)
register_provider(profile)


def register(ctx) -> None:
    # Model-provider discovery registers the profile above; no command-plugin shim is needed.
    return None
