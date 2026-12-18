"""Persisted model capability probes for the active Hermes profile."""
from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from typing import Iterator

if __package__:
    from .credentials import state_dir
else:  # Standalone recovery scripts run without importing the provider package.
    from credentials import state_dir

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fallback still keeps atomic writes.
    fcntl = None

_LOCK = RLock()
_CACHE_NAME = "model-capabilities.json"
_KEY = "additionalModelRequestFieldsUnsupportedModels"
_CACHE_POINT_KEY = "cachePointUnsupportedModels"
_LOG = logging.getLogger(__name__)

# Models Kiro's ListAvailableModels reports with supportsPromptCaching false; used until the live catalog is read.
_BUILTIN_NO_CACHE = frozenset({"deepseek-3.2", "minimax-m2.5", "minimax-m2.1", "glm-5", "qwen3-coder-next"})
_BUILTIN_MIN_TOKENS = {"claude-opus-4.5": 4096, "claude-opus-4.6": 4096, "claude-haiku-4.5": 4096}
_DEFAULT_MIN_TOKENS = 1024
_MAX_CHECKPOINTS = 4


@dataclass
class _CacheEntry:
    signature: tuple[int, int, int] | None
    disk_models: set[str]
    pending_models: set[str]
    cache_point_disk: set[str] = field(default_factory=set)
    cache_point_pending: set[str] = field(default_factory=set)


_MEMORY: dict[Path, _CacheEntry] = {}
# model id -> (supports caching, max checkpoints or None, min tokens or None), from ListAvailableModels.
_CATALOG: dict[Path, dict[str, tuple[bool, int | None, int | None]]] = {}


def _cache_path() -> Path:
    return state_dir() / _CACHE_NAME


def _file_signature(path: Path) -> tuple[int, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _read_cache(path: Path) -> tuple[set[str], set[str]]:
    """Return the (additionalModelRequestFields-unsupported, cachePoint-unsupported) model sets."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError):
        return set(), set()
    if not isinstance(data, dict):
        return set(), set()

    def models_for(key: str) -> set[str]:
        models = data.get(key)
        # ponytail: reject a whole malformed list; a partial capability list is worse than a clean retry.
        if not isinstance(models, list) or not all(isinstance(model, str) for model in models):
            return set()
        return set(models)

    return models_for(_KEY), models_for(_CACHE_POINT_KEY)


def _entry(path: Path, signature: tuple[int, int, int] | None) -> _CacheEntry:
    entry = _MEMORY.get(path)
    if entry is None or entry.signature != signature:
        disk, cache_point = _read_cache(path)
        entry = _CacheEntry(
            signature,
            disk,
            entry.pending_models if entry else set(),
            cache_point,
            entry.cache_point_pending if entry else set(),
        )
        _MEMORY[path] = entry
    return entry


def _unsupported_models(path: Path | None = None) -> set[str]:
    path = path or _cache_path()
    signature = _file_signature(path)
    with _LOCK:
        entry = _entry(path, signature)
        return entry.disk_models | entry.pending_models


def _cache_point_unsupported_models(path: Path | None = None) -> set[str]:
    path = path or _cache_path()
    signature = _file_signature(path)
    with _LOCK:
        entry = _entry(path, signature)
        return entry.cache_point_disk | entry.cache_point_pending


def _remember_unsupported(path: Path, model_id: str) -> None:
    signature = _file_signature(path)
    with _LOCK:
        _entry(path, signature).pending_models.add(model_id)


def _remember_cache_point_unsupported(path: Path, model_id: str) -> None:
    signature = _file_signature(path)
    with _LOCK:
        _entry(path, signature).cache_point_pending.add(model_id)


def _remember_persisted(path: Path, models: set[str], cache_point_models: set[str] | None = None) -> None:
    signature = _file_signature(path)
    with _LOCK:
        entry = _MEMORY.get(path)
        pending = entry.pending_models if entry else set()
        pending.difference_update(models)
        cache_point_pending = entry.cache_point_pending if entry else set()
        persisted_cache_points = set(cache_point_models) if cache_point_models is not None else (entry.cache_point_disk if entry else set())
        cache_point_pending.difference_update(persisted_cache_points)
        _MEMORY[path] = _CacheEntry(signature, models, pending, persisted_cache_points, cache_point_pending)


@contextmanager
def _write_lock(path: Path) -> Iterator[None]:
    # ponytail: one profile-local lock prevents lost updates; split locks only if capabilities multiply.
    with _LOCK:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (path.parent / ".model-capabilities.lock").open("a+") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _atomic_write(path: Path, models: set[str], cache_point_models: set[str] | None = None) -> None:
    payload: dict[str, list[str]] = {_KEY: sorted(models)}
    if cache_point_models:
        payload[_CACHE_POINT_KEY] = sorted(cache_point_models)
    fd, temporary = tempfile.mkstemp(prefix=".model-capabilities.", dir=path.parent)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _persist(path: Path, restored: frozenset[str] = frozenset()) -> None:
    """Merge disk and pending state for both capability sets and write them atomically."""
    with _write_lock(path):
        models, cache_point_models = _read_cache(path)
        models |= _unsupported_models(path)
        cache_point_models |= _cache_point_unsupported_models(path)
        cache_point_models.difference_update(restored)
        _atomic_write(path, models, cache_point_models)
        _remember_persisted(path, models, cache_point_models)


def additional_model_request_fields_supported(model_id: str) -> bool:
    """Return False only for a model explicitly rejected by Kiro."""
    return model_id not in _unsupported_models()


def mark_additional_model_request_fields_unsupported(model_id: str) -> None:
    """Persist an exact Kiro model ID without recording request data or credentials."""
    if not model_id:
        return
    path = _cache_path()
    _remember_unsupported(path, model_id)
    try:
        _persist(path)
    except OSError:
        _LOG.warning("Could not persist Kiro capability cache; using process memory.")
        return


def mark_cache_point_unsupported(model_id: str) -> None:
    """Persist a model for which Kiro rejected ``cachePoint`` blocks."""
    if not model_id:
        return
    path = _cache_path()
    _remember_cache_point_unsupported(path, model_id)
    try:
        _persist(path)
    except OSError:
        _LOG.warning("Could not persist Kiro capability cache; using process memory.")
        return


def _positive_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def record_prompt_caching_capabilities(models: list[dict]) -> None:
    """Remember each model's ``promptCaching`` block from ListAvailableModels (process memory only)."""
    found: dict[str, tuple[bool, int | None, int | None]] = {}
    for model in models or []:
        if not isinstance(model, dict) or not isinstance(model.get("modelId"), str) or not model["modelId"]:
            continue
        caching = model.get("promptCaching")
        if isinstance(caching, dict) and isinstance(caching.get("supportsPromptCaching"), bool):
            found[model["modelId"]] = (
                caching["supportsPromptCaching"] and caching.get("maximumCacheCheckpointsPerRequest") != 0,
                _positive_int(caching.get("maximumCacheCheckpointsPerRequest")),
                _positive_int(caching.get("minimumTokensPerCacheCheckpoint")),
            )
    path = _cache_path()
    with _LOCK:
        _CATALOG[path] = found
        restored = frozenset(m for m in _cache_point_unsupported_models(path) if m in found and found[m][0])
        if restored:
            _MEMORY[path].cache_point_pending.difference_update(restored)
            try:
                _persist(path, restored)
            except OSError:
                _LOG.warning("Could not clear stale Kiro cachePoint rejections.")


def cache_point_supported(model_id: str) -> bool:
    """Whether to send ``cachePoint`` blocks: a Kiro rejection wins, then the live catalog, then built-in defaults."""
    path = _cache_path()
    with _LOCK:
        if model_id in _cache_point_unsupported_models(path):
            return False
        known = _CATALOG.get(path, {}).get(model_id)
    if known is not None:
        return known[0]
    return model_id not in _BUILTIN_NO_CACHE


def prompt_caching_limits(model_id: str) -> tuple[int, int]:
    """Return ``(max_checkpoints, min_tokens)``; max is 0 when the model takes no cache checkpoints."""
    with _LOCK:
        known = _CATALOG.get(_cache_path(), {}).get(model_id)
    max_checkpoints = _MAX_CHECKPOINTS
    min_tokens = _BUILTIN_MIN_TOKENS.get(model_id, _DEFAULT_MIN_TOKENS)
    if known is not None:
        if known[1] is not None:
            max_checkpoints = min(known[1], _MAX_CHECKPOINTS)
        if known[2] is not None:
            min_tokens = known[2]
    if not cache_point_supported(model_id):
        max_checkpoints = 0
    return max_checkpoints, min_tokens
