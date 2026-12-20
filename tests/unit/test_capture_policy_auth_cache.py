"""A key's capture_policy must survive the Redis auth cache.

Regression: the auth cache entry carried no capture_policy, so every cache hit
rebuilt the key with capture_policy=None ("inherit the deployment default").
With payload capture enabled (the self-hosted default), a key whose policy is
{"mode": "off"} (documented as a hard promise) had its bodies stored from its
second request on, and a key's "models" filter or opt-in was likewise lost.

These tests drive the real APIKeyService (SQLite + an in-memory Redis) for a
cache miss and then a cache hit, and feed the key each returns into both
capture seams (/v1/chat/completions and /v1/messages) exactly as the request
path does.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles


@compiles(JSONB, "sqlite")
def _jsonb_sqlite(type_, compiler, **kw):  # noqa: ANN001, ANN003
    return "JSON"


import mlpal_assistants_service.services.capture as cap_mod  # noqa: E402
import mlpal_assistants_service.services.chat as chat_mod  # noqa: E402
from mlpal_assistants_service.core.security import hash_api_key  # noqa: E402
from mlpal_assistants_service.db.models import APIKey, Base, UserSuspension  # noqa: E402
from mlpal_assistants_service.schemas.api_key import APIKeyCreate  # noqa: E402
from mlpal_assistants_service.services.api_key import (  # noqa: E402
    AUTH_CACHE_PREFIX,
    AUTH_CACHE_VERSION,
    APIKeyService,
)
from mlpal_assistants_service.services.chat import ChatService  # noqa: E402
from mlpal_assistants_service.services.messages_v2.core import (  # noqa: E402
    _capture_v2,
    _key_capture_policy,
    _key_capture_possible,
)

MODEL = "gpt-6-luna"


class _MemoryRedis:
    """The subset of redis.asyncio the auth cache path uses (TTLs ignored)."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str) -> str | None:
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.store[key] = value

    async def delete(self, *keys: str) -> int:
        return sum(self.store.pop(k, None) is not None for k in keys)


@pytest.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        execution_options={"schema_translate_map": {"assistants": None, "users": None}},
    )
    async with engine.begin() as conn:
        await conn.run_sync(
            lambda c: Base.metadata.create_all(
                c, tables=[APIKey.__table__, UserSuspension.__table__]
            )
        )
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as s:
        yield s
    await engine.dispose()


@pytest.fixture
def redis():
    return _MemoryRedis()


@pytest.fixture
def stored(monkeypatch):
    """Every body the gateway would have written to request_payloads."""
    rows: list[str] = []

    async def _record(trace_id, *_a, **_k):  # noqa: ANN001, ANN002, ANN003
        rows.append(trace_id)

    monkeypatch.setattr(chat_mod, "capture_payload", _record)
    monkeypatch.setattr(cap_mod, "capture_payload", _record)
    return rows


def _deployment(monkeypatch, *, enabled: bool, key_default: str) -> None:
    cfg = SimpleNamespace(enabled=enabled, max_body_kb=256, key_default=key_default)
    monkeypatch.setattr(cap_mod.capture_state, "config", AsyncMock(return_value=cfg))


async def _through_both_seams(key: APIKey, trace: str) -> None:
    svc = ChatService.__new__(ChatService)
    svc.redis = None
    svc._background_tasks = set()
    svc._maybe_capture(
        f"{trace}-chat",
        {"model": MODEL},
        {"content": "noted"},
        capture_policy=key.capture_policy,
        requested_model=MODEL,
        resolved_model=MODEL,
    )
    for task in list(svc._background_tasks):
        await task

    ctx = SimpleNamespace(api_key=key)
    if _key_capture_possible(ctx):
        await _capture_v2(
            f"{trace}-messages",
            {"model": MODEL},
            b"noted",
            None,
            capture_policy=_key_capture_policy(ctx),
            requested_model=MODEL,
            resolved_model=MODEL,
        )


async def _miss_then_hit(session, redis, policy: dict | None) -> tuple[APIKey, APIKey]:
    svc = APIKeyService(session, redis)
    _, raw = await svc.create_key(user_id=5, data=APIKeyCreate(name="k", capture_policy=policy))
    await session.commit()
    entry = f"{AUTH_CACHE_PREFIX}{hash_api_key(raw)}"
    assert await redis.get(entry) is None
    first = await svc.validate_key(raw)  # cache miss: the database row
    assert await redis.get(entry) is not None
    second = await svc.validate_key(raw)  # cache hit: rebuilt from Redis
    assert second is not first
    return first, second


@pytest.mark.parametrize(
    "policy,enabled,key_default,expected_per_request",
    [
        # The hard promise: never stored, whatever the deployment says.
        ({"mode": "off"}, True, "on", 0),
        ({"mode": "off"}, True, "off", 0),
        # A models filter narrows capture on a hit as on a miss.
        ({"mode": "on", "models": ["claude-opus-5"]}, True, "on", 0),
        # The other direction: an opted-in key under an allow-list deployment.
        ({"mode": "on"}, True, "off", 2),
        ({"mode": "on", "models": [MODEL]}, True, "off", 2),
        # Inherit follows the deployment default.
        (None, True, "on", 2),
        (None, True, "off", 0),
        # Subsystem off: nothing is captured for anyone.
        ({"mode": "on"}, False, "on", 0),
    ],
)
async def test_capture_decision_is_the_same_on_cache_miss_and_hit(
    session, redis, stored, monkeypatch, policy, enabled, key_default, expected_per_request
):
    _deployment(monkeypatch, enabled=enabled, key_default=key_default)
    miss, hit = await _miss_then_hit(session, redis, policy)

    await _through_both_seams(miss, "miss")
    await _through_both_seams(hit, "hit")
    # Two seams per request: chat completions and messages.
    assert sorted(t for t in stored if t.startswith("miss")) == sorted(
        ["miss-chat", "miss-messages"][:expected_per_request]
    )
    assert sorted(t for t in stored if t.startswith("hit")) == sorted(
        ["hit-chat", "hit-messages"][:expected_per_request]
    )
    assert hit.capture_policy == miss.capture_policy == policy


async def test_an_entry_from_before_the_version_bump_is_a_miss(session, redis, stored, monkeypatch):
    """Entries written by the previous release (no capture_policy, no version)
    stay in Redis for up to one TTL after an upgrade. Reading one would rebuild
    the key with capture_policy=None, so it must be ignored and rewritten."""
    _deployment(monkeypatch, enabled=True, key_default="on")
    svc = APIKeyService(session, redis)
    row, raw = await svc.create_key(
        user_id=5, data=APIKeyCreate(name="k", capture_policy={"mode": "off"})
    )
    await session.commit()
    entry = f"{AUTH_CACHE_PREFIX}{hash_api_key(raw)}"
    legacy = {
        "id": row.id,
        "user_id": 5,
        "key_hash": row.key_hash,
        "key_prefix": row.key_prefix,
        "name": "k",
        "permissions": {},
        "rate_limit_tier": "standard",
        "is_active": True,
        "expires_at": None,
        "model_policy": None,
        "budgets": None,
    }
    await redis.setex(entry, 600, json.dumps(legacy))

    key = await svc.validate_key(raw)
    assert key.capture_policy == {"mode": "off"}
    assert json.loads(await redis.get(entry))["v"] == AUTH_CACHE_VERSION
    await _through_both_seams(key, "legacy")
    assert stored == []


async def test_an_entry_with_no_capture_policy_field_is_a_miss(session, redis):
    """Fail closed: an entry that claims the current version but has lost the
    field is not read as "inherit"."""
    svc = APIKeyService(session, redis)
    _, raw = await svc.create_key(
        user_id=5, data=APIKeyCreate(name="k", capture_policy={"mode": "off"})
    )
    await session.commit()
    entry = f"{AUTH_CACHE_PREFIX}{hash_api_key(raw)}"
    await svc.validate_key(raw)
    damaged = json.loads(await redis.get(entry))
    del damaged["capture_policy"]
    await redis.setex(entry, 600, json.dumps(damaged))

    assert (await svc.validate_key(raw)).capture_policy == {"mode": "off"}


# Columns a cache hit deliberately does not carry: none is read from the
# authenticated key on the request path. A new column must be added to the
# cache or here, with a reason; this test fails until one of the two is done.
NOT_CACHED = {
    "description": "display only (key list/detail routes read the row)",
    "revoked_at": "a cached key is never revoked: revocation drops the entry",
    "last_used_at": "tracked in Redis and flushed; never read per request",
    "tags": "read from the row (suspension reason, keyring ownership, abuse exemptions)",
    "created_ip": "abuse-detector input, read from the row",
    "created_ua_hash": "abuse-detector input, read from the row",
    "created_at": "display only",
    "updated_at": "display only",
}


async def test_every_request_path_column_round_trips_through_the_cache(session, redis):
    svc = APIKeyService(session, redis)
    expires = datetime.now(UTC) + timedelta(days=3)
    _, raw = await svc.create_key(
        user_id=5,
        data=APIKeyCreate(
            name="k",
            permissions=["chat"],
            expires_at=expires,
            tags={"source": "test"},
            model_policy={"allow": [MODEL]},
            budgets=[{"id": "d", "unit": "cu", "amount": 5, "window": "daily"}],
            capture_policy={"mode": "on", "models": [MODEL]},
        ),
    )
    await session.commit()
    miss = await svc.validate_key(raw)
    hit = await svc.validate_key(raw)

    columns = {c.key for c in APIKey.__table__.columns}
    assert NOT_CACHED.keys() <= columns, "NOT_CACHED names a column that no longer exists"
    for name in sorted(columns - NOT_CACHED.keys()):
        want, got = getattr(miss, name), getattr(hit, name)
        if name == "expires_at":
            want, got = (
                want.replace(tzinfo=want.tzinfo or UTC),
                got.replace(tzinfo=got.tzinfo or UTC),
            )
        assert got == want, f"{name}: cache hit {got!r} != row {want!r}"
