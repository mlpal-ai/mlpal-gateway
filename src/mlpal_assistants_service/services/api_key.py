"""API Key service for key management."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import redis.asyncio as aioredis

if TYPE_CHECKING:
    from mlpal_assistants_service.core.cache import CacheInvalidator
from decimal import Decimal

from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from mlpal_assistants_service.core.config import get_settings
from mlpal_assistants_service.core.exceptions import (
    APIKeySuspendedError,
    InvalidAPIKeyError,
    ValidationError,
)
from mlpal_assistants_service.core.security import (
    generate_api_key,
    hash_api_key,
    verify_api_key_format,
)
from mlpal_assistants_service.db.models import APIKey, UserSuspension
from mlpal_assistants_service.observability.client import get_client_ip, get_client_ua_hash
from mlpal_assistants_service.schemas.api_key import APIKeyCreate

logger = logging.getLogger(__name__)

# Byte-identical to the backend's HOP key-route sentence so both surfaces render one message.
HOLD_MESSAGE = (
    "Your account needs a verified card before API keys can be created. "
    "Add a payment method in Billing, or contact contact@mlpal.ai."
)


def default_key_budgets(tier: str) -> list[dict] | None:
    """Budgets a new key gets when the caller sets none: one daily CU cap by
    tier (enterprise: none). Bounds the blast radius of any single key —
    230 of the keys live during the 2026-09-28 incident had no budget at all."""
    amount = Decimal(str(get_settings().default_key_daily_budget_cu))
    if tier == "enterprise" or amount <= 0:
        return None
    return [{"id": "default-daily", "unit": "cu", "amount": float(amount), "window": "daily"}]


def hold_cache_key(user_id: int | str) -> str:
    return f"hold:{user_id}"


# None = not probed yet; probed once per process (see APIKeyService.hold_reason)
_HOLD_COLUMN_PRESENT: bool | None = None

# Strong refs for fire-and-forget tasks (create_task alone is GC-collectable).
_BACKGROUND_TASKS: set = set()


def _spawn(coro) -> None:
    task = asyncio.get_running_loop().create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)

# Redis key prefixes
AUTH_CACHE_PREFIX = "auth:"
# Schema version of a cached key record. Bump it whenever a field the request
# path reads is added: an entry without the current version is a miss, so a
# record written by the previous release (which lacks the field) is re-read
# from the database instead of rebuilding the key with the field missing.
# v2: capture_policy and expires_at. Without them a hit read capture_policy as
# None ("inherit"), storing bodies for {"mode": "off"} keys.
AUTH_CACHE_VERSION = 2
LAST_USED_PREFIX = "auth_last_used:"


class APIKeyService:
    """Service for API key management."""

    def __init__(
        self,
        session: AsyncSession,
        redis_client: aioredis.Redis | None = None,
        cache_invalidator: CacheInvalidator | None = None,
    ) -> None:
        self.session = session
        self.redis = redis_client
        self._cache_invalidator = cache_invalidator
        settings = get_settings()
        self._cache_ttl = settings.api_key_cache_ttl

    async def create_key(
        self,
        user_id: str,
        data: APIKeyCreate,
        prefix: str | None = None,
    ) -> tuple[APIKey, str]:
        """
        Create a new API key for a user.

        Args:
            user_id: The user's ID
            data: Key creation data
            prefix: Optional key prefix. Defaults to settings.api_key_prefix
                (`mlpal_sk_`). Pass `CDE_API_KEY_PREFIX` for CDE-pod-scoped
                keys (ops clarity + en-masse revocation).

        Returns:
            Tuple of (APIKey model, plaintext secret)
            The secret is only returned once - save it!
        """
        # Generate the key (prefix controls both display + the stored hash)
        secret, key_hash, key_prefix = generate_api_key(prefix=prefix)

        # Create the key record
        api_key = APIKey(
            user_id=user_id,
            key_hash=key_hash,
            key_prefix=key_prefix,
            name=data.name,
            description=data.description,
            permissions=data.permissions,
            rate_limit_tier=getattr(data, "rate_limit_tier", None) or "standard",
            expires_at=data.expires_at,
            tags=data.tags or {},
            model_policy=data.model_policy.model_dump() if data.model_policy else None,
            budgets=(
                [b.model_dump() for b in data.budgets]
                if data.budgets
                else default_key_budgets(getattr(data, "rate_limit_tier", None) or "standard")
            ),
            capture_policy=(
                data.capture_policy.model_dump(exclude_none=True)
                if getattr(data, "capture_policy", None)
                else None
            ),
            created_ip=get_client_ip(),
            created_ua_hash=get_client_ua_hash(),
        )

        self.session.add(api_key)
        await self.session.flush()
        await self.session.refresh(api_key)

        return api_key, secret

    async def validate_key(self, api_key: str) -> APIKey:
        """
        Validate an API key and return the key record.

        Uses Redis cache to avoid DB lookup on every request.
        last_used_at is tracked in Redis and flushed to DB periodically.

        Args:
            api_key: The plaintext API key

        Returns:
            The APIKey model if valid

        Raises:
            InvalidAPIKeyError: If key is invalid, revoked, or expired
        """
        # Check format first (fast check, no I/O)
        if not verify_api_key_format(api_key):
            raise InvalidAPIKeyError("Invalid API key format")

        # Hash the key
        key_hash = hash_api_key(api_key)

        # Try Redis cache first
        if self.redis:
            cached = await self._get_cached_key(key_hash)
            if cached is not None:
                # Track last_used_at in Redis — genuinely fire-and-forget:
                # off the hot path, one fewer awaited round trip per request.
                _spawn(self._track_last_used(cached.id))
                return cached

        # Cache miss - query database
        result = await self.session.execute(
            select(APIKey).where(
                APIKey.key_hash == key_hash,
                APIKey.is_active == True,  # noqa: E712
                APIKey.revoked_at.is_(None),
            )
        )
        key_record = result.scalar_one_or_none()

        if key_record is None:
            # A suspended key answers with its reason (403 via the auth
            # dependency) instead of a bare "invalid key", so the account
            # holder knows whom to contact. Any other inactive key stays 401.
            suspended = await self.session.execute(
                select(APIKey.tags).where(APIKey.key_hash == key_hash, APIKey.is_active == False)  # noqa: E712
            )
            tags = suspended.scalar_one_or_none() or {}
            if tags.get("suspended"):
                raise APIKeySuspendedError(
                    tags.get("suspended_reason")
                    or "Account suspended for suspicious activity. Contact contact@mlpal.ai."
                )
            raise InvalidAPIKeyError()

        # Account-level suspension: every key of a suspended user answers with
        # the reason. Checked on the DB path only — suspending purges the
        # user's keys from the cache, so the next request lands here — and a
        # suspended key is never (re)cached.
        suspension = await self.active_suspension(key_record.user_id)
        if suspension is not None:
            raise APIKeySuspendedError(suspension.reason)
        # Check expiration. expires_at is TIMESTAMP WITH TIME ZONE in Postgres,
        # but some drivers/backends (and tests) hand back naive datetimes —
        # treat those as UTC so the comparison never raises
        # `can't compare offset-naive and offset-aware datetimes`.
        expires_at = key_record.expires_at
        if expires_at is not None:
            if expires_at.tzinfo is None:
                expires_at = expires_at.replace(tzinfo=UTC)
            if expires_at < datetime.now(UTC):
                raise InvalidAPIKeyError("API key has expired")

        # Cache in Redis
        if self.redis:
            await self._cache_key(key_hash, key_record)

        # Track last_used_at in Redis instead of DB UPDATE
        if self.redis:
            _spawn(self._track_last_used(key_record.id))
        else:
            # Fallback: direct DB update if no Redis
            await self.session.execute(
                update(APIKey)
                .where(APIKey.id == key_record.id)
                .values(last_used_at=datetime.utcnow())
            )

        return key_record

    async def get_key_by_id(self, key_id: str, user_id: str) -> APIKey | None:
        """Get an API key by ID (must belong to user)."""
        result = await self.session.execute(
            select(APIKey).where(
                APIKey.id == key_id,
                APIKey.user_id == user_id,
            )
        )
        return result.scalar_one_or_none()

    # ----- account suspension --------------------------------------------

    async def active_suspension(self, user_id: int) -> UserSuspension | None:
        result = await self.session.execute(
            select(UserSuspension).where(
                UserSuspension.user_id == user_id, UserSuspension.lifted_at.is_(None)
            )
        )
        return result.scalar_one_or_none()

    async def held(self, user_id: int | str) -> bool:
        """Request-time hold check (every authenticated call on every wire):
        the hold_reason lookup behind a short Redis cache so a held account
        is refused everywhere, not only at key minting. The backend drops the
        cache entry when it releases the hold."""
        if not self.redis:
            return bool(await self.hold_reason(user_id))
        key = hold_cache_key(user_id)
        try:
            cached = await self.redis.get(key)
        except Exception:  # noqa: BLE001 — cache fault: fall through to the lookup
            cached = None
        if cached is not None:
            return (cached.decode() if isinstance(cached, bytes) else cached) == "1"
        held = bool(await self.hold_reason(user_id))
        try:
            await self.redis.setex(key, int(get_settings().hold_cache_ttl_seconds), "1" if held else "0")
        except Exception:  # noqa: BLE001 — best effort
            pass
        return held

    async def hold_reason(self, user_id: int | str) -> str | None:
        """Signup-risk hold on the account, read from the user schema's
        `hold_reason` column (set by the backend's signup scorer, cleared when
        a payment method is verified). Deployments whose user schema has no
        such column (OSS, older backends) never hold: the capability is probed
        once per process and cached, and a lookup error is logged, not raised —
        a hold check must never break key management."""
        global _HOLD_COLUMN_PRESENT
        if _HOLD_COLUMN_PRESENT is False:
            return None
        schema = get_settings().user_schema
        try:
            if _HOLD_COLUMN_PRESENT is None:
                probe = await self.session.execute(
                    text(
                        "SELECT 1 FROM information_schema.columns "
                        "WHERE table_schema = :s AND table_name = 'users' AND column_name = 'hold_reason'"
                    ),
                    {"s": schema},
                )
                _HOLD_COLUMN_PRESENT = probe.first() is not None
                if not _HOLD_COLUMN_PRESENT:
                    return None
            row = await self.session.execute(
                text(f"SELECT hold_reason FROM {schema}.users WHERE id = :uid"), {"uid": int(user_id)}
            )
            value = row.scalar_one_or_none()
            return value or None
        except Exception as e:  # noqa: BLE001 — never block key management on this lookup
            logger.warning("hold_reason lookup failed for user %s: %s", user_id, e)
            return None

    async def suspend_user(
        self, user_id: int, reason: str, *, by: str, incident: str | None = None
    ) -> UserSuspension:
        """Suspend an account: record it (idempotent — re-suspending updates the
        reason) and purge every key of the user from the auth cache so the
        refusal is immediate on all instances. Keys are NOT revoked: lifting
        the suspension restores them as they were."""
        existing = await self.session.execute(select(UserSuspension).where(UserSuspension.user_id == user_id))
        row = existing.scalar_one_or_none()
        if row is None:
            row = UserSuspension(user_id=user_id, reason=reason, suspended_by=by, incident=incident)
            self.session.add(row)
        else:
            row.reason, row.suspended_by, row.incident = reason, by, incident
            row.suspended_at, row.lifted_at, row.lifted_by = datetime.now(UTC), None, None
        await self.session.flush()
        await self._purge_user_keys(user_id)
        return row

    async def lift_suspension(self, user_id: int, *, by: str) -> UserSuspension | None:
        row = await self.active_suspension(user_id)
        if row is None:
            return None
        row.lifted_at, row.lifted_by = datetime.now(UTC), by
        await self.session.flush()
        await self._purge_user_keys(user_id)
        return row

    async def _purge_user_keys(self, user_id: int) -> None:
        hashes = (
            await self.session.execute(select(APIKey.key_hash).where(APIKey.user_id == user_id))
        ).scalars().all()
        for h in hashes:
            if self.redis:
                try:
                    await self.redis.delete(f"{AUTH_CACHE_PREFIX}{h}")
                except Exception as e:  # noqa: BLE001 — cache purge must not fail the action
                    logger.warning(f"Failed to purge auth cache for a key: {e}")
            if self._cache_invalidator:
                await self._cache_invalidator.publish(f"api_key:{h}")

    async def get_hop_keyring_key(self, key_id: str) -> APIKey | None:
        """A key by id, ANY owner, but only if it was minted as part of a HOP
        keyring bundle (tags.source == "hop-keyring"). The auth service
        manages such keys on the owner's behalf; every other key stays
        creator-only."""
        result = await self.session.execute(select(APIKey).where(APIKey.id == key_id))
        key = result.scalar_one_or_none()
        if key is None or (key.tags or {}).get("source") != "hop-keyring":
            return None
        return key

    async def list_keys(
        self,
        user_id: str,
        include_revoked: bool = False,
        prefix_filter: str | None = None,
    ) -> Sequence[APIKey]:
        """List all API keys for a user.

        Args:
            user_id: The user's ID.
            include_revoked: Also return revoked keys when True.
            prefix_filter: If set, only return keys whose `key_prefix`
                starts with this string. Use `mlpal_sk_` to fetch only
                user-facing keys, `cde_sk_` for CDE pod keys.
        """
        query = select(APIKey).where(APIKey.user_id == user_id)

        if not include_revoked:
            query = query.where(
                APIKey.is_active == True,  # noqa: E712
                APIKey.revoked_at.is_(None),
            )

        if prefix_filter:
            query = query.where(APIKey.key_prefix.startswith(prefix_filter))

        query = query.order_by(APIKey.created_at.desc())
        result = await self.session.execute(query)
        return result.scalars().all()

    async def revoke_key(self, key_id: str, user_id: str) -> APIKey | None:
        """
        Revoke an API key.

        Also invalidates the Redis cache for this key.

        Args:
            key_id: The key ID to revoke
            user_id: The user ID (for authorization)

        Returns:
            The revoked key, or None if not found
        """
        key_record = await self.get_key_by_id(key_id, user_id)

        if key_record is None:
            return None

        if key_record.revoked_at is not None:
            raise ValidationError("Key is already revoked")

        key_record.is_active = False
        key_record.revoked_at = datetime.utcnow()

        await self.session.flush()

        # Invalidate Redis cache
        if self.redis and key_record.key_hash:
            try:
                await self.redis.delete(f"{AUTH_CACHE_PREFIX}{key_record.key_hash}")
            except Exception as e:
                logger.warning(f"Failed to invalidate auth cache: {e}")

        # Notify other instances via Pub/Sub
        if self._cache_invalidator and key_record.key_hash:
            await self._cache_invalidator.publish(f"api_key:{key_record.key_hash}")

        return key_record

    async def update_key_policy(
        self, key_id: str, user_id: str, updates: dict
    ) -> APIKey | None:
        """Replace a key's model_policy and/or budgets (only the keys present in
        `updates`). Invalidates the auth cache so the change is effective within
        one request, mirroring revoke_key's invalidation path."""
        key_record = await self.get_key_by_id(key_id, user_id)
        if key_record is None:
            return None

        if "model_policy" in updates:
            key_record.model_policy = updates["model_policy"]
        if "budgets" in updates:
            key_record.budgets = updates["budgets"]
        if "capture_policy" in updates:
            key_record.capture_policy = updates["capture_policy"]
        if "rate_limit_tier" in updates:
            key_record.rate_limit_tier = updates["rate_limit_tier"]
        if "is_active" in updates:
            key_record.is_active = updates["is_active"]

        await self.session.flush()
        await self.session.refresh(key_record)

        # Invalidate the auth cache (local Redis entry + cross-instance) so the
        # policy that rides the cached key doesn't stay stale for a full TTL.
        if self.redis and key_record.key_hash:
            try:
                await self.redis.delete(f"{AUTH_CACHE_PREFIX}{key_record.key_hash}")
            except Exception as e:
                logger.warning(f"Failed to invalidate auth cache: {e}")
        if self._cache_invalidator and key_record.key_hash:
            await self._cache_invalidator.publish(f"api_key:{key_record.key_hash}")

        return key_record

    # =========================================================================
    # Flush last_used_at from Redis to DB (called periodically)
    # =========================================================================

    async def flush_last_used(self) -> int:
        """
        Flush last_used_at timestamps from Redis to database.

        Should be called periodically (e.g., every 60s) by a background task.

        Returns:
            Number of keys updated
        """
        if not self.redis:
            return 0

        count = 0
        cursor = 0
        now = datetime.utcnow()

        try:
            while True:
                cursor, keys = await self.redis.scan(
                    cursor, match=f"{LAST_USED_PREFIX}*", count=100
                )

                if keys:
                    # Get all key IDs and delete the Redis keys
                    pipe = self.redis.pipeline()
                    for key in keys:
                        pipe.get(key)
                        pipe.delete(key)
                    results = await pipe.execute()

                    # Update DB in batch
                    for i in range(0, len(results), 2):
                        timestamp = results[i]
                        if timestamp:
                            key_name = keys[i // 2]
                            # Extract key_id from "auth_last_used:{key_id}"
                            key_id_str = key_name.decode() if isinstance(key_name, bytes) else key_name
                            key_id = int(key_id_str.replace(LAST_USED_PREFIX, ""))
                            await self.session.execute(
                                update(APIKey)
                                .where(APIKey.id == key_id)
                                .values(last_used_at=now)
                            )
                            count += 1

                if cursor == 0:
                    break

            if count > 0:
                await self.session.commit()
                logger.info(f"Flushed last_used_at for {count} API keys")

        except Exception as e:
            logger.error(f"Error flushing last_used_at: {e}")

        return count

    # =========================================================================
    # Redis Cache Helpers
    # =========================================================================

    async def _get_cached_key(self, key_hash: str) -> APIKey | None:
        """Get API key record from Redis cache."""
        try:
            data = await self.redis.get(f"{AUTH_CACHE_PREFIX}{key_hash}")
            if data is None:
                return None

            obj = json.loads(data)
            # Fail closed on an entry from another release or missing the
            # capture policy: rebuilding it would read the policy as None,
            # which inherits the deployment default instead of the key's own.
            if obj.get("v") != AUTH_CACHE_VERSION or "capture_policy" not in obj:
                return None

            # Check expiration (cached value might have expired since caching).
            # The serialized value is timezone-aware; comparing against naive
            # utcnow() raised TypeError on every hit, which the broad except
            # below swallowed — silently disabling the auth cache for every
            # key that had an expiry.
            if obj.get("expires_at"):
                expires = datetime.fromisoformat(obj["expires_at"])
                now = datetime.now(UTC) if expires.tzinfo else datetime.utcnow()
                if expires < now:
                    # Expired - remove from cache
                    await self.redis.delete(f"{AUTH_CACHE_PREFIX}{key_hash}")
                    raise InvalidAPIKeyError("API key has expired")

            # Reconstruct APIKey object
            api_key = APIKey()
            api_key.id = obj["id"]
            api_key.user_id = obj["user_id"]
            api_key.key_hash = obj["key_hash"]
            api_key.key_prefix = obj["key_prefix"]
            api_key.name = obj["name"]
            api_key.permissions = obj["permissions"]
            api_key.rate_limit_tier = obj["rate_limit_tier"]
            api_key.is_active = obj["is_active"]
            api_key.expires_at = (
                datetime.fromisoformat(obj["expires_at"]) if obj["expires_at"] else None
            )
            # Policy fields ride the auth cache so enforcement needs no extra
            # query on the hot path.
            api_key.model_policy = obj.get("model_policy")
            api_key.budgets = obj.get("budgets")
            api_key.capture_policy = obj["capture_policy"]

            return api_key

        except InvalidAPIKeyError:
            raise
        except Exception as e:
            logger.warning(f"Redis auth cache get error: {e}")
            return None

    async def _cache_key(self, key_hash: str, key_record: APIKey) -> None:
        """Cache API key record in Redis."""
        try:
            data = {
                "v": AUTH_CACHE_VERSION,
                "id": key_record.id,
                "user_id": key_record.user_id,
                "key_hash": key_record.key_hash,
                "key_prefix": key_record.key_prefix,
                "name": key_record.name,
                "permissions": key_record.permissions,
                "rate_limit_tier": key_record.rate_limit_tier,
                "is_active": key_record.is_active,
                "expires_at": key_record.expires_at.isoformat() if key_record.expires_at else None,
                "model_policy": key_record.model_policy,
                "budgets": key_record.budgets,
                "capture_policy": key_record.capture_policy,
            }
            await self.redis.setex(
                f"{AUTH_CACHE_PREFIX}{key_hash}",
                self._cache_ttl,
                json.dumps(data),
            )
        except Exception as e:
            logger.warning(f"Redis auth cache set error: {e}")

    async def _track_last_used(self, key_id: int) -> None:
        """Track last_used_at in Redis (fire-and-forget)."""
        try:
            await self.redis.set(
                f"{LAST_USED_PREFIX}{key_id}",
                datetime.utcnow().isoformat(),
                ex=3600,  # Expire after 1 hour if not flushed
            )
        except Exception as e:
            logger.warning(f"Redis last_used tracking error: {e}")

    # Note: User management is handled externally in MLPAL_USER_SCHEMA.
    # This service only manages API keys which reference user_id as a foreign key.
