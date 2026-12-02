"""Daily message caps for the chat UI: one per user and one across all users.

Each chat message is counted once against both caps, before the agent runs, so a
refused message costs nothing. A message that was let through counts even if the agent
then fails, since its tokens may already have been spent. Counters are keyed by UTC
date, so both caps reset at 00:00 UTC.

The per-user cap bounds one person's spend; the global cap bounds everyone's,
including someone who signs up with many throwaway accounts.
"""

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal, Protocol

import boto3
from botocore.exceptions import ClientError
from loguru import logger as log

from frag.settings import UsageLimitsSettings

Cap = Literal["user", "global"]


def utc_today() -> date:
    """Today's date in UTC (the caps reset at 00:00 UTC)."""
    return datetime.now(UTC).date()


@dataclass(frozen=True)
class UsageDecision:
    """Whether a message may run, and which cap refused it if not."""

    allowed: bool
    cap: Cap | None = None


ALLOWED = UsageDecision(allowed=True)


class UsageLimiter(Protocol):
    """Counts a user's message against the daily caps."""

    async def try_consume(self, user_id: str) -> UsageDecision:
        """Count one message for `user_id` if both caps allow it.

        Either both counters are incremented or neither is.
        """
        ...


def user_key(user_id: str, day: date) -> str:
    """The counter key of one user's messages on `day`."""
    return f"user#{user_id}#{day.isoformat()}"


def global_key(day: date) -> str:
    """The counter key of all users' messages on `day`."""
    return f"global#{day.isoformat()}"


class InMemoryUsageLimiter:
    """Caps kept in this process (tests, or a single local process)."""

    def __init__(
        self,
        per_user_daily: int,
        global_daily: int,
        today: Callable[[], date] = utc_today,
    ) -> None:
        """Set the caps; `today` is injectable so tests can cross midnight."""
        self._per_user = per_user_daily
        self._global = global_daily
        self._today = today
        self._counts: dict[str, int] = {}
        # one check-and-increment at a time, like the DynamoDB transaction
        self._lock = asyncio.Lock()

    def count(self, key: str) -> int:
        """The current value of a counter (0 if it was never incremented)."""
        return self._counts.get(key, 0)

    async def try_consume(self, user_id: str) -> UsageDecision:
        """Count one message for `user_id` if both caps allow it."""
        day = self._today()
        user, everyone = user_key(user_id, day), global_key(day)
        async with self._lock:
            if self.count(user) >= self._per_user:
                return UsageDecision(allowed=False, cap="user")
            if self.count(everyone) >= self._global:
                return UsageDecision(allowed=False, cap="global")
            self._counts[user] = self.count(user) + 1
            self._counts[everyone] = self.count(everyone) + 1
        return ALLOWED


class DynamoDBUsageLimiter:
    """Caps kept in a DynamoDB table shared by every app process.

    Table: partition key `pk` (string), TTL attribute `ttl`. Items are
    `{pk: "user#<id>#<date>" | "global#<date>", n: <count>, ttl: <epoch seconds>}`.
    """

    def __init__(  # noqa: PLR0913  keyword-only configuration
        self,
        client: Any,  # noqa: ANN401  boto3 clients are untyped
        table: str,
        *,
        per_user_daily: int,
        global_daily: int,
        ttl_days: int,
        today: Callable[[], date] = utc_today,
    ) -> None:
        """Wrap a DynamoDB client (no requests are made here)."""
        self._client = client
        self._table = table
        self._per_user = per_user_daily
        self._global = global_daily
        self._ttl_days = ttl_days
        self._today = today

    def _increment(self, key: str, limit: int, expires: int) -> dict[str, Any]:
        return {
            "Update": {
                "TableName": self._table,
                "Key": {"pk": {"S": key}},
                # ttl is set once, when the counter is created
                "UpdateExpression": "SET #ttl = if_not_exists(#ttl, :ttl) ADD #n :one",
                "ConditionExpression": "attribute_not_exists(#n) OR #n < :limit",
                # both are DynamoDB reserved words
                "ExpressionAttributeNames": {"#n": "n", "#ttl": "ttl"},
                "ExpressionAttributeValues": {
                    ":one": {"N": "1"},
                    ":limit": {"N": str(limit)},
                    ":ttl": {"N": str(expires)},
                },
            }
        }

    def transact_items(self, user_id: str) -> list[dict[str, Any]]:
        """The two conditional increments: the user's counter, then the global one."""
        day = self._today()
        midnight = datetime(day.year, day.month, day.day, tzinfo=UTC)
        expires = int((midnight + timedelta(days=self._ttl_days)).timestamp())
        return [
            self._increment(user_key(user_id, day), self._per_user, expires),
            self._increment(global_key(day), self._global, expires),
        ]

    async def try_consume(self, user_id: str) -> UsageDecision:
        """Count one message for `user_id` if both caps allow it.

        Raises:
            ClientError: on any DynamoDB failure other than a cap being reached. The
                caller should refuse the message (fail closed: spend stays bounded).
        """
        items = self.transact_items(user_id)
        try:
            await asyncio.to_thread(
                self._client.transact_write_items, TransactItems=items
            )
        except ClientError as exc:
            if (
                exc.response.get("Error", {}).get("Code")
                != "TransactionCanceledException"
            ):
                raise
            reasons = [
                r.get("Code") for r in exc.response.get("CancellationReasons", [])
            ]
            # the reasons are in TransactItems order: the user's counter, then global
            if reasons[:1] == ["ConditionalCheckFailed"]:
                return UsageDecision(allowed=False, cap="user")
            if reasons[1:2] == ["ConditionalCheckFailed"]:
                return UsageDecision(allowed=False, cap="global")
            raise
        return ALLOWED


def build_usage_limiter(
    settings: UsageLimitsSettings, region: str
) -> DynamoDBUsageLimiter | None:
    """The DynamoDB limiter, or None when no table is set (caps off)."""
    if not settings.dynamodb_table:
        return None
    log.info(
        "Message caps on: {} per user and {} in total per UTC day (table {}).",
        settings.per_user_daily,
        settings.global_daily,
        settings.dynamodb_table,
    )
    return DynamoDBUsageLimiter(
        boto3.client("dynamodb", region_name=region),
        settings.dynamodb_table,
        per_user_daily=settings.per_user_daily,
        global_daily=settings.global_daily,
        ttl_days=settings.ttl_days,
    )


def refusal_message(cap: Cap | None) -> str:
    """What the chat UI tells a user whose message was not run."""
    if cap == "user":
        return (
            "You've reached today's message limit for this demo. "
            "It resets at 00:00 UTC."
        )
    if cap == "global":
        return (
            "The demo has reached its message limit for today across all users. "
            "It resets at 00:00 UTC."
        )
    return "Messages are temporarily unavailable. Please try again later."


async def admit(limiter: UsageLimiter | None, user_id: str) -> str | None:
    """Count a chat message; return the refusal to show, or None to run it.

    No limiter means caps are off. A limiter error refuses the message (fail closed),
    so a DynamoDB outage can't turn into unbounded Bedrock spend.
    """
    if limiter is None:
        return None
    try:
        decision = await limiter.try_consume(user_id)
    except Exception:  # noqa: BLE001  any limiter failure refuses the message
        log.exception("The usage limiter failed; refusing the message.")
        return refusal_message(None)
    if decision.allowed:
        return None
    log.info("Message refused for {}: {} cap reached.", user_id, decision.cap)
    return refusal_message(decision.cap)
