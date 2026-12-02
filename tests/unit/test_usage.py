"""Daily message caps (in memory and DynamoDB, stubbed) and the activity marker."""

import os
import time
from datetime import UTC, date, datetime

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from frag.settings import UsageLimitsSettings
from frag.ui.activity import touch_activity_marker
from frag.usage import (
    ALLOWED,
    DynamoDBUsageLimiter,
    InMemoryUsageLimiter,
    UsageDecision,
    admit,
    build_usage_limiter,
    global_key,
    refusal_message,
    user_key,
)

DAY = date(2026, 12, 1)


class Clock:
    """A settable `today` for crossing midnight in tests."""

    def __init__(self, day: date = DAY):
        self.day = day

    def __call__(self) -> date:
        return self.day


# --- in memory ------------------------------------------------------------------------


async def test_messages_under_the_caps_are_allowed_and_counted():
    limiter = InMemoryUsageLimiter(per_user_daily=2, global_daily=5, today=Clock())
    assert await limiter.try_consume("alice") == ALLOWED
    assert await limiter.try_consume("alice") == ALLOWED
    assert limiter.count(user_key("alice", DAY)) == 2
    assert limiter.count(global_key(DAY)) == 2


async def test_the_per_user_cap_refuses_without_counting_globally():
    limiter = InMemoryUsageLimiter(per_user_daily=2, global_daily=5, today=Clock())
    for _ in range(2):
        await limiter.try_consume("alice")
    assert await limiter.try_consume("alice") == UsageDecision(
        allowed=False, cap="user"
    )
    # a refused message is counted against neither cap
    assert limiter.count(global_key(DAY)) == 2
    # other users are unaffected
    assert await limiter.try_consume("bob") == ALLOWED


async def test_the_global_cap_refuses_without_counting_the_user():
    limiter = InMemoryUsageLimiter(per_user_daily=5, global_daily=2, today=Clock())
    await limiter.try_consume("alice")
    await limiter.try_consume("bob")
    assert await limiter.try_consume("carol") == UsageDecision(
        allowed=False, cap="global"
    )
    assert limiter.count(user_key("carol", DAY)) == 0


async def test_the_caps_reset_at_utc_midnight():
    clock = Clock()
    limiter = InMemoryUsageLimiter(per_user_daily=1, global_daily=1, today=clock)
    await limiter.try_consume("alice")
    assert not (await limiter.try_consume("alice")).allowed
    clock.day = date(2026, 12, 2)
    assert await limiter.try_consume("alice") == ALLOWED


# --- DynamoDB (stubbed) ---------------------------------------------------------------


def _dynamodb():
    client = boto3.client(
        "dynamodb",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",  # noqa: S106  fake credentials for the stub
    )
    return client, Stubber(client)


def _limiter(client, **caps):
    return DynamoDBUsageLimiter(
        client,
        "frag-usage",
        per_user_daily=caps.get("per_user", 15),
        global_daily=caps.get("global_", 60),
        ttl_days=2,
        today=Clock(),
    )


async def test_one_transaction_increments_both_counters_with_their_caps():
    client, stub = _dynamodb()
    limiter = _limiter(client, per_user=15, global_=60)
    items = limiter.transact_items("sub-123")
    stub.add_response("transact_write_items", {}, {"TransactItems": items})
    with stub:
        assert await limiter.try_consume("sub-123") == ALLOWED
    stub.assert_no_pending_responses()

    user, everyone = (item["Update"] for item in items)
    assert user["Key"] == {"pk": {"S": "user#sub-123#2026-12-01"}}
    assert everyone["Key"] == {"pk": {"S": "global#2026-12-01"}}
    assert user["ExpressionAttributeValues"][":limit"] == {"N": "15"}
    assert everyone["ExpressionAttributeValues"][":limit"] == {"N": "60"}
    # the counters expire two days after the start of their UTC day
    expires = datetime(2026, 12, 3, tzinfo=UTC).timestamp()
    assert user["ExpressionAttributeValues"][":ttl"] == {"N": str(int(expires))}
    for update in (user, everyone):
        assert (
            update["ConditionExpression"] == "attribute_not_exists(#n) OR #n < :limit"
        )


def _cancelled(*codes):
    return {
        "service_error_code": "TransactionCanceledException",
        "http_status_code": 400,
        "service_message": "Transaction cancelled",
        "response_meta": {},
    }, [{"Code": code} for code in codes]


@pytest.mark.parametrize(
    ("codes", "cap"),
    [
        (("ConditionalCheckFailed", "None"), "user"),
        (("None", "ConditionalCheckFailed"), "global"),
        # both full: the user's cap is reported
        (("ConditionalCheckFailed", "ConditionalCheckFailed"), "user"),
    ],
)
async def test_a_cancelled_transaction_reports_which_cap_was_hit(codes, cap):
    client, _ = _dynamodb()
    limiter = _limiter(client)
    error, reasons = _cancelled(*codes)

    def cancelled(**_kwargs):
        response = {
            "Error": {"Code": error["service_error_code"], "Message": "cancelled"},
            "CancellationReasons": reasons,
        }
        raise ClientError(response, "TransactWriteItems")

    client.transact_write_items = cancelled
    assert await limiter.try_consume("sub-123") == UsageDecision(allowed=False, cap=cap)


async def test_other_dynamodb_errors_are_raised():
    client, stub = _dynamodb()
    limiter = _limiter(client)
    stub.add_client_error("transact_write_items", "ResourceNotFoundException")
    with stub, pytest.raises(ClientError):
        await limiter.try_consume("sub-123")


def test_caps_are_off_without_a_table():
    assert build_usage_limiter(UsageLimitsSettings(), "us-east-1") is None
    limiter = build_usage_limiter(
        UsageLimitsSettings(dynamodb_table="frag-usage"), "us-east-1"
    )
    assert isinstance(limiter, DynamoDBUsageLimiter)


# --- admission (what the chat UI does) ------------------------------------------------


async def test_admit_runs_messages_when_caps_are_off():
    assert await admit(None, "alice") is None


async def test_admit_refuses_over_the_cap_with_the_reason():
    limiter = InMemoryUsageLimiter(per_user_daily=1, global_daily=5, today=Clock())
    assert await admit(limiter, "alice") is None
    assert await admit(limiter, "alice") == refusal_message("user")


async def test_admit_fails_closed_when_the_limiter_errors():
    class Broken:
        async def try_consume(self, _user_id):
            msg = "DynamoDB is down"
            raise RuntimeError(msg)

    assert await admit(Broken(), "alice") == refusal_message(None)


# --- activity marker ------------------------------------------------------------------


def test_activity_marker_is_created_and_refreshed(tmp_path):
    marker = tmp_path / "run" / "frag" / "last_activity"
    touch_activity_marker(str(marker))
    assert marker.is_file()
    old = time.time() - 3600
    os.utime(marker, (old, old))
    touch_activity_marker(str(marker))
    assert marker.stat().st_mtime > old + 3000


def test_activity_marker_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    touch_activity_marker(None)
    assert list(tmp_path.iterdir()) == []
