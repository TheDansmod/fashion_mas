"""The daily message caps against the real usage table (test scale, no Bedrock).

Opt-in: `uv run pytest -m aws tests/integration/test_usage_aws.py`. A handful of
DynamoDB writes. The counters use a date ten days in the past with a one-day TTL, so
they never touch today's real caps and DynamoDB's TTL removes them.
"""

import os
import uuid
from datetime import UTC, datetime, timedelta

import boto3
import pytest
from dotenv import load_dotenv

from frag.usage import DynamoDBUsageLimiter, global_key, user_key

pytestmark = pytest.mark.aws

PAST = (datetime.now(UTC) - timedelta(days=10)).date()


@pytest.fixture
def client():
    load_dotenv()
    return boto3.client(
        "dynamodb", region_name=os.environ.get("AWS_REGION", "us-east-1")
    )


@pytest.fixture
def table():
    load_dotenv()
    return os.environ.get("USAGE_LIMITS__DYNAMODB_TABLE", "frag-usage")


def _limiter(client, table, *, per_user, global_daily):
    return DynamoDBUsageLimiter(
        client,
        table,
        per_user_daily=per_user,
        global_daily=global_daily,
        ttl_days=1,
        today=lambda: PAST,
    )


async def test_the_per_user_cap_refuses_the_third_message(client, table):
    limiter = _limiter(client, table, per_user=2, global_daily=1000)
    user = f"pytest-{uuid.uuid4()}"
    decisions = [await limiter.try_consume(user) for _ in range(3)]
    assert [d.allowed for d in decisions] == [True, True, False]
    assert decisions[2].cap == "user"
    item = client.get_item(TableName=table, Key={"pk": {"S": user_key(user, PAST)}})
    # refused messages are not counted, and the item carries its expiry time
    assert item["Item"]["n"]["N"] == "2"
    assert int(item["Item"]["ttl"]["N"]) > 0


async def test_the_global_cap_binds_across_users_and_counts_neither_on_refusal(
    client, table
):
    # a fresh "day" for this test only, so the global counter starts at 0
    day = PAST - timedelta(days=uuid.uuid4().int % 300 + 1)
    limiter = DynamoDBUsageLimiter(
        client,
        table,
        per_user_daily=5,
        global_daily=2,
        ttl_days=1,
        today=lambda: day,
    )
    first, second = f"pytest-{uuid.uuid4()}", f"pytest-{uuid.uuid4()}"
    assert (await limiter.try_consume(first)).allowed
    assert (await limiter.try_consume(second)).allowed
    third = f"pytest-{uuid.uuid4()}"
    refused = await limiter.try_consume(third)
    assert (refused.allowed, refused.cap) == (False, "global")
    total = client.get_item(TableName=table, Key={"pk": {"S": global_key(day)}})
    assert total["Item"]["n"]["N"] == "2"
    # all or nothing: the refused user's own counter was not created
    refused_user = client.get_item(
        TableName=table, Key={"pk": {"S": user_key(third, day)}}
    )
    assert "Item" not in refused_user


def test_the_table_expires_counters_through_ttl(client, table):
    ttl = client.describe_time_to_live(TableName=table)["TimeToLiveDescription"]
    assert (ttl["TimeToLiveStatus"], ttl["AttributeName"]) in {
        ("ENABLED", "ttl"),
        ("ENABLING", "ttl"),
    }
