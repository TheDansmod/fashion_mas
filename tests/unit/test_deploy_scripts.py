"""The deployment shell scripts, run offline with a fake `aws` CLI on PATH."""

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
INSTANCE = REPO / "deploy" / "instance"
SCRIPTS = sorted([*INSTANCE.glob("*.sh"), *(REPO / "infra" / "scripts").glob("*.sh")])

NOW = 1_800_000_000  # a fixed "now" for the idle check


def _run(script: Path, *args: str, env: dict[str, str], check: bool = False):
    base = {"PATH": os.environ["PATH"], "HOME": env.get("HOME", "/nonexistent")}
    return subprocess.run(  # noqa: S603  repo scripts with test-controlled arguments
        ["bash", str(script), *args],  # noqa: S607  bash from PATH
        env={**base, **env},
        capture_output=True,
        text=True,
        check=check,
        timeout=60,
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_scripts_parse(script):
    result = subprocess.run(  # noqa: S603  syntax check only
        ["bash", "-n", str(script)],  # noqa: S607  bash from PATH
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def fake_aws(tmp_path):
    """A fake `aws` on PATH; it logs its arguments and prints FAKE_AWS_OUTPUT."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "aws.log"
    script = bin_dir / "aws"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> {log}\n'
        # copy any --cli-input-json file, which the caller deletes on exit
        'for a in "$@"; do case "$a" in file://*) '
        f'cat "${{a#file://}}" >> {log}; echo >> {log};; esac; done\n'
        'if [[ -n "${FAKE_AWS_OUTPUT:-}" ]]; then cat "$FAKE_AWS_OUTPUT"; fi\n'
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return {"PATH": f"{bin_dir}:{os.environ['PATH']}", "log": log}


# --- idle_check.sh -------------------------------------------------------------------


def _idle(tmp_path, uptime_min: int, marker_age_min: int | None, **limits):
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    marker = run_dir / "last_activity"
    marker.unlink(missing_ok=True)
    if marker_age_min is not None:
        marker.touch()
        then = NOW - marker_age_min * 60
        os.utime(marker, (then, then))
    env = {
        "FRAG_INSTANCE_ENV": str(tmp_path / "none.env"),
        "FRAG_RUN_DIR": str(run_dir),
        "FRAG_NOW": str(NOW),
        "FRAG_UPTIME_SECONDS": str(uptime_min * 60),
        "FRAG_DRY_RUN": "1",
        "IDLE_MINUTES": "30",
        "MAX_AWAKE_HOURS": "3",
        "GRACE_MINUTES": "15",
        **{k.upper(): str(v) for k, v in limits.items()},
    }
    result = _run(INSTANCE / "idle_check.sh", env=env, check=True)
    return result.stdout


@pytest.mark.parametrize(
    ("uptime_min", "marker_age_min", "expected"),
    [
        (10, None, "awake: in the 15 min grace period"),
        (60, 5, "awake: last activity 5 min ago"),
        (60, 45, "stopping: idle for 45 min"),
        # no marker: idle since boot
        (40, None, "stopping: idle for 40 min"),
        (20, None, "awake: last activity 20 min ago"),
        # a marker from before this boot doesn't count as activity
        (35, 120, "stopping: idle for 35 min"),
        # the hard cap applies even while the demo is in use
        (180, 1, "stopping: up for 180 min (cap 3 h)"),
    ],
)
def test_idle_check_decisions(tmp_path, uptime_min, marker_age_min, expected):
    out = _idle(tmp_path, uptime_min, marker_age_min)
    assert out.startswith(expected), out
    assert ("dry run: would" in out) == out.startswith("stopping")


def test_idle_check_uses_a_short_idle_limit(tmp_path):
    out = _idle(tmp_path, 20, 2, idle_minutes=1, grace_minutes=0)
    assert out.startswith("stopping: idle for 2 min (limit 1 min)")


def _idle_with_ssm(tmp_path, fake_aws, params: dict[str, str], uptime_min=120):
    """Run idle_check.sh with SSM settings (as on the instance), an idle marker."""
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    output = tmp_path / "ssm.txt"
    output.write_text(
        "".join(f"/frag/dev/{name}\t{value}\n" for name, value in params.items())
    )
    env = {
        "PATH": fake_aws["PATH"],
        "FRAG_INSTANCE_ENV": str(tmp_path / "none.env"),
        "FRAG_ENV": "dev",
        "FRAG_RUN_DIR": str(run_dir),
        "FRAG_NOW": str(NOW),
        "FRAG_UPTIME_SECONDS": str(uptime_min * 60),
        "FRAG_DRY_RUN": "1",
        "FAKE_AWS_OUTPUT": str(output),
    }
    return _run(INSTANCE / "idle_check.sh", env=env, check=True).stdout


def test_idle_check_never_stops_an_always_on_instance(tmp_path, fake_aws):
    out = _idle_with_ssm(tmp_path, fake_aws, {"DEPLOYMENT_MODE": "always-on"})
    assert out.startswith("always-on: not stopping")
    assert "ssm get-parameters" in fake_aws["log"].read_text()


def test_idle_check_takes_its_limits_from_ssm(tmp_path, fake_aws):
    params = {"DEPLOYMENT_MODE": "on-demand", "IDLE_MINUTES": "200"}
    # 120 min up and never active: idle 120 min, under the SSM limit of 200
    out = _idle_with_ssm(tmp_path, fake_aws, params, uptime_min=120)
    assert out.startswith("awake: last activity 120 min ago")
    params["IDLE_MINUTES"] = "60"
    out = _idle_with_ssm(tmp_path, fake_aws, params, uptime_min=120)
    assert out.startswith("stopping: idle for 120 min (limit 60 min)")


# --- bootstrap_env.sh ----------------------------------------------------------------

REQUIRED = {
    "CHAINLIT_AUTH_SECRET": "s3cr3t-value",
    "CHAINLIT_URL": "https://example.cloudfront.net",
    "OAUTH_COGNITO_CLIENT_ID": "client",
    "OAUTH_COGNITO_CLIENT_SECRET": "client-s3cr3t",
    "OAUTH_COGNITO_DOMAIN": "frag.auth.us-east-1.amazoncognito.com",
    "CHAT_HISTORY__DYNAMODB_TABLE": "chainlit",
    "CHAT_HISTORY__S3_BUCKET": "elements",
}


def _bootstrap(tmp_path, fake_aws, params: dict[str, str]):
    output = tmp_path / "params.json"
    output.write_text(json.dumps([[f"/frag/dev/{k}", v] for k, v in params.items()]))
    env_file = tmp_path / "etc" / "frag.env"
    env = {
        "PATH": fake_aws["PATH"],
        "FAKE_AWS_OUTPUT": str(output),
        "FRAG_INSTANCE_ENV": str(tmp_path / "none.env"),
        "FRAG_ENV": "dev",
        "FRAG_ENV_FILE": str(env_file),
    }
    return _run(INSTANCE / "bootstrap_env.sh", env=env), env_file


def test_bootstrap_env_writes_a_private_quoted_env_file(tmp_path, fake_aws):
    params = {**REQUIRED, "OAUTH_COGNITO_SCOPES": "openid email profile"}
    result, env_file = _bootstrap(tmp_path, fake_aws, params)
    assert result.returncode == 0, result.stderr
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600
    lines = env_file.read_text().splitlines()
    assert "OAUTH_COGNITO_SCOPES='openid email profile'" in lines
    assert "CHAINLIT_AUTH_SECRET='s3cr3t-value'" in lines
    # names are logged, values never
    assert "CHAINLIT_AUTH_SECRET" in result.stderr
    assert "s3cr3t" not in result.stdout + result.stderr
    assert "--path /frag/dev/ --recursive" in fake_aws["log"].read_text()


@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({k: v for k, v in REQUIRED.items() if k != "CHAINLIT_URL"}, "missing"),
        ({**REQUIRED, "bad-name": "x"}, "bad parameter name"),
        ({**REQUIRED, "QUOTED": "it's"}, "single quote"),
    ],
)
def test_bootstrap_env_refuses_bad_parameters(tmp_path, fake_aws, params, error):
    result, env_file = _bootstrap(tmp_path, fake_aws, params)
    assert result.returncode != 0
    assert error in result.stderr
    assert not env_file.exists()
    # no temporary file is left behind
    assert not list(env_file.parent.glob("frag.env.*"))


# --- kvs_origin.sh -------------------------------------------------------------------


def test_kvs_origin_dry_run(tmp_path):
    ready = tmp_path / "ready"
    ready.write_text("ok")
    env = {
        "FRAG_INSTANCE_ENV": str(tmp_path / "none.env"),
        "FRAG_KVS_ARN": "arn:aws:cloudfront::123456789012:key-value-store/x",
        "FRAG_DRY_RUN": "1",
        "FRAG_PUBLIC_HOSTNAME": "ec2-1-2-3-4.compute-1.amazonaws.com",
        # curl reads file:// URLs, so no server is needed for "the app answers"
        "APP_URL": ready.as_uri(),
    }
    out = _run(INSTANCE / "kvs_origin.sh", "register", env=env, check=True).stdout
    assert "put origin=ec2-1-2-3-4.compute-1.amazonaws.com" in out
    out = _run(INSTANCE / "kvs_origin.sh", "deregister", env=env, check=True).stdout
    assert "put origin=asleep" in out
    assert _run(INSTANCE / "kvs_origin.sh", "bogus", env=env).returncode != 0


# --- infra/scripts/put_secrets.sh ----------------------------------------------------


def test_put_secrets_sends_values_only_through_files(tmp_path, fake_aws):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CHAINLIT_AUTH_SECRET='chainlit-s3cr3t'\n"
        'OAUTH_COGNITO_CLIENT_SECRET="cognito-s3cr3t"\n'
        "LANGSMITH_API_KEY=ls-s3cr3t\n"
    )
    output = tmp_path / "account.txt"
    output.write_text("123456789012\n")
    env = {
        "PATH": fake_aws["PATH"],
        "FAKE_AWS_OUTPUT": str(output),
        "FRAG_ENV_FILE": str(env_file),
        "FRAG_ASSUME_YES": "1",
    }
    result = _run(REPO / "infra" / "scripts" / "put_secrets.sh", env=env)
    assert result.returncode == 0, result.stderr
    assert "s3cr3t" not in result.stdout + result.stderr
    assert "/frag/dev/CHAINLIT_AUTH_SECRET" in result.stderr

    calls = fake_aws["log"].read_text()
    payloads = [json.loads(line) for line in calls.splitlines() if line.startswith("{")]
    assert {p["Name"]: p["Value"] for p in payloads} == {
        "/frag/dev/CHAINLIT_AUTH_SECRET": "chainlit-s3cr3t",
        "/frag/dev/OAUTH_COGNITO_CLIENT_SECRET": "cognito-s3cr3t",
    }
    assert all(p["Type"] == "SecureString" for p in payloads)
    # no value on any command line
    commands = [line for line in calls.splitlines() if not line.startswith("{")]
    assert not any("s3cr3t" in line for line in commands)


def test_put_secrets_refuses_placeholders(tmp_path, fake_aws):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "CHAINLIT_AUTH_SECRET=<output of `uv run chainlit create-secret`>\n"
        "OAUTH_COGNITO_CLIENT_SECRET=x\n"
    )
    env = {"PATH": fake_aws["PATH"], "FRAG_ENV_FILE": str(env_file)}
    result = _run(REPO / "infra" / "scripts" / "put_secrets.sh", env=env)
    assert result.returncode != 0
    assert "CHAINLIT_AUTH_SECRET" in result.stderr
    assert not fake_aws["log"].exists()
