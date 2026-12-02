#!/usr/bin/env bash
# Copy the app's secrets from .env into SSM Parameter Store as SecureStrings, where
# the instance reads them at start-up (deploy/instance/bootstrap_env.sh).
#
#   infra/scripts/put_secrets.sh                    # CHAINLIT_AUTH_SECRET, OAUTH_COGNITO_CLIENT_SECRET
#   infra/scripts/put_secrets.sh --with-langsmith   # also LANGSMITH_API_KEY
#
# CloudFormation can't create SecureString parameters, so this script does it. It
# prints only parameter NAMES, asks for a typed YES, and passes each value to the AWS
# CLI through a mode-600 temporary file (never on the command line, never printed).
# Parameters: /frag/<env>/<NAME>, encrypted with the account's default aws/ssm key
# (free). Standard parameters are free. Re-running overwrites them.
#
# Non-secret settings (table and bucket names, the Cognito client id and domain,
# CHAINLIT_URL) are plain String parameters created by the compute stack.
#
# Env: FRAG_ENV (default dev), FRAG_ENV_FILE (default <repo>/.env).

source "$(dirname "$0")/_lib.sh"

names=(CHAINLIT_AUTH_SECRET OAUTH_COGNITO_CLIENT_SECRET)
case "${1:-}" in
  "") ;;
  --with-langsmith) names+=(LANGSMITH_API_KEY) ;;
  *) die "usage: $0 [--with-langsmith]" ;;
esac
env_file="${FRAG_ENV_FILE:-${REPO_DIR}/.env}"
[[ -f "$env_file" ]] || die "$env_file not found"

umask 077
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

# Read each value from the env file without sourcing it (no code runs) into its own
# CLI-input JSON file; report only which names were found.
python3 - "$env_file" "$work" "/frag/${FRAG_ENV}" "${names[@]}" <<'PY'
import json, re, sys
from pathlib import Path

env_file, work, prefix, *names = sys.argv[1:]
values = {}
for line in Path(env_file).read_text().splitlines():
    m = re.match(r"\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$", line)
    if m and m.group(1) in names:
        value = m.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[m.group(1)] = value
missing = [n for n in names if not values.get(n) or values[n].startswith("<")]
if missing:
    sys.exit(f"not set in {env_file}: {', '.join(missing)}")
for name in names:
    if "\n" in values[name] or "'" in values[name]:
        sys.exit(f"{name} contains a newline or a single quote (bootstrap_env.sh rejects those)")
    payload = {
        "Name": f"{prefix}/{name}",
        "Value": values[name],
        "Type": "SecureString",
        "Overwrite": True,
        "Tier": "Standard",
    }
    (Path(work) / f"{name}.json").write_text(json.dumps(payload))
PY

info "account: $(aws sts get-caller-identity --query Account --output text), region: ${AWS_REGION}"
info "will write these SecureString parameters (values are not shown):"
for name in "${names[@]}"; do
  echo "  /frag/${FRAG_ENV}/${name}" >&2
done
confirm_word YES "Write ${#names[@]} parameters to SSM Parameter Store?"

for name in "${names[@]}"; do
  aws ssm put-parameter --cli-input-json "file://${work}/${name}.json" \
    --query Version --output text >/dev/null
  info "wrote /frag/${FRAG_ENV}/${name}"
done
