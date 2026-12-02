#!/usr/bin/env bash
# Write the compose env file from SSM Parameter Store, at every stack start.
#
# Reads every parameter under /frag/<FRAG_ENV>/ (recursively): SecureStrings written
# by infra/scripts/put_secrets.sh (secrets) and plain Strings from the compute stack
# (table and bucket names, Cognito client id and domain, CHAINLIT_URL, ...). The last
# path segment is the variable name: /frag/dev/CHAINLIT_AUTH_SECRET -> CHAINLIT_AUTH_SECRET.
#
# The file is written atomically with mode 600 and never printed; only the variable
# names are logged. Runs on the instance with the instance role
# (ssm:GetParametersByPath on /frag/<env>/* and kms:Decrypt for the SSM key).

source "$(dirname "$0")/_common.sh"

: "${FRAG_ENV:?set FRAG_ENV (normally in /etc/frag/instance.env)}"

# the app can't start without these
REQUIRED=(
  CHAINLIT_AUTH_SECRET
  CHAINLIT_URL
  OAUTH_COGNITO_CLIENT_ID
  OAUTH_COGNITO_CLIENT_SECRET
  OAUTH_COGNITO_DOMAIN
  CHAT_HISTORY__DYNAMODB_TABLE
  CHAT_HISTORY__S3_BUCKET
)

umask 077
mkdir -p "$(dirname "$FRAG_ENV_FILE")"
tmp="$(mktemp "${FRAG_ENV_FILE}.XXXXXX")"
trap 'rm -f "$tmp"' EXIT

# --with-decryption is needed here (on the instance) to read the SecureStrings; the
# values go from the CLI's JSON straight into the file, never to the terminal or logs
aws ssm get-parameters-by-path --path "/frag/${FRAG_ENV}/" --recursive \
  --with-decryption --query 'Parameters[].[Name,Value]' --output json |
  python3 -c '
import json, re, sys

out_path, required = sys.argv[1], sys.argv[2:]
params = json.load(sys.stdin) or []
lines, names = [], []
for name, value in params:
    key = name.rsplit("/", 1)[-1]
    if not re.fullmatch(r"[A-Z_][A-Z0-9_]*", key):
        sys.exit(f"bad parameter name {name!r}: the last segment must be an env var name")
    if "\n" in value or "\x27" in value:
        sys.exit(f"parameter {name!r} contains a newline or a single quote")
    # single quotes: no interpolation by compose, and spaces are kept
    lines.append(f"{key}=\x27{value}\x27")
    names.append(key)
missing = [k for k in required if k not in names]
if missing:
    sys.exit("missing parameters: " + ", ".join(missing))
with open(out_path, "w") as f:
    f.write("\n".join(lines) + "\n")
print("wrote " + ", ".join(sorted(names)), file=sys.stderr)
' "$tmp" "${REQUIRED[@]}"

chmod 600 "$tmp"
mv "$tmp" "$FRAG_ENV_FILE"
trap - EXIT
log "env file ready: $FRAG_ENV_FILE"
