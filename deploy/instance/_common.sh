# shellcheck shell=bash
# Shared settings for the instance scripts in deploy/instance/. Source it; don't run it.
#
# These scripts run ON the EC2 instance (installed to /opt/frag by the compute stack's
# user data), with credentials from the instance role. Nothing here prints a secret.
#
# /etc/frag/instance.env (written by user data; not secret) sets:
#   FRAG_ENV            environment name, e.g. dev (SSM path /frag/<env>/)
#   FRAG_IMAGE          the app image, e.g. <acct>.dkr.ecr.us-east-1.amazonaws.com/frag:<sha>
#   FRAG_KVS_ARN        the CloudFront KeyValueStore holding the origin (edge stack)
#   SNAPSHOT_SOURCE     s3://<artifacts-bucket>/qdrant/<file>.snapshot[.zst|.gz], or a path
#   DEPLOYMENT_MODE     always-on | on-demand
#   IDLE_MINUTES, MAX_AWAKE_HOURS, GRACE_MINUTES   (on-demand mode)
# Every value can also be given in the environment (handy for local tests).

set -euo pipefail

FRAG_INSTANCE_ENV="${FRAG_INSTANCE_ENV:-/etc/frag/instance.env}"
if [[ -f "$FRAG_INSTANCE_ENV" ]]; then
  set -a
  # shellcheck source=/dev/null  # the path is only known at runtime
  source "$FRAG_INSTANCE_ENV"
  set +a
fi

export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""
FRAG_HOME="${FRAG_HOME:-/opt/frag}"
FRAG_DATA_DIR="${FRAG_DATA_DIR:-/var/lib/frag}"
FRAG_ENV_FILE="${FRAG_ENV_FILE:-/etc/frag/frag.env}"
FRAG_RUN_DIR="${FRAG_RUN_DIR:-/run/frag}"
QDRANT_URL="${QDRANT_URL:-http://127.0.0.1:6333}"
APP_URL="${APP_URL:-http://127.0.0.1:8000/}"
export FRAG_DATA_DIR FRAG_ENV_FILE FRAG_RUN_DIR

log() { echo "frag: $*" >&2; }
die() { log "error: $*"; exit 1; }

compose() {
  docker compose -f "${FRAG_HOME}/compose.prod.yaml" "$@"
}

# wait_for_url <url> <seconds>: succeeds once the URL answers with a 2xx/3xx.
wait_for_url() {
  local deadline=$((SECONDS + $2))
  until curl -fsS -o /dev/null --max-time 5 "$1"; do
    ((SECONDS < deadline)) || return 1
    sleep 5
  done
}
