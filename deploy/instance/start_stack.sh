#!/usr/bin/env bash
# Start the stack in order: env file, qdrant, first-boot restore, then mcp and app.
# Run by frag-stack.service (ExecStart); `compose stop` is its ExecStop.

source "$(dirname "$0")/_common.sh"

: "${FRAG_IMAGE:?set FRAG_IMAGE (normally in /etc/frag/instance.env)}"
export FRAG_IMAGE

bash "${FRAG_HOME}/deploy/instance/bootstrap_env.sh"

mkdir -p "${FRAG_DATA_DIR}/qdrant"
# the app (uid 10001 in the image) touches the activity marker here
install -d -m 0755 -o 10001 -g 10001 "$FRAG_RUN_DIR"

compose up -d qdrant
bash "${FRAG_HOME}/deploy/instance/restore_qdrant.sh"
# --wait: return once every service is healthy (or fail)
compose up -d --wait --wait-timeout 600
log "stack is up"
