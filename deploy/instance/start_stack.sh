#!/usr/bin/env bash
# Start the stack in order: env file, qdrant, first-boot restore, then mcp and app.
# Run by frag-stack.service (ExecStart); `compose stop` is its ExecStop.

source "$(dirname "$0")/_common.sh"

: "${FRAG_IMAGE:?set FRAG_IMAGE (normally in /etc/frag/instance.env)}"
export FRAG_IMAGE

bash "${FRAG_HOME}/deploy/instance/bootstrap_env.sh"

# pull needs a fresh ECR token (they last 12 h); best effort, the image may already be local
registry="${FRAG_IMAGE%%/*}"
if [[ "$registry" == *.dkr.ecr.*.amazonaws.com ]]; then
  aws ecr get-login-password | docker login --username AWS --password-stdin "$registry" >/dev/null ||
    log "ECR login failed; using the local image if there is one"
fi

mkdir -p "${FRAG_DATA_DIR}/qdrant"
# the app (uid 10001 in the image) touches the activity marker here
install -d -m 0755 -o 10001 -g 10001 "$FRAG_RUN_DIR"

# the image tag is `latest`: pick up a newer push on every start (best effort, so a
# start still works offline from the images already on the disk)
compose pull --quiet mcp app || log "could not pull the newest image; using the local one"

compose up -d qdrant
bash "${FRAG_HOME}/deploy/instance/restore_qdrant.sh"
# --wait: return once every service is healthy (or fail)
compose up -d --wait --wait-timeout 600
log "stack is up"
