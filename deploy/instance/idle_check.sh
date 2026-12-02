#!/usr/bin/env bash
# On-demand mode: stop the instance when the demo is idle (run every 5 min by
# frag-idle.timer, which is installed in both modes; in always-on mode this script
# does nothing).
#
# Stops when the instance is past its grace period AND either
#   - the activity marker (touched by the app on every chat start, resume and
#     message) is older than IDLE_MINUTES, or
#   - it has been up for MAX_AWAKE_HOURS (hard cap per wake).
# A missing marker counts as "last active at boot". Stopping = mark the demo asleep
# in the KeyValueStore, then `shutdown -h now`; the launch template's
# InstanceInitiatedShutdownBehavior=stop turns that into a stop, not a termination.
#
# Exit 0 and print the decision either way. Test locally with:
#   FRAG_DRY_RUN=1 FRAG_UPTIME_SECONDS=... FRAG_RUN_DIR=... idle_check.sh

source "$(dirname "$0")/_common.sh"

IDLE_MINUTES="${IDLE_MINUTES:-30}"
MAX_AWAKE_HOURS="${MAX_AWAKE_HOURS:-3}"
GRACE_MINUTES="${GRACE_MINUTES:-15}"
DEPLOYMENT_MODE="${DEPLOYMENT_MODE:-on-demand}"
MARKER="${FRAG_RUN_DIR}/last_activity"

# The mode and the limits are SSM parameters (written by the compute stack), read at
# every run, so `deploy.sh compute DeploymentMode=always-on` takes effect within five
# minutes with no restart. If SSM can't be read, the values above are used.
if [[ -n "${FRAG_ENV:-}" && -z "${FRAG_SKIP_SSM:-}" ]]; then
  while IFS=$'\t' read -r name value; do
    case "${name##*/}" in
      DEPLOYMENT_MODE) DEPLOYMENT_MODE="$value" ;;
      IDLE_MINUTES) IDLE_MINUTES="$value" ;;
      MAX_AWAKE_HOURS) MAX_AWAKE_HOURS="$value" ;;
      *) ;;
    esac
  done < <(aws ssm get-parameters \
    --names "/frag/${FRAG_ENV}/DEPLOYMENT_MODE" "/frag/${FRAG_ENV}/IDLE_MINUTES" \
    "/frag/${FRAG_ENV}/MAX_AWAKE_HOURS" \
    --query 'Parameters[].[Name,Value]' --output text 2>/dev/null || true)
fi

if [[ "$DEPLOYMENT_MODE" == always-on ]]; then
  echo "always-on: not stopping"
  exit 0
fi

now="${FRAG_NOW:-$(date +%s)}"
uptime_s="${FRAG_UPTIME_SECONDS:-$(cut -d. -f1 /proc/uptime)}"
boot=$((now - uptime_s))

if [[ -f "$MARKER" ]]; then
  last="$(stat -c %Y "$MARKER")"
  # activity from before this boot (a stale marker) doesn't count
  ((last >= boot)) || last=$boot
else
  last=$boot
fi
idle=$((now - last))

reason=""
if ((uptime_s < GRACE_MINUTES * 60)); then
  echo "awake: in the ${GRACE_MINUTES} min grace period (up $((uptime_s / 60)) min)"
  exit 0
elif ((uptime_s >= MAX_AWAKE_HOURS * 3600)); then
  reason="up for $((uptime_s / 60)) min (cap ${MAX_AWAKE_HOURS} h)"
elif ((idle >= IDLE_MINUTES * 60)); then
  reason="idle for $((idle / 60)) min (limit ${IDLE_MINUTES} min)"
else
  echo "awake: last activity $((idle / 60)) min ago"
  exit 0
fi

echo "stopping: ${reason}"
if [[ "${FRAG_DRY_RUN:-}" == 1 ]]; then
  echo "dry run: would mark the demo asleep and shut down"
  exit 0
fi
# best effort: frag-kvs.service's ExecStop writes "asleep" again during shutdown
bash "${FRAG_HOME}/deploy/instance/kvs_origin.sh" deregister || log "deregister failed"
shutdown -h now
