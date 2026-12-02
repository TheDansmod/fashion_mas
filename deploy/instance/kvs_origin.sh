#!/usr/bin/env bash
# Point CloudFront at this instance, or mark the demo asleep.
#
#   kvs_origin.sh register     # once the app answers: origin = this instance's public DNS
#   kvs_origin.sh deregister   # before shutdown: origin = asleep
#
# The viewer-request CloudFront Function (edge stack) reads the key `origin` from the
# KeyValueStore: a host name routes requests to it, "asleep" serves the wake page.
# KeyValueStore writes need the current ETag (optimistic locking), so a conflicting
# write is retried. The data-plane API is signed with SigV4A, which AWS CLI v2 (on
# AL2023) supports. Instance role: cloudfront-keyvaluestore:DescribeKeyValueStore and
# PutKey on FRAG_KVS_ARN.
#
# FRAG_DRY_RUN=1 prints the write instead of making it (local tests).

source "$(dirname "$0")/_common.sh"

: "${FRAG_KVS_ARN:?set FRAG_KVS_ARN (normally in /etc/frag/instance.env)}"
KEY=origin
ASLEEP=asleep

public_hostname() {
  local token
  # IMDSv2
  token="$(curl -fsS -X PUT --max-time 5 http://169.254.169.254/latest/api/token \
    -H 'X-aws-ec2-metadata-token-ttl-seconds: 60')"
  curl -fsS --max-time 5 -H "X-aws-ec2-metadata-token: ${token}" \
    http://169.254.169.254/latest/meta-data/public-hostname
}

put_origin() {
  local value="$1" etag attempt
  if [[ "${FRAG_DRY_RUN:-}" == 1 ]]; then
    echo "dry run: put ${KEY}=${value} in ${FRAG_KVS_ARN}"
    return 0
  fi
  for attempt in 1 2 3 4 5; do
    etag="$(aws cloudfront-keyvaluestore describe-key-value-store \
      --kvs-arn "$FRAG_KVS_ARN" --query ETag --output text)"
    if aws cloudfront-keyvaluestore put-key --kvs-arn "$FRAG_KVS_ARN" \
      --key "$KEY" --value "$value" --if-match "$etag" >/dev/null; then
      log "origin set to ${value}"
      return 0
    fi
    log "put-key failed (attempt ${attempt}); retrying"
    sleep $((attempt * 2))
  done
  die "could not set ${KEY}=${value}"
}

case "${1:-}" in
  register)
    wait_for_url "$APP_URL" 900 || die "the app did not answer at ${APP_URL}"
    host="${FRAG_PUBLIC_HOSTNAME:-$(public_hostname)}"
    [[ -n "$host" ]] || die "the instance has no public DNS name"
    put_origin "$host"
    ;;
  deregister)
    put_origin "$ASLEEP"
    ;;
  *)
    die "usage: $0 register|deregister"
    ;;
esac
