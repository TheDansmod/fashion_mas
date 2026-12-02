#!/usr/bin/env bash
# Restore the Nova collection from its snapshot, once (first boot).
#
# Does nothing if the collection already has points, so it is safe at every start.
# Must run after Qdrant is up and before the MCP server and app start: the catalogue
# check at their start-up (QdrantConnector.validate) fails if the collection is missing.
#
#   SNAPSHOT_SOURCE   s3://bucket/key or a local path; .zst and .gz are decompressed
#   COLLECTION        default nova_fashion_gen
#   QDRANT_URL        default http://127.0.0.1:6333 (published on loopback only)

source "$(dirname "$0")/_common.sh"

COLLECTION="${COLLECTION:-nova_fashion_gen}"
: "${SNAPSHOT_SOURCE:?set SNAPSHOT_SOURCE (normally in /etc/frag/instance.env)}"

wait_for_url "${QDRANT_URL}/readyz" 120 || die "qdrant is not ready at ${QDRANT_URL}"

points="$(curl -fsS "${QDRANT_URL}/collections/${COLLECTION}" 2>/dev/null |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["points_count"] or 0)' \
  2>/dev/null || echo 0)"
if ((points > 0)); then
  log "collection ${COLLECTION} already has ${points} points; nothing to restore"
  exit 0
fi

work="${FRAG_DATA_DIR}/snapshots"
mkdir -p "$work"
file="${work}/$(basename "$SNAPSHOT_SOURCE")"
if [[ "$SNAPSHOT_SOURCE" == s3://* ]]; then
  log "downloading ${SNAPSHOT_SOURCE}"
  aws s3 cp --only-show-errors "$SNAPSHOT_SOURCE" "$file"
elif [[ "$SNAPSHOT_SOURCE" != "$file" ]]; then
  cp "$SNAPSHOT_SOURCE" "$file"
fi
case "$file" in
  *.zst) zstd -d -f --rm "$file"; file="${file%.zst}" ;;
  *.gz) gunzip -f "$file"; file="${file%.gz}" ;;
esac

log "restoring ${COLLECTION} from $(basename "$file") ($(du -h "$file" | cut -f1))"
# upload (rather than recover-from-location): the file doesn't have to be inside the
# container; priority=snapshot makes the snapshot the source of truth
curl -fsS --max-time 1800 -X POST \
  "${QDRANT_URL}/collections/${COLLECTION}/snapshots/upload?priority=snapshot&wait=true" \
  -H 'Content-Type: multipart/form-data' -F "snapshot=@${file}" >/dev/null

points="$(curl -fsS "${QDRANT_URL}/collections/${COLLECTION}" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["result"]["points_count"] or 0)')"
((points > 0)) || die "restore finished but ${COLLECTION} is empty"
rm -f "$file"
log "restored ${COLLECTION}: ${points} points"
