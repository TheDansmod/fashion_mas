#!/usr/bin/env bash
# Upload what the instance fetches on first boot to the artifacts bucket.
#
#   infra/scripts/upload_artifacts.sh snapshot [file.snapshot]
#   infra/scripts/upload_artifacts.sh bundle
#
#   snapshot  the Qdrant snapshot of nova_fashion_gen, compressed with zstd, to
#             s3://<artifacts>/qdrant/nova_fashion_gen.snapshot.zst. Default source: the
#             newest nova_fashion_gen-*.snapshot in ~/.cache/frag-snapshots. About 1 GB of
#             S3 (cents per month); this is a data upload, so it asks first.
#   bundle    compose.prod.yaml and deploy/instance/ as s3://<artifacts>/instance/bundle.tgz
#             (the scripts and systemd units the instance runs; a few KB).
#
# The bucket name comes from the storage stack's output. Re-running overwrites.

source "$(dirname "$0")/_lib.sh"

bucket="$(stack_output "$(stack_name storage)" ArtifactsBucketName)"
[[ -n "$bucket" && "$bucket" != None ]] || die "the storage stack has no ArtifactsBucketName output; deploy storage first"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

case "${1:-}" in
  snapshot)
    src="${2:-}"
    if [[ -z "$src" ]]; then
      src="$(ls -t "$HOME"/.cache/frag-snapshots/nova_fashion_gen-*.snapshot 2>/dev/null | head -1 || true)"
    fi
    [[ -f "$src" ]] || die "snapshot not found; pass its path"
    command -v zstd >/dev/null || die "zstd is required"
    info "compressing $(basename "$src") ($(du -h "$src" | cut -f1))"
    zstd -q -T0 -19 "$src" -o "$work/nova_fashion_gen.snapshot.zst"
    size="$(du -h "$work/nova_fashion_gen.snapshot.zst" | cut -f1)"
    confirm_word YES "Upload $size to s3://$bucket/qdrant/nova_fashion_gen.snapshot.zst?"
    aws s3 cp --only-show-errors "$work/nova_fashion_gen.snapshot.zst" \
      "s3://$bucket/qdrant/nova_fashion_gen.snapshot.zst"
    info "uploaded"
    ;;
  bundle)
    tar -czf "$work/bundle.tgz" -C "$REPO_DIR" compose.prod.yaml deploy/instance
    tar -tzf "$work/bundle.tgz" | sed 's/^/  /' >&2
    confirm_word YES "Upload this bundle to s3://$bucket/instance/bundle.tgz?"
    aws s3 cp --only-show-errors "$work/bundle.tgz" "s3://$bucket/instance/bundle.tgz"
    info "uploaded"
    ;;
  *)
    die "usage: $0 snapshot [file] | bundle"
    ;;
esac
