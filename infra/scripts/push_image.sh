#!/usr/bin/env bash
# Push the arm64 image built by .github/workflows/05-build-image.yml to ECR.
#
#   infra/scripts/push_image.sh [run-id] [tag]    # default: latest successful run, tag "latest"
#
# Downloads the workflow's artifact with `gh`, loads it with podman, tags it as the ecr
# stack's repository and pushes after a typed confirmation. Nothing is built locally
# (the laptop has no arm64 emulation). Replaced by an OIDC deploy role in Phase 4.

source "$(dirname "$0")/_lib.sh"

command -v gh >/dev/null || die "gh is required"
command -v podman >/dev/null || die "podman is required"
run="${1:-}"
tag="${2:-latest}"
repo_uri="$(stack_output "$(stack_name ecr)" AppRepositoryUri)"
[[ -n "$repo_uri" && "$repo_uri" != None ]] || die "deploy the ecr stack first"

if [[ -z "$run" ]]; then
  run="$(gh run list --workflow 05-build-image.yml --status success --limit 1 \
    --json databaseId --jq '.[0].databaseId')"
  [[ -n "$run" && "$run" != null ]] || die "no successful build run found"
fi
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
info "downloading the artifact of run $run"
gh run download "$run" --name frag-arm64-image --dir "$work"
loaded="$(podman load -i "$work/frag-arm64.tar.gz" | sed -n 's/^Loaded image: //p' | head -1)"
[[ -n "$loaded" ]] || die "podman load printed no image name"
arch="$(podman image inspect "$loaded" --format '{{.Architecture}}')"
[[ "$arch" == arm64 ]] || die "the image is $arch, expected arm64"

confirm_word YES "Push $loaded ($arch) to ${repo_uri}:${tag}?"
aws ecr get-login-password | podman login --username AWS --password-stdin "${repo_uri%%/*}" >/dev/null
podman tag "$loaded" "${repo_uri}:${tag}"
podman push "${repo_uri}:${tag}"
info "pushed ${repo_uri}:${tag}"
