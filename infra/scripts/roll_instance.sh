#!/usr/bin/env bash
# Roll the running instance onto the newest image and instance bundle, then smoke-test.
#
#   infra/scripts/roll_instance.sh            # roll (if the instance is running), then smoke-test
#   infra/scripts/roll_instance.sh --smoke    # only the smoke test
#
# On-demand mode: a stopped instance is left alone. It pulls the newest `latest` image
# when it starts (start_stack.sh), so the next wake runs the new code; changes to the
# scripts in the bundle only apply on the next roll while it is running.
#
# Runs one command through SSM Run Command (no SSH): download the bundle, restart
# frag-stack.service (which logs in to ECR, pulls, restores nothing it already has, and
# waits until the services are healthy). Needs the bundle uploaded first
# (upload_artifacts.sh bundle) and the image pushed with the `latest` tag.

source "$(dirname "$0")/_lib.sh"

smoke_test() {
  local domain code deadline
  domain="$(stack_output "$(stack_name edge)" DistributionDomain)"
  [[ -n "$domain" && "$domain" != None ]] || die "no edge stack output; nothing to test"
  deadline=$((SECONDS + 300))
  info "smoke test: https://${domain}/"
  while :; do
    code="$(curl -s -o /dev/null -m 15 -w '%{http_code}' "https://${domain}/" || true)"
    # 200: the app answered. 503 is the "asleep" page (fine when the instance is stopped)
    if [[ "$code" == 200 ]]; then info "app answered 200"; return 0; fi
    if ((SECONDS >= deadline)); then
      if [[ "$code" == 503 && "${instance_state:-}" == stopped ]]; then
        info "asleep page (503), as expected while the instance is stopped"
        return 0
      fi
      die "smoke test failed: last status ${code:-none}"
    fi
    sleep 10
  done
}

if [[ "${1:-}" == --smoke ]]; then
  smoke_test
  exit 0
fi

read -r instance_id instance_state < <(aws ec2 describe-instances \
  --filters "Name=tag:frag:env,Values=${FRAG_ENV}" \
  "Name=instance-state-name,Values=pending,running,stopping,stopped" \
  --query 'Reservations[].Instances[].[InstanceId,State.Name]' --output text | head -1)
[[ -n "${instance_id:-}" ]] || die "no FRAG instance found for env ${FRAG_ENV}"
info "instance ${instance_id} is ${instance_state}"

if [[ "$instance_state" != running ]]; then
  info "not running: it will pull the newest image when it starts; nothing to roll"
else
  bucket="$(stack_output "$(stack_name storage)" ArtifactsBucketName)"
  command_id="$(aws ssm send-command --instance-ids "$instance_id" \
    --document-name AWS-RunShellScript --comment "frag roll" \
    --parameters "commands=[\"set -e\",\"aws s3 cp --only-show-errors s3://${bucket}/instance/bundle.tgz /tmp/bundle.tgz\",\"tar -xzf /tmp/bundle.tgz -C /opt/frag\",\"systemctl restart frag-stack.service\"]" \
    --timeout-seconds 1200 --query Command.CommandId --output text)"
  info "waiting for command ${command_id}"
  if ! aws ssm wait command-executed --command-id "$command_id" --instance-id "$instance_id"; then
    aws ssm get-command-invocation --command-id "$command_id" --instance-id "$instance_id" \
      --query '[Status,StandardErrorContent]' --output text >&2 || true
    die "the roll command failed"
  fi
  info "rolled"
fi
smoke_test
