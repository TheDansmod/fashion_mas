# AWS calls made during the Phase 2 to 5 session (2026-12-02)

A record of what was done to the AWS account, grouped by the categories used in the plan
(A read-only, B free-tier or test-scale, C billed, D resource change). It covers this
session only; earlier sessions' calls are not listed. Costs are estimates from token
counts and list prices, not from the bill. No account or resource ids are recorded here.

## D. Resource changes (every one through `infra/scripts/deploy.sh`, after a printed change set)

| Stack | Change | Notes |
|---|---|---|
| `storage` | update: artifacts bucket, `frag-usage` table | two Adds only |
| `ops` | create: budget ($25), SNS topic, log group | alert email set to the address the user gave |
| `network` | create | VPC, subnet, IGW, gateway endpoints, security group |
| `ecr` | create | one repository |
| `wake` | create | Lambda with a public function URL (6 starts a day) |
| `iam` | create | instance role and profile |
| `edge` | create | CloudFront distribution, KeyValueStore, function |
| `auth` | update x2 | CloudFront callback URL added; then open sign-up (both `Replacement: False`) |
| `compute` | create, then update x4 | create (instance + SSM parameters); mode/idle parameters added with a user-data update (same instance); `DeploymentMode` flipped to `always-on` and back (one parameter each time) |
| `guard` | create | two budget actions, two alarms, a deny policy |
| `cicd` | create | GitHub OIDC provider, deploy role, CloudFormation service role |

Nothing was deleted. No budget action fired. The change sets for dry runs were created and
discarded without executing (these appear in CloudFormation's history only).

## B. Free-tier or test-scale writes and reads

- **S3 uploads:** the Qdrant snapshot (889 MB compressed to 52 MB), and the instance
  bundle (7.5 KB) several times.
- **ECR:** one arm64 image pushed (about 0.7 GB), and the CI build pushed `:<sha>` and
  `:latest`.
- **SSM Parameter Store:** two SecureStrings written by `put_secrets.sh`, plus the plain
  parameters created by the compute stack.
- **DynamoDB:** about a dozen requests against `frag-usage` from `pytest -m aws` (dated ten
  days back, expired TTL), plus the app's own counters and history during the user's testing.
- **S3 reads:** the 5.8 MB metadata Parquet a few times (catalogue overview, evaluation).
- **Lambda and CloudFront:** a few dozen requests to the wake function and the distribution
  (smoke tests, one real wake).
- **SSM Run Command:** three commands on the instance (the roll, and two idle-check dry
  runs); the roll restarted the stack once.

## C. Billed

| What | Estimate |
|---|---|
| 60-query evaluation: Nova Lite agent (1.66M input tokens, 41k output) plus the Haiku judge | about $0.30 |
| An earlier, abandoned evaluation run (44 of 60; one runaway query) | about $1.03 |
| The user's local chat turns on Haiku (including the failed 101-image turn) | about $0.30 |
| EC2 `t4g.small` hours (first boot, a wake test, the user's verification) | well under $1 |
| The user's browser verification turns on Haiku and Nova embeddings | not measured; at about $0.035 a turn, cents |

## A. Read-only

`sts get-caller-identity`; `bedrock get-inference-profile` (two profiles);
`ec2 describe-managed-prefix-lists`, `describe-instances`; `ssm get-parameter` (AMI
alias), `get-parameters-by-path`; `iam list-open-id-connect-providers`,
`simulate-principal-policy`; `lambda get-account-settings`; `cloudfront
list-cache-policies`, `list-origin-request-policies`; `cloudformation describe-stacks`,
`describe-stack-events`, `validate-template`; `budgets describe-budgets`,
`describe-budget-actions-for-budget`; `cloudfront-keyvaluestore get-key`, `list-keys`;
`cognito-idp describe-user-pool`; `logs describe-log-streams`, `filter-log-events`;
`s3 ls`.

## Not done

A billed Bedrock experiment (about 480 text embeddings, under $0.01) to compare Nova's
query purposes was prepared but not run, because it wasn't approved.
