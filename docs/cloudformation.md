# AWS resources as code

Every AWS resource FRAG uses belongs to a CloudFormation stack built from
`infra/cloudformation/`, and is created or changed only by the scripts in
`infra/scripts/`. Don't use the console or one-off CLI commands. Account and resource
IDs are left out on purpose (the repo is public); the scripts read them from the stack
outputs.

## What exists (us-east-1)

All stacks are deployed: storage, auth, ops, network, ecr, iam, wake, edge, compute, guard and cicd.

| Stack | Resource | Type | Purpose |
|---|---|---|---|
| `frag-dev-storage` | `frag-fashion-gen-dataset` | S3 bucket | Catalogue: 260,490 PNGs (`images/{idx//1000:03d}/{idx}.png`) and `metadata/fashion_gen_metadata.parquet`, ~7.6 GB. Filled by `scripts/ingest_fashiongen.py`; read in both embedding modes. |
| `frag-dev-storage` | `frag-chainlit-elements-bucket` | S3 bucket | Chainlit chat-history elements (uploaded and recommended images). |
| `frag-dev-storage` | `langgraph-checkpoints` | DynamoDB table (on-demand, TTL `ttl`) | LangGraph checkpointer when `CHECKPOINTER__BACKEND=dynamodb`. |
| `frag-dev-storage` | `chainlit_users` | DynamoDB table (on-demand, GSI `UserThread`) | Chainlit users, threads and steps. |
| `frag-dev-storage` | `frag-dev-artifacts-<account>` | S3 bucket | The Qdrant snapshot (`qdrant/…snapshot.zst`) and the instance bundle (`instance/bundle.tgz`), uploaded by `upload_artifacts.sh`. |
| `frag-dev-storage` | `frag-usage` | DynamoDB table (on-demand, TTL `ttl`) | Daily message counters for the per-user and global caps, and the wake counter. |
| `frag-dev-ops` | `frag-dev-monthly`, `frag-dev-alerts`, `/frag/dev/app` | Budget, SNS topic, log group | Monthly cost budget with email alerts at 50/80/100% actual and 100% forecast; container logs (14 days). |
| `frag-dev-network` | VPC, public subnet, IGW, S3 and DynamoDB gateway endpoints, security group | VPC | Port 8000 only from CloudFront's prefix list; no SSH (use Session Manager). No NAT gateway. |
| `frag-dev-ecr` | `frag-dev/app` | ECR repository | The app image (arm64); only the last 5 are kept. |
| `frag-dev-iam` | `frag-dev-instance` | IAM role + instance profile | Least privilege: Bedrock on the two chat models (profile and foundation-model ARNs in every routed region) and Nova embeddings, S3/DynamoDB on FRAG's own resources, ECR pull, SSM `/frag/dev/*`, logs, Session Manager. |
| `frag-dev-wake` | `frag-dev-wake` | Lambda + function URL | Starts the stopped instance, at most 6 times per UTC day (counter in `frag-usage`). Public URL, reached through CloudFront at `/__wake`. |
| `frag-dev-edge` | distribution, KeyValueStore, function | CloudFront | HTTPS `*.cloudfront.net`, caching off, WebSockets pass through. The function routes to the address in the store, or serves the "asleep" page. |
| `frag-dev-compute` | `frag-dev` | EC2 `t4g.small` + SSM parameters | Docker Compose (Qdrant, MCP, app); first boot restores the snapshot. No Elastic IP. |
| `frag-dev-cicd` | GitHub OIDC provider, `frag-dev-deploy`, `frag-dev-cfn-exec` | IAM | Lets only `main` of this repository deploy without stored keys (see `.github/workflows/07-deploy.yml`). Not deployed by the pipeline. |
| `frag-dev-guard` | budget actions, alarms, deny policy | Budgets, CloudWatch, IAM | At 100% of the budget: stop the instance and deny Bedrock and `ec2:StartInstances` to the instance and wake roles. |
| `frag-dev-auth` | FRAG user pool | Cognito user pool (Essentials, deletion protection on) | Login for the Chainlit UI. Sign-up is open (email plus a code Cognito sends); `create_user.sh` creates invited users, with their email as the username. Spend is bounded by the message caps and the budget actions. |
| `frag-dev-auth` | hosted-UI domain | Cognito domain (managed login v2) | `<prefix>.auth.us-east-1.amazoncognito.com` |
| `frag-dev-auth` | `fashion-mas` | Cognito app client | Authorization-code flow with a client secret, scopes `openid email profile`, callback `http://localhost:8000/auth/oauth/aws-cognito/callback`. |
| `frag-dev-auth` | branding | Cognito managed-login branding | The default login page (required by managed login v2). |

The storage and auth resources are `DeletionPolicy: Retain`, so deleting those stacks leaves
the data in place. Everything else (network, ecr, iam, wake, edge, compute, guard, ops) is
stateless and can be torn down with `teardown.sh`. **Bedrock** has nothing to manage: model access (Claude Haiku 4.5 or Nova Lite
through the `us.` inference profiles, and Nova 2 Multimodal Embeddings) is enabled once
per account in the console.

**Cost:** about $0.18/month, nearly all of it S3 storage for the catalogue. DynamoDB on
demand costs about $0.000001 per request, and Cognito is free up to 10,000 monthly
active users. Bedrock is billed per call: about $0.035 per chat message with Claude Haiku
4.5, and roughly 15× less with Nova Lite.

## Layout

| Path | Contents |
|---|---|
| `infra/cloudformation/storage.yaml` | catalogue and Chainlit elements buckets; checkpointer and Chainlit tables |
| `infra/cloudformation/auth.yaml` | Cognito user pool, hosted-UI domain, app client, login branding |
| `infra/cloudformation/ops.yaml` | monthly budget, alert topic, log group |
| `infra/cloudformation/network.yaml` | VPC, subnet, gateway endpoints, security group |
| `infra/cloudformation/ecr.yaml` | image repository |
| `infra/cloudformation/iam.yaml` | instance role and profile |
| `infra/cloudformation/wake.yaml` | wake Lambda and function URL |
| `infra/cloudformation/edge.yaml` | CloudFront distribution, KeyValueStore, routing function |
| `infra/cloudformation/compute.yaml` | the instance, its first-boot setup, SSM configuration parameters |
| `infra/cloudformation/guard.yaml` | budget actions and instance alarms |
| `infra/cloudformation/cicd.yaml` | GitHub OIDC provider, deploy role, CloudFormation service role |
| `infra/scripts/` | the only supported way to touch AWS resources (below) |

Each layer is its own top-level stack, `frag-$FRAG_ENV-<layer>` (`FRAG_ENV` defaults to
`dev`), so teardown is per layer: removing a future compute layer never touches the
catalogue or the user pool. Later layers follow the same pattern and share values
through `Export`/`!ImportValue`. The region is `AWS_REGION` (default `us-east-1`).
Credentials come from the normal AWS CLI chain (a profile, SSO or environment
variables); no script reads or prints them.

## Scripts

Every script that changes something prints what it will do (a change set, or the list
of resources) and continues only after a typed confirmation. All are safe to re-run.

| Script | What it does |
|---|---|
| `deploy.sh [layer] [Key=Value ...] [--dry-run]` | Sets up or updates the stacks through change sets: all layers in order, or one layer. Parameters you don't pass keep their current values. `--dry-run` prints the change set and discards it. |
| `write_env_from_stack.sh [--write]` | Prints the `.env` lines from the stack outputs. `--write` merges them, plus the Cognito client secret (never printed), into `.env`, keeping a `.env.bak`. |
| `create_user.sh <email>` | Admin-creates a Cognito user. Cognito emails them a temporary password. |
| `upload_artifacts.sh snapshot\|bundle` | Uploads the compressed Qdrant snapshot, or the instance bundle (`compose.prod.yaml` + `deploy/instance`), to the artifacts bucket after a typed confirmation. |
| `push_image.sh [run-id] [tag]` | Pushes the arm64 image built by `05-build-image.yml` to ECR (manual path; CI pushes on merge). |
| `roll_instance.sh [--smoke]` | Rolls a running instance onto the newest image and bundle through SSM, then smoke-tests the URL. |
| `put_secrets.sh` | Copies the Chainlit and Cognito secrets from `.env` into SSM SecureStrings. |
| `teardown.sh <layer>` | Deletes a layer stack and its resources. Refuses any stack that contains a Retain resource, which today means both layers; it's meant for future stateless layers such as compute. |

## Setting it up in a fresh account

```bash
infra/scripts/deploy.sh storage          # pass CatalogueBucketName=/ElementsBucketName= if the names are taken
infra/scripts/deploy.sh auth DomainPrefix=<globally-unique-prefix>
uv run python scripts/ingest_fashiongen.py ...   # fill the catalogue bucket
infra/scripts/write_env_from_stack.sh --write    # .env from the stack outputs
infra/scripts/create_user.sh <email>
```

After that, `infra/scripts/deploy.sh` with no arguments updates every layer, and does
nothing if the templates haven't changed.

## Checks

- `uv run cfn-lint infra/cloudformation/*.yaml` (local; also run in CI).
- `infra/scripts/deploy.sh --dry-run` shows what a deploy would change without changing it.
- Drift: `aws cloudformation detect-stack-drift --stack-name frag-dev-auth` (free), then
  `describe-stack-resource-drifts`.

## Notes

1. Chainlit's Cognito OAuth needs a monkeypatch (`src/frag/ui/chainlit_patches.py`):
   Chainlit's `state` parameter contains characters Cognito rejects.
2. Chainlit's DynamoDB data layer doesn't create its table; `storage.yaml` defines it
   with the schema Chainlit expects (PK/SK + the `UserThread` GSI).
3. Run `uv run chainlit create-secret` once and put the value in `.env` as
   `CHAINLIT_AUTH_SECRET`.
4. Changing the Cognito pool's sign-in attributes, the client's `GenerateSecret`, or the
   domain prefix replaces that resource. `deploy.sh` shows `Replacement: True` in the
   change set; don't execute that casually.

## Deploying the whole stack

Layer order matters (`deploy.sh` with no layer follows it): `storage auth ops network ecr
iam wake edge compute guard`. `edge` comes before `compute` because the instance needs the
store ARN and the CloudFront domain (`CHAINLIT_URL`); `wake` comes before `edge` because
CloudFront routes `/__wake` to it (the Lambda finds the instance by its `frag:env` tag, so
it doesn't need `compute`); `guard` needs the instance.

```bash
infra/scripts/deploy.sh storage
infra/scripts/deploy.sh ops AlertEmail=<you@example.com>   # then click AWS's confirmation link
infra/scripts/deploy.sh network ; infra/scripts/deploy.sh ecr
infra/scripts/deploy.sh iam ; infra/scripts/deploy.sh wake ; infra/scripts/deploy.sh edge
infra/scripts/upload_artifacts.sh snapshot ; infra/scripts/upload_artifacts.sh bundle
# push the arm64 image to the ecr stack's repository (CI in Phase 4), then:
infra/scripts/put_secrets.sh
infra/scripts/deploy.sh compute DeploymentMode=on-demand   # billed by the hour while running
infra/scripts/deploy.sh auth "CallbackUrls=http://localhost:8000/auth/oauth/aws-cognito/callback,https://<distribution-domain>/auth/oauth/aws-cognito/callback"
infra/scripts/deploy.sh guard DeploymentMode=on-demand
```

Notes: a newer Amazon Linux AMI replaces the instance on the next `compute` update (the
data restores from the snapshot, so that is safe, but check the change set). Lambda
reserved concurrency isn't used, because this account's limit is 10 executions in total;
the wake counter's conditional write bounds starts instead.

### After a budget action fires

At 100% of the monthly budget the instance is stopped and `frag-dev-spend-deny` is
attached to the instance and wake roles. To resume (after deciding why spend rose):
`aws budgets execute-budget-action --account-id <id> --budget-name frag-dev-monthly
--action-id <id> --execution-type REVERSE_BUDGET_ACTION` for each action (list them with
`describe-budget-actions-for-budget`), or detach the policy by hand, then start the
instance.

### Cost

The always-free pieces (network, iam, ecr while small, wake, edge at demo traffic, ops)
cost about $0. The instance is the only meaningful cost: about $17/month always-on
(instance, public IPv4, 12 GB gp3), about $2/month on-demand at ~20 awake hours.

### CI/CD

`04-ci.yml` (ruff, pytest, cfn-lint) and `06-checks.yml` (shellcheck, hadolint, an amd64
build, compose validation, a coverage floor) run on every pull request. `05-build-image.yml`
builds the arm64 image on feature branches. `07-deploy.yml` runs on merge to `main`: it
assumes `frag-dev-deploy` through OIDC, pushes the image, updates the stacks through change
sets that may not replace or remove anything, rolls the instance and smoke-tests the URL.
One-off setup: `gh variable set AWS_DEPLOY_ROLE_ARN --body <DeployRoleArn>` and
`gh variable set AWS_CFN_ROLE_ARN --body <CfnExecRoleArn>` (outputs of `frag-dev-cicd`).
