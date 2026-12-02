<div align="center">

# 👗 FRAG: Fashion Recommendation Agent

**Show it a photo, tell it what you need, and get real products from a 260,000-item catalogue that fit.**

A multimodal, self-correcting agentic RAG system built on LangGraph: it reads your text
and images, plans what to search for, retrieves matching products, critiques its own
picks and explains them.

[![CI](https://github.com/TheDansmod/fashion_mas/actions/workflows/04-ci.yml/badge.svg)](https://github.com/TheDansmod/fashion_mas/actions/workflows/04-ci.yml)
![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C?logo=langchain&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-Bedrock%20·%20S3%20·%20DynamoDB%20·%20Cognito-FF9900?logo=amazonwebservices&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20search-DC244C)
![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)
![Ruff](https://img.shields.io/badge/lint-ruff%20ALL-D7FF64?logo=ruff&logoColor=black)

</div>

https://github.com/user-attachments/assets/cc40f339-4bd2-4075-aea9-9388405977f5

---

## Highlights

| | |
|---|---|
| **Stateful LangGraph agent** | Eight specialised nodes with conditional routing. Each user message is one graph run, and the conversation state is checkpointed per thread, so follow-ups like *"the second one, but in black"* work. |
| **Self-correcting retrieval** | Inspired by Self-RAG: a critique node checks the picks against the request and sends a structured correction back to the planner (up to 3 times). Product IDs the LLM picks are checked against the IDs the search actually returned. |
| **Multimodal end to end** | Uploaded images are described by the vision node, and catalogue images go back to the LLM inside tool results, so it compares what the products *look* like, not just their text. |
| **Two embedding backends** | `siglip` (local, default): Marqo-FashionSigLIP over 260k items. `nova` (AWS): Amazon Nova Multimodal Embeddings over a 10k-item collection. One setting switches them, and a startup check rejects a mismatched collection. |
| **Swappable LLMs** | Claude Haiku 4.5 or Amazon Nova Lite on **AWS Bedrock**, or a local vision model on **Ollama** (`qwen3.5:4b`) for free development. |
| **MCP tool server** | The catalogue tools (semantic search, categories, lookup) run in-process or behind a FastMCP server over streamable HTTP, with identical output either way. |
| **Four checkpointers** | Memory, SQLite, Postgres or DynamoDB, selected by `CHECKPOINTER__BACKEND`. |
| **Chainlit UI** | Streams each node as a step. Cognito sign-in (open sign-up with an emailed code), persistent chat history in DynamoDB + S3, daily message caps, and per-message token accounting. |
| **LLM-as-a-judge evaluation** | 60 curated queries in four groups, scored on visual grounding, item suitability and completeness. Every run is a self-contained, reproducible directory that records completion rate and score. |
| **Deployed on AWS for a few dollars a month** | CloudFront, one Graviton instance that sleeps when idle and wakes from a button, Bedrock, Cognito, DynamoDB and S3, all from CloudFormation. About **$2/month** on demand (see [Deployed on AWS](#deployed-on-aws)). |
| **Spend guards** | Per-user and global daily message caps, a monthly budget with email alerts, and budget actions that stop the instance and deny Bedrock if the bill reaches the limit. Open sign-up is safe because of them. |
| **Infrastructure as code and CI/CD** | Eleven CloudFormation stacks changed only through reviewed change sets. PRs run ruff, 190 offline tests (94% coverage), cfn-lint, shellcheck, hadolint and an image build. A merge to `main` deploys through GitHub OIDC, with no stored AWS keys. |

---

## How the agent thinks

One graph run per user message. Dashed edges are conditional.

```mermaid
flowchart TD
    IN(["User message<br/>text + optional images"]) --> intake

    intake["<b>intake</b><br/>follow-up? rewrite it as a standalone request<br/>and pick the earlier images that still matter"]
    quantifier["<b>quantifier</b><br/>how many items, and which item types"]
    intent["<b>intent</b><br/>what should the vision model look at?"]
    vision["<b>vision</b><br/>describe each uploaded image"]
    modifier["<b>modifier</b><br/>one catalogue-style description per item<br/>(retried until counts and types are right)"]
    recommender["<b>recommender</b><br/>a tool-using agent per description:<br/>categories → semantic search → pick an id"]
    critique{"<b>critique</b><br/>do the picks satisfy the request?"}
    explanation["<b>explanation</b><br/>why each item fits"]

    intake --> quantifier
    quantifier -. "images attached" .-> intent
    quantifier -. "text only" .-> modifier
    intent --> vision --> modifier
    modifier --> recommender --> critique
    critique -. "No: correction (at most 3 times)" .-> modifier
    critique -. "Yes" .-> explanation
    explanation --> OUT(["Products + explanation"])

    classDef llm fill:#eef2ff,stroke:#6366f1,color:#1e1b4b
    classDef tool fill:#ecfdf5,stroke:#10b981,color:#064e3b
    classDef gate fill:#fff7ed,stroke:#f97316,color:#7c2d12
    class intake,quantifier,intent,vision,modifier,explanation llm
    class recommender tool
    class critique gate
```

## System architecture

```mermaid
flowchart LR
    subgraph entry["Entry points"]
        UI["Chainlit UI<br/>Cognito login"]
        CLI["frag chat · frag eval"]
    end

    AGENT["LangGraph agent"]
    LLM[("LLM<br/>Bedrock: Haiku 4.5 · Nova Lite<br/>Ollama: qwen3.5:4b")]
    CKPT[("Checkpointer<br/>memory · SQLite · Postgres · DynamoDB")]
    TOOLS{"Catalogue tools<br/>TOOLS__MODE"}
    MCP["frag mcp<br/>FastMCP server"]
    CAT["Catalogue service"]
    EMB["Query embedder<br/>SigLIP (local) · Nova (Bedrock)"]
    QD[("Qdrant<br/>image vectors")]
    S3[("S3<br/>260k PNGs + metadata Parquet")]
    HIST[("Chat history<br/>DynamoDB + S3")]

    UI --> AGENT
    CLI --> AGENT
    UI --> HIST
    AGENT --> LLM
    AGENT --> CKPT
    AGENT --> TOOLS
    TOOLS -- local --> CAT
    TOOLS -- mcp --> MCP --> CAT
    CAT --> EMB
    CAT --> QD
    CAT --> S3
```

Each process (the UI, the MCP server, `frag eval`) opens its own resources once at
startup through `frag.runtime.open_resources` and closes them on exit. Nothing is shared
in memory between processes, and importing any module has no side effects.

---

## Quickstart

### 1. Install

```bash
uv sync --group siglip --group local-llm      # + --group dev for tests/lint, --group ingest for the HDF5 script
uv sync --all-groups --reinstall-package chainlit --link-mode copy   # Chainlit needs real files, not links
```

- The `siglip` group (CPU-only torch) is needed only for the local SigLIP embedder, and
  `local-llm` only for Ollama.
- Re-run the Chainlit command whenever Chainlit is reinstalled. If your shell sets
  `UV_LINK_MODE=symlink`, then `uv cache clean` or `uv cache prune` silently breaks the
  venv; repair it with `uv sync --reinstall --all-groups`, then the Chainlit command.
- You also need the AWS CLI v2 (system-wide), credentials through a named profile or
  `aws configure sso`, and podman or docker with compose. The catalogue is read from S3
  in every mode.

### 2. Configure

```bash
cp .env.example .env                              # pick a preset (below)
infra/scripts/write_env_from_stack.sh --write     # AWS resource names + the Cognito secret (never printed)
uv run chainlit create-secret                     # put it in .env as CHAINLIT_AUTH_SECRET
infra/scripts/create_user.sh <email>              # an invited user (sign-up is also open)
```

| Preset | LLM | Embeddings | Checkpointer | Cost |
|---|---|---|---|---|
| **Local development** (default) | Ollama `qwen3.5:4b` | SigLIP → `fashion_gen` (260k) | SQLite | free, apart from tiny S3 reads |
| **AWS** | Bedrock Claude Haiku 4.5 | Nova → `nova_fashion_gen` (10k) | DynamoDB | ~$0.035 per message |
| **AWS, budget** | Bedrock Nova Lite (`LLM__MODEL_ID=us.amazon.nova-lite-v1:0`) | either | either | ~15× cheaper than Haiku, and faster |

Every setting has a default in `src/frag/settings.py`; nested settings use a double
underscore (`CHECKPOINTER__BACKEND=dynamodb`). The Bedrock rate limit defaults per model
to ~90% of the account quota (10 requests/minute for Haiku, 200 for Nova Lite).

**Daily message caps** (chat UI only; off unless a table is set): with
`USAGE_LIMITS__DYNAMODB_TABLE`, each message is counted against a per-user cap
(`USAGE_LIMITS__PER_USER_DAILY`, default 15) and a global cap
(`USAGE_LIMITS__GLOBAL_DAILY`, default 60) in one DynamoDB transaction before the agent
runs; both reset at 00:00 UTC. If the counter can't be updated, the message is refused,
so spend stays bounded. The CLI and `frag eval` are never capped.

### 3. Start the services

```bash
podman compose up -d                                  # Qdrant, serving data/qdrant_storage/
podman compose --profile postgres up -d               # optional: Postgres checkpointer
```

For the local LLM, run `ollama pull qwen3.5:4b`, then start Ollama with its prompt cache
in system RAM turned off. By default the cache can grow to 8 GiB, and image-heavy agent
calls once filled 14 GB of RAM and froze the machine:

```bash
LLAMA_ARG_CACHE_RAM=0 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_CONTEXT_LENGTH=16384 \
  systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 ollama serve
```

On an 8 GB GPU, `qwen3.5:4b` runs fully on the GPU in about 3.7 GB of VRAM at a 16k
context. Keep `LLM__REASONING=false` (the default): with thinking on, small models
return empty or invalid structured output.

### 4. Run

| What | Command |
|---|---|
| Chat UI | `uv run chainlit run app.py`, then open http://localhost:8000 |
| Terminal chat | `uv run frag chat` |
| MCP server | `uv run frag mcp` (port 9000, `/health`), plus `TOOLS__MODE=mcp` for the agent |
| Evaluation | `uv run frag eval [--limit N] [--skip-judge] [--skip-run --run-dir DIR]` |

---

## Evaluation

`frag eval` runs the agent over 60 curated queries (five groups, in `data/evaluation_data/`), then has
an LLM judge score each answer for **visual grounding**, **item suitability** and
**completeness** (rubric-based LLM-as-a-judge in the style of G-Eval: the judge writes
its one-sentence assessment of each criterion before the score). Rule-based
**constraint checks** run next to the judge, with no LLM: did the answer return as many
items as the agent read from the request, and cover every item type the request
named? (They check the agent against its own reading of the request; the judge's
completeness score catches a misread request.) Each run writes a self-contained directory
`data/evaluation_runs/<UTC time>/`:

```
config.json       models, embedding backend, collection size, git commit
results.jsonl     one line per query, with status ok | no_recommendations | error
judgement.jsonl   one line per judged query
summary.json      completed/total, mean ± std with a bootstrap 95% CI, and the
                  constraint-check pass counts, overall and per group
images/           copies of every input and recommended image
```

Failed queries are counted, not dropped, so the score always comes with a completion
rate. The judge defaults to the agent's LLM; set `EVALUATION__JUDGE_LLM__PROVIDER=bedrock`
to judge with Claude while the agent runs locally (~$0.30 for 60 queries; ~$3–5 with the
agent on Bedrock too).

### Results

Run `20261202T032741Z`: agent **Amazon Nova Lite** on Bedrock, judge **Claude Haiku 4.5**
(a different model, because self-judging inflates scores), search by Marqo-FashionSigLIP
over the full 260,490-item `fashion_gen` collection.

| | |
|---|---|
| **Completed** | **60 / 60** queries, 0 judge errors |
| **Score (0-10)** | **8.41** (95% bootstrap CI 7.95-8.81, std 1.66) |
| By group (1 to 5) | 9.37 · 7.69 (20 queries) · 8.91 · 8.46 · 8.35 |
| Right number of items | 60 / 60 (rule-based, no LLM) |
| Latency per query | median 15.6 s, p95 40.1 s, max 54 s (laptop, includes the self-correction loop) |
| Cost | about $0.30 in total: Nova Lite 1.7M input tokens (about $0.11) plus the Haiku judge (about $0.20) |

How to read it:
- The judge scores each answer against the request and the pictures. It's a model's
  opinion, not a human's; the criteria and the explanation written before each score are
  in `judgement.jsonl`.
- The rule-based *item types* check passed only 32 of 60 queries, and **isn't reported as
  a quality figure**: it looks for the requested word in the catalogue description, so
  "shoes" fails on a result described as "loafers", "bottom" on "trousers" and "dresses"
  on "dress". The answers it fails (e.g. trousers plus loafers for "a pant and a pair of
  shoes") are correct.
- The deployed demo uses the 10,000-item Nova collection, which has no shoes, bags or
  accessories, so shoe and bag queries will do worse there than in this run.
- An earlier Nova run had one query loop for 47 minutes and 15.6M tokens ($0.94). The
  per-item search cap (`AGENT__MAX_SEARCHES_PER_ITEM`, default 4) fixed that; this run
  has no such cases.

> **Tip:** turn LangSmith tracing off for evaluation runs (`LANGSMITH_TRACING=false`).
> The traces include every base64 image, and uploading them can stall a run for minutes.

---

## Quality

```bash
uv run pytest                 # offline: fakes for the LLM, catalogue and AWS
uv run pytest -m ollama       # slow model-quality tests on the real agent (local Ollama, Qdrant, S3)
uv run ruff check             # every rule enabled; each exception is justified in ruff.toml
uv run cfn-lint infra/cloudformation/*.yaml
```

The offline suite also runs the deployment shell scripts (`deploy/instance/`,
`infra/scripts/put_secrets.sh`) against a fake `aws` CLI: the idle-shutdown decision, the
env file written from SSM, and that no secret value ever reaches a command line or log.

Opt-in markers `aws` and `bedrock` cover tests that touch real (and, for Bedrock, billed)
services. CI runs on every pull request into `main`, with no cloud credentials:
`04-ci.yml` (ruff, the offline suite, cfn-lint) and `06-checks.yml` (shellcheck,
hadolint, an amd64 image build, compose validation and a 90% coverage floor; coverage is
94%). A merge to `main` runs `07-deploy.yml`: build the arm64 image, update the stacks
through change sets that may not replace or remove anything, roll the instance and
smoke-test the URL. For coverage:
`uv run pytest --cov=src/frag --cov-report=term-missing:skip-covered`.

---

## Deployed on AWS

```mermaid
flowchart LR
    U(["Browser"]) -- "HTTPS / WebSocket" --> CF["CloudFront<br/>*.cloudfront.net"]
    CF --> FN["CloudFront Function<br/>reads the origin from a KeyValueStore"]
    FN -- "asleep" --> PAGE["Asleep page + Wake button"]
    PAGE -- "POST /__wake" --> WAKE["Wake Lambda<br/>6 starts per day"]
    WAKE -- "ec2:StartInstances" --> EC2
    FN -- "instance DNS, port 8000" --> EC2
    subgraph EC2["EC2 t4g.small (Graviton)"]
        APP["Chainlit app"] --> MCP["MCP server"] --> QD[("Qdrant<br/>10k vectors")]
    end
    EC2 -. "registers itself" .-> FN
    EC2 --> BR["Bedrock<br/>Haiku 4.5 / Nova Lite / Nova embeddings"]
    EC2 --> DDB[("DynamoDB<br/>checkpoints, chat history, caps")]
    EC2 --> S3[("S3<br/>catalogue, elements, snapshot")]
    U -- login --> COG["Cognito<br/>open sign-up"]
    GH["GitHub Actions"] -- "OIDC, no keys" --> ECR["ECR + CloudFormation + SSM"] --> EC2
```

**The request path.** Browsers reach a free `*.cloudfront.net` HTTPS address. A
CloudFront Function reads one key from a KeyValueStore: the instance's current public DNS
name, or `asleep`. If it holds a name, the request goes to the instance on port 8000
(security group: CloudFront's address list only, no SSH); otherwise the function answers
with the "demo is asleep" page. The instance writes its own address into the store when
the app is healthy and writes `asleep` before it shuts down, so its changing public IP
never needs a CloudFront update and there is no Elastic IP to pay for.

**Stacks** (all in [`infra/cloudformation/`](infra/cloudformation/), one per layer,
`frag-dev-<layer>`):

| Stack | What it owns |
|---|---|
| `storage` | catalogue bucket (260k PNGs + metadata), chat-elements bucket, artifacts bucket (Qdrant snapshot), checkpoint, chat-history and usage-counter tables (all retained) |
| `auth` | Cognito user pool, hosted-UI domain, app client (open sign-up) |
| `ops` | monthly budget with email alerts, SNS topic, container log group |
| `network` | VPC, one public subnet, S3 and DynamoDB gateway endpoints (free), security group |
| `ecr` | the image repository (last 5 images kept) |
| `iam` | the instance role: Bedrock on the two chat models and Nova embeddings, and only FRAG's own buckets, tables and parameters |
| `wake` | the wake Lambda and its function URL |
| `edge` | CloudFront distribution, KeyValueStore, routing function |
| `compute` | the instance, its first-boot setup and the SSM configuration |
| `guard` | the two budget actions and the instance alarms |
| `cicd` | the GitHub OIDC provider, the deploy role and CloudFormation's service role |

```bash
infra/scripts/deploy.sh [layer] [Param=Value ...] [--dry-run]   # a change set, then a typed YES
infra/scripts/teardown.sh <layer>                               # refuses stacks that hold data
```

[`docs/cloudformation.md`](docs/cloudformation.md) has the resource list, the deploy
order and why it is that order.

### Waking the demo, and the two modes

The deployment runs in one of two modes, chosen by the `DeploymentMode` parameter.

**On demand (the default, about $2/month).** The instance stops itself when nobody is
using it.
1. Open the CloudFront URL. If the instance is stopped you see "The demo is asleep".
2. Press **Wake it up**. The Lambda starts the instance (at most **6 wakes per UTC day**;
   after that the page says to try again tomorrow).
3. Wait. The page shows "Waking up..." and reloads by itself when the app answers.
   **Measured: 72 seconds** from pressing the button to the app answering, once the image
   and snapshot are already on the disk. Allow up to **2 to 3 minutes** (a new image to
   pull, or CloudFront's store catching up). The very first boot of a new instance takes
   about **3.5 minutes** because it installs Docker, pulls the image and restores the
   Qdrant snapshot.
4. Sign in with Cognito (or sign up) and chat. Your history is in DynamoDB, so a thread
   survives the instance stopping.
5. **It goes back to sleep** 30 minutes after the last chat message (`IdleMinutes`), or
   3 hours after waking (`MaxAwakeHours`), whichever comes first. A timer checks every
   5 minutes, with a 15-minute grace period after boot.

**Always on (about $17/month).** The instance never stops itself, so there is no wait.

Switching is a parameter update; it doesn't touch the instance and needs no restart.
The idle timer reads the mode from SSM Parameter Store every 5 minutes:

```bash
infra/scripts/deploy.sh compute DeploymentMode=always-on   # review the change set, type YES
infra/scripts/deploy.sh guard   DeploymentMode=always-on   # drops the CPU-idle stop alarm
# back again:
infra/scripts/deploy.sh compute DeploymentMode=on-demand
infra/scripts/deploy.sh guard   DeploymentMode=on-demand
```

If the instance is stopped when you switch to always-on, wake it from the page (or
`aws ec2 start-instances`). `IdleMinutes` and `MaxAwakeHours` are parameters of the
`compute` stack in the same way.

### Spend guards

Open sign-up means strangers can sign in, so cost is bounded in three layers, from
fastest to slowest:

| Layer | Bounds | Reacts |
|---|---|---|
| **Per-user daily cap** (15 messages) | one person's Bedrock spend | immediately |
| **Global daily cap** (60 messages) | everyone's, including throwaway accounts | immediately |
| **Budget actions** at 100% of the $25 monthly budget | the whole account | within hours (billing data lags) |

The caps are two DynamoDB counters incremented in one transaction before the agent runs:
a message counts against both or neither, a refused message costs nothing, and a
DynamoDB failure refuses the message (fail closed). Both reset at 00:00 UTC. Verified
against the real table (`pytest -m aws tests/integration/test_usage_aws.py`): the third
message of a 2-message cap is refused, the global cap binds across users, and the
counters carry a TTL. Also: alert emails at 50, 80 and 100% of the budget and on a
forecast over 100%; at 100% a budget action stops the instance and another attaches a
deny policy (Bedrock and `ec2:StartInstances`) to the instance and wake roles. After one
fires, [`docs/cloudformation.md`](docs/cloudformation.md) says how to reverse it.
The wake itself is capped at 6 per day, which bounds instance hours at about $0.40/day
even if someone presses the button all month.

### What it costs

| Item | Always on | On demand (about 20 awake h/month) |
|---|---|---|
| EC2 t4g.small ($0.0168/h) | ~$12.30 | ~$0.34 |
| Public IPv4 (only while running) | ~$3.65 | ~$0.10 |
| EBS gp3, 12 GB (billed while stopped) | ~$0.96 | ~$0.96 |
| S3 (catalogue 7.6 GB, snapshot, elements) and ECR | ~$0.30 | ~$0.30 |
| CloudFront, Lambda, Cognito, DynamoDB, SSM, logs, Budgets | ~$0 | ~$0 |
| **Infrastructure** | **~$17** | **~$1.70** |
| Bedrock | about $0.035 per chat turn on Haiku 4.5 (about 15 times less on Nova Lite) | same |

Figures are estimates from AWS list prices, not from the bill. A long break can drop to
about $0.30/month by deleting the `compute` stack (`infra/scripts/teardown.sh compute`)
and recreating it later.

### What's in the demo catalogue

The deployed demo searches **10,000 photos**, not the full 260,490 (embedding all of them
with Nova would have cost money, so only a 10k slice was indexed). Several photos show
the same product, so the 10k photos are only about **2,500 distinct products**. Counts
below are from the live Qdrant collection and the metadata Parquet:

| Category | Photos | Distinct products | Price range (USD) | Examples |
|---|---|---|---|---|
| Tops | 2,606 | 644 | 30 to 4,550 | Black tank top; heathered grey polo |
| Sweaters (and sweatshirts) | 1,381 | 347 | 125 to 3,570 | Black cardigan; zipped sweatshirt |
| Jackets and coats | 1,227 | 304 | 90 to 10,090 | Dark olive leather jacket; suede bomber |
| Pants | 1,186 | 300 | 70 to 4,025 | Navy fatigue trousers |
| Shirts | 878 | 220 | 150 to 1,450 | Denim shirt; flannel plaid shirt |
| Shorts | 869 | 217 | 50 to 2,995 | Lounge shorts; chino shorts |
| Jeans | 657 | 164 | 70 to 2,250 | Coated black jeans; overdyed jeans |
| Suits and blazers | 329 | 84 | 375 to 6,550 | Tuxedo blazer; two-piece wool suit |
| Dresses | 318 | 81 | 225 to 9,225 | Fitted tech-suiting dress; panelled dress |
| Skirts | 266 | 67 | 195 to 2,975 | Tulip skirt; leather-panelled skirt |
| Hats | 180 | 57 | 65 to 1,380 | Distressed baseball caps |
| Jumpsuits | 49 | 12 | 340 to 2,200 | Neoprene romper; tuxedo jumpsuit |
| Ties | 20 | 6 | 170 to 210 | Silk printed tie |
| Swimwear | 17 | 4 | 165 to 410 | Racerback swim top; bikini bottom |
| Lingerie | 13 | 3 | 395 to 450 | Crop halter top |
| Belts and suspenders | 4 | 1 | 1,300 | Fringed leather belt |

What that means for results:
- **Not in it:** shoes, bags, jewellery, sunglasses, scarves, watches and most
  accessories. 11 of the 60 evaluation queries ask for such items and can only be
  partly met.
- **One season and a designer skew.** Everything is Spring/Summer 2014 from 123
  designer brands (the most common are Dsquared2, Kenzo, Balmain, Givenchy and
  Alexander Wang). The median price is $455.
- **Menswear heavy:** about 69% of the photos are menswear and 31% womenswear, and
  women's categories such as skirts, dresses and swimwear are small.
- **Colours:** the descriptions mention black in about half of the photos, white in
  about a third, then blue, grey, green and red (about 7%). Rare colours or very
  specific requests often get only the nearest match.

### Known limitations

- **The catalogue is small and specific** (above): 10,000 photos, about 2,500 products,
  one season, no shoes or bags. Search quality in the demo is limited by it as much as
  by the agent, and results are sometimes only an approximate match or fewer items than
  asked for. The 60-query evaluation ran against the 260k catalogue, so its score does not
  describe the demo exactly.
- **It is slow.** A reply usually takes **1 to 3 minutes**: each message makes a dozen or
  more model calls, and Claude Haiku 4.5 is limited to 10 requests per minute on this
  account. Nova Lite (200 per minute) is faster and weaker.
- **Embedding quota.** Each search embeds its query text with Nova Multimodal Embeddings,
  and this account's quota for it is **20 requests per minute**, shared by every user. It
  also means the 10k collection was slow to build and a full 260k re-embedding would take
  days (see the guide).
- **Cold start.** After sleeping, waking takes about 1 to 3 minutes (72 seconds measured);
  a brand-new instance about 3.5 minutes.
- **Daily limits.** 15 messages per person and 60 in total per UTC day; 6 wakes per day.
- **A reply in progress is lost if the instance stops**; saved history can be reopened.
- **Photos and chats are stored** in AWS (DynamoDB, S3) for the history feature. A user's
  own upload from an old turn is kept only on the instance, so after the instance is
  replaced, a follow-up that reuses it needs the photo again.
- **One instance, one availability zone, 2 GB of RAM.** No high availability and no
  zero-downtime deploys.
- Billing-based budget actions lag by hours; the message caps are what keep daily spend
  small. Cognito's default email sending allows about 50 emails a day, and the Essentials
  tier has no bot protection.
- The CI deploy role can change most FRAG resources on purpose, so write access to
  `main` is deploy access; keep branch protection on.

---

## Containers

One image (`Dockerfile`: `python:3.13-slim`, uv, non-root, amd64 and arm64) has two
entry points: the Chainlit app (default) and `frag mcp`. It's built without the `siglip`,
`local-llm` and `ingest` groups, since the deployment uses Nova embeddings and Bedrock,
and it never contains `.env` or data (`.dockerignore` is an allow-list).
`compose.prod.yaml` runs `qdrant -> mcp -> app` with health checks, memory limits and
CloudWatch logs; only port 8000 is published.

On the instance, `deploy/instance/` holds what systemd runs: `start_stack.sh` (env file
from SSM Parameter Store, then Qdrant, a first-boot snapshot restore, then the app),
`kvs_origin.sh` (points CloudFront at the instance, or marks the demo asleep) and
`idle_check.sh` on a 5-minute timer (in on-demand mode it stops the instance once the
app's activity marker is older than the idle limit). Secrets reach SSM only through
`infra/scripts/put_secrets.sh`, which shows parameter names, never values.

```bash
podman build -t frag:local .                     # or docker build
```

---

## Project layout

```
app.py                     Chainlit entry point (UI, auth, chat history, message caps)
Dockerfile · compose.prod.yaml   the deployment image and stack
deploy/                    Chainlit config for the image; instance scripts and systemd units
src/frag/
├── settings.py            one Pydantic settings tree, pure and cached
├── runtime.py             open_resources(): LLM, checkpointer, catalogue, tools per process
├── llm.py · checkpointer.py · logging_setup.py · tokens.py · messages.py · prompts.py
├── usage.py               daily per-user and global message caps (DynamoDB, fail closed)
├── cli.py                 frag chat | eval | mcp
├── agent/                 graph.py (nodes + routing), state.py, schemas.py
├── catalogue/             S3 store, embedders, Qdrant search, the Catalogue service
├── tools/                 the ToolsClient protocol; in-process and MCP clients
├── mcp_server/            FastMCP server over the catalogue
├── evaluation/            the LLM-as-a-judge pipeline
└── ui/                    Chainlit step summaries and two Chainlit bug patches
scripts/                   data pipeline: HDF5 ingestion, vector DB build (record), Qdrant admin
infra/                     CloudFormation templates and the deploy/teardown scripts
tests/                     unit, integration and opt-in model-quality tests
```

**Data pipeline scripts** (run by path, e.g. `uv run python scripts/qdrant_admin.py info`):
`ingest_fashiongen.py` turns the Fashion-Gen HDF5 file into PNGs and Parquet on S3;
`build_vector_db.py` records how the Nova collection was embedded (billed, and it asks
first); `qdrant_admin.py` provides `info`, `sample`, `snapshot`, `restore` and
`copy-subset`.
