# One image, two entry points (see compose.prod.yaml):
#   app: chainlit run app.py --host 0.0.0.0 --port 8000 --headless   (the default CMD)
#   mcp: frag mcp                                                     (port 9000, /health)
#
# The deployed app uses Nova embeddings and Bedrock, so the `siglip` (torch),
# `local-llm` (Ollama client) and `ingest` groups stay out of the image. Builds for
# linux/amd64 and linux/arm64 (Graviton): every base image and wheel is multi-arch.
# No credentials or .env are ever copied in (.dockerignore); on AWS the instance role
# supplies credentials and bootstrap_env.sh supplies the secrets at start-up.

ARG PYTHON_IMAGE=docker.io/library/python:3.13-slim
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.9

# (the tag is pinned in the ARG default above; hadolint can't see through the variable)
# hadolint ignore=DL3006
FROM ${UV_IMAGE} AS uv

# --- build: resolve and install the locked dependencies into /app/.venv ----------------
# (the tag is pinned in the ARG default above; hadolint can't see through the variable)
# hadolint ignore=DL3006
FROM ${PYTHON_IMAGE} AS build
# extra dependency groups, for a local test image only, e.g.
#   podman build --build-arg EXTRA_GROUPS="--group local-llm" -t frag:local-ollama .
# lets the containers use Ollama on the host instead of Bedrock. Leave empty for AWS.
ARG EXTRA_GROUPS=""
COPY --from=uv /uv /usr/local/bin/uv
# copy (not symlink) into the venv: Chainlit needs real files, and the venv moves to
# the runtime stage; byte-compile once at build time; use the image's Python only
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# dependencies first, so code changes don't invalidate this layer. Only `dev` is a
# default group and --no-dev drops it, so siglip, local-llm and ingest stay out (uv's
# --no-group would override an EXTRA_GROUPS --group, so it isn't used)
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev ${EXTRA_GROUPS} \
        --no-install-project

# then the project itself, installed as a regular (non-editable) package
COPY README.md ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev ${EXTRA_GROUPS} \
        --no-editable

# --- runtime -------------------------------------------------------------------------------
# (the tag is pinned in the ARG default above; hadolint can't see through the variable)
# hadolint ignore=DL3006
FROM ${PYTHON_IMAGE} AS runtime

RUN groupadd --system --gid 10001 frag \
    && useradd --system --uid 10001 --gid frag --home-dir /app --shell /usr/sbin/nologin frag

WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY app.py ./
COPY deploy/chainlit/config.toml .chainlit/config.toml
COPY deploy/chainlit/chainlit.md chainlit.md
# Chainlit looks for chainlit_<language>.md first, and warns on every page load if it's missing
COPY deploy/chainlit/chainlit.md chainlit_en-US.md

# APP_ENV=production: JSON logs on stdout only. TOKEN_USAGE_CSV="" turns the local
# token CSV off. AGENT__TEMP_DIR is the recommendation-image cache (a volume in compose).
ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    APP_ENV=production \
    TOKEN_USAGE_CSV="" \
    AGENT__TEMP_DIR=/var/lib/frag/temp_images

# Chainlit writes its translations and the .files upload folder on first start; do it
# now as root. The non-root user gets the folders it writes at runtime, and /app itself
# (not its contents): Chainlit deletes /app/.files at shutdown, and removing a folder
# needs write access to its parent
RUN python -c "from chainlit.config import init_config; init_config()" \
    && mkdir -p /app/.files /var/lib/frag/temp_images \
    && chown frag:frag /app /app/.files /var/lib/frag/temp_images

USER frag
EXPOSE 8000 9000

CMD ["chainlit", "run", "app.py", "--host", "0.0.0.0", "--port", "8000", "--headless"]
