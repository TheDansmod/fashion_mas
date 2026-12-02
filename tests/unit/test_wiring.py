"""The wiring around the agent: Chainlit handlers, node summaries and resource roles.

These are the entry points where deployment bugs show up, so they get offline tests with
fakes: no AWS, Bedrock, Ollama or Qdrant server is involved.
"""

import importlib
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import ClassVar

import pytest
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from frag import runtime
from frag.checkpointer import open_checkpointer
from frag.runtime import Resources, build_tools_client, open_resources
from frag.settings import (
    AgentSettings,
    ChatHistorySettings,
    CheckpointerSettings,
    EvalSettings,
    LLMSettings,
    ToolsSettings,
    UsageLimitsSettings,
)
from frag.tools.local import LocalToolsClient
from frag.tools.mcp_client import MCPToolsClient
from frag.ui.node_updates import NODE_META
from frag.usage import InMemoryUsageLimiter
from tests.fakes import (
    ChatMockLLM,
    FakeEmbedder,
    FakeS3,
    FakeToolsClient,
    fake_qdrant,
)

# --- node summaries ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("node", "update", "expected"),
    [
        ("intake_node", {}, "Synthesizing inputs"),
        (
            "quantifier_node",
            {"num_recommendations": 2, "requested_item_types": ["pants", "shirt"]},
            "Looking for **2** item(s): pants, shirt.",
        ),
        ("quantifier_node", {"num_recommendations": 1}, "Looking for **1** item(s)."),
        ("intent_node", {"vlm_instructions": "the collar"}, "the collar"),
        (
            "vision_node",
            {"input_images_descriptions": ["a", "b"]},
            "Input Image Descriptions:\n\t- a\n\t- b",
        ),
        (
            "modifier_node",
            {"required_clothes_descriptions": ["red top"]},
            "Searching for clothes with following descriptions:\n\t- red top",
        ),
        (
            "recommender_node",
            {"recommended_clothes_image_paths": ["x.png", "y.png"]},
            "Matched **2** item(s) from the Product Catalogue.",
        ),
        ("critique_node", {"critique_text": "too formal"}, "Critique: too formal"),
        ("critique_node", {}, "satisfactory"),
        ("explanation_node", {}, "Generated recommendation rationale."),
    ],
)
def test_node_summaries(node, update, expected):
    _label, summarise = NODE_META[node]
    assert expected in summarise(update)


# --- resources per role --------------------------------------------------------------


class _FakeCatalogue:
    closed = False


def _patch_resources(monkeypatch):
    opened = []

    @asynccontextmanager
    async def fake_open_catalogue(_settings):
        opened.append("catalogue")
        yield _FakeCatalogue()

    monkeypatch.setattr(runtime, "open_catalogue", fake_open_catalogue)
    built = []

    def fake_build_llm(settings, _region):
        llm = ChatMockLLM()
        built.append((settings.model_id, llm))
        return llm

    monkeypatch.setattr(runtime, "build_llm", fake_build_llm)
    return opened, built


def test_build_tools_client_follows_the_mode(clean_env):
    assert isinstance(
        build_tools_client(clean_env(tools=ToolsSettings(mode="mcp")), None),
        MCPToolsClient,
    )
    assert isinstance(
        build_tools_client(clean_env(tools=ToolsSettings(mode="local")), object()),
        LocalToolsClient,
    )
    with pytest.raises(ValueError, match="open catalogue"):
        build_tools_client(clean_env(tools=ToolsSettings(mode="local")), None)


async def test_mcp_role_opens_only_the_catalogue(clean_env, monkeypatch):
    opened, built = _patch_resources(monkeypatch)
    async with open_resources(clean_env(), "mcp") as resources:
        assert isinstance(resources.catalogue, _FakeCatalogue)
        assert resources.llm is None
        assert resources.tools is None
        assert resources.checkpointer is None
    assert opened == ["catalogue"]
    assert built == []


async def test_agent_role_with_mcp_tools_opens_no_catalogue(clean_env, monkeypatch):
    opened, _ = _patch_resources(monkeypatch)
    settings = clean_env(
        tools=ToolsSettings(mode="mcp"),
        checkpointer=CheckpointerSettings(backend="memory"),
    )
    async with open_resources(settings, "agent") as resources:
        assert isinstance(resources.tools, MCPToolsClient)
        assert isinstance(resources.checkpointer, BaseCheckpointSaver)
        assert resources.catalogue is None
        assert resources.usage_limiter is None  # no usage table configured
    assert opened == []


async def test_agent_role_with_local_tools_and_caps(clean_env, monkeypatch):
    opened, _ = _patch_resources(monkeypatch)
    settings = clean_env(
        tools=ToolsSettings(mode="local"),
        checkpointer=CheckpointerSettings(backend="memory"),
        usage_limits=UsageLimitsSettings(dynamodb_table="frag-usage"),
    )
    async with open_resources(settings, "agent") as resources:
        assert isinstance(resources.tools, LocalToolsClient)
        assert resources.usage_limiter is not None
    assert opened == ["catalogue"]


async def test_eval_role_uses_memory_and_never_the_caps(clean_env, monkeypatch):
    _, built = _patch_resources(monkeypatch)
    settings = clean_env(
        tools=ToolsSettings(mode="local"),
        checkpointer=CheckpointerSettings(backend="sqlite", sqlite_path="/nope/x.db"),
        usage_limits=UsageLimitsSettings(dynamodb_table="frag-usage"),
        evaluation=EvalSettings(
            judge_llm=LLMSettings(
                provider="bedrock", model_id="judge-model", rate_limit_rps=1.0
            )
        ),
    )
    async with open_resources(settings, "eval") as resources:
        assert isinstance(resources.checkpointer, InMemorySaver)  # not the sqlite file
        assert resources.usage_limiter is None
        assert resources.judge_llm is not resources.llm
    assert [model for model, _ in built][-1] == "judge-model"


async def test_eval_role_judges_with_the_agent_llm_by_default(clean_env, monkeypatch):
    _patch_resources(monkeypatch)
    settings = clean_env(tools=ToolsSettings(mode="local"))
    async with open_resources(settings, "eval") as resources:
        assert resources.judge_llm is resources.llm


async def test_dynamodb_checkpointer_is_built_without_a_request():
    settings = CheckpointerSettings(backend="dynamodb", dynamodb_table="some-table")
    async with open_checkpointer(settings, "us-east-1") as saver:
        assert type(saver).__name__ == "DynamoDBSaver"


# --- the Chainlit handlers -----------------------------------------------------------


class _Session(dict):
    def set(self, key, value):
        self[key] = value


class _FakeMessage:
    sent: ClassVar[list] = []

    def __init__(self, content="", elements=None):
        self.content = content
        self.elements = elements or []

    async def send(self):
        _FakeMessage.sent.append(self)


class _FakeStep:
    steps: ClassVar[list] = []

    def __init__(self, name):
        self.name = name
        self.output = ""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        _FakeStep.steps.append((self.name, self.output))


class _FakeImage:
    def __init__(self, path, name, display):
        self.path, self.name, self.display = path, name, display


@pytest.fixture
def chat_app(monkeypatch, tmp_path):
    """The `app` module, imported without reading .env, with Chainlit faked out."""
    monkeypatch.setattr("dotenv.load_dotenv", lambda *_a, **_k: False)
    # Chainlit refuses to register an OAuth callback without a configured provider
    monkeypatch.setenv("OAUTH_COGNITO_CLIENT_ID", "client")
    monkeypatch.setenv("OAUTH_COGNITO_CLIENT_SECRET", "secret")
    monkeypatch.setenv(
        "OAUTH_COGNITO_DOMAIN", "example.auth.us-east-1.amazoncognito.com"
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("app", None)
    app = importlib.import_module("app")
    session = _Session()
    _FakeMessage.sent, _FakeStep.steps = [], []
    monkeypatch.setattr(app.cl, "user_session", session)
    monkeypatch.setattr(app.cl, "Message", _FakeMessage)
    monkeypatch.setattr(app.cl, "Step", _FakeStep)
    monkeypatch.setattr(app.cl, "Image", _FakeImage)
    monkeypatch.setattr(
        app.cl, "context", SimpleNamespace(session=SimpleNamespace(thread_id="t-1"))
    )
    app.session = session
    yield app
    sys.modules.pop("app", None)


def _resources(make_agent_parts, limiter=None):
    return Resources(
        settings=SimpleNamespace(agent=AgentSettings(draw_graph_path=None)),
        llm=make_agent_parts["llm"],
        tools=make_agent_parts["tools"],
        checkpointer=InMemorySaver(),
        usage_limiter=limiter,
    )


@pytest.fixture
def parts():
    return {"llm": ChatMockLLM(), "tools": FakeToolsClient()}


class _ScriptedAgent:
    """Stands in for FashionAgent: yields canned node updates, or fails."""

    def __init__(self, chunks=None, error=None):
        self.chunks, self.error, self.turns = chunks or [], error, []

    async def stream_turn(self, text, image_paths, thread_id, callbacks):  # noqa: ARG002
        self.turns.append((text, image_paths, thread_id))
        if self.error:
            raise self.error
        for chunk in self.chunks:
            yield chunk


def _message(text, *elements):
    return SimpleNamespace(content=text, elements=list(elements))


async def test_start_chat_creates_an_agent_and_greets(chat_app, parts):
    chat_app._app.resources = _resources(parts)
    await chat_app.start_chat()
    assert chat_app.session["thread_id"] == "t-1"
    assert chat_app.session["agent"] is not None
    first = _FakeMessage.sent[-1].content
    assert "recommendations" in first
    assert "Demo limitations -" in first


async def test_chat_resume_uses_the_threads_id(chat_app, parts):
    chat_app._app.resources = _resources(parts)
    await chat_app.chat_resume({"id": "old-thread"})
    assert chat_app.session["thread_id"] == "old-thread"


async def test_a_message_streams_steps_then_sends_the_recommendations(
    chat_app, parts, monkeypatch
):
    chat_app._app.resources = _resources(parts)
    monkeypatch.setattr(
        chat_app,
        "get_settings",
        lambda: SimpleNamespace(token_usage_csv=None, activity_marker_path=None),
    )
    agent = _ScriptedAgent(
        chunks=[
            {"intake_node": {}},
            {"mystery_node": None},
            {
                "explanation_node": {
                    "recommended_clothes_image_paths": ["a.png", "b.png"],
                    "recommended_clothes_explanation": "Because they match.",
                }
            },
        ]
    )
    chat_app.session.update(agent=agent, thread_id="t-1", user=None)
    image = SimpleNamespace(path="in.jpg", mime="image/jpeg")
    pdf = SimpleNamespace(path="x.pdf", mime="application/pdf")
    await chat_app.on_message(_message("pants for this", image, pdf))
    assert agent.turns == [("pants for this", ["in.jpg"], "t-1")]
    assert [name for name, _ in _FakeStep.steps][1] == "⚙️ mystery_node"
    final = _FakeMessage.sent[-1]
    assert final.content == "Because they match."
    assert [e.path for e in final.elements] == ["a.png", "b.png"]


async def test_a_turn_without_recommendations_says_so(chat_app, parts, monkeypatch):
    chat_app._app.resources = _resources(parts)
    monkeypatch.setattr(
        chat_app,
        "get_settings",
        lambda: SimpleNamespace(token_usage_csv=None, activity_marker_path=None),
    )
    chat_app.session.update(
        agent=_ScriptedAgent(chunks=[{"intake_node": {}}]), thread_id="t", user=None
    )
    await chat_app.on_message(_message("hi"))
    assert "No recommendations" in _FakeMessage.sent[-1].content


async def test_an_agent_failure_is_reported_not_raised(chat_app, parts, monkeypatch):
    chat_app._app.resources = _resources(parts)
    monkeypatch.setattr(
        chat_app,
        "get_settings",
        lambda: SimpleNamespace(token_usage_csv=None, activity_marker_path=None),
    )
    chat_app.session.update(
        agent=_ScriptedAgent(error=RuntimeError("boom")), thread_id="t", user=None
    )
    await chat_app.on_message(_message("hi"))
    assert "something went wrong" in _FakeMessage.sent[-1].content


async def test_a_message_over_the_cap_is_refused_before_the_agent_runs(
    chat_app, parts, monkeypatch
):
    limiter = InMemoryUsageLimiter(per_user_daily=1, global_daily=10)
    chat_app._app.resources = _resources(parts, limiter)
    monkeypatch.setattr(
        chat_app,
        "get_settings",
        lambda: SimpleNamespace(token_usage_csv=None, activity_marker_path=None),
    )
    agent = _ScriptedAgent(chunks=[{"intake_node": {}}])
    chat_app.session.update(
        agent=agent, thread_id="t", user=SimpleNamespace(identifier="u1")
    )
    await chat_app.on_message(_message("first"))
    await chat_app.on_message(_message("second"))
    assert len(agent.turns) == 1  # the second never reached the agent
    assert "limit" in _FakeMessage.sent[-1].content.lower()


def test_oauth_callback_identifies_cognito_users_by_sub(chat_app):
    user = SimpleNamespace(metadata={"image": "x"})
    other = chat_app.oauth_callback("github", "tok", {}, user)
    assert other is user
    assert (
        chat_app.oauth_callback("aws-cognito", "tok", {"email": "a@b.c"}, user) is None
    )
    cognito = chat_app.oauth_callback(
        "aws-cognito", "tok", {"sub": "abc", "email": "a@b.c"}, user
    )
    assert cognito.identifier == "abc"  # the internal id keys the history
    assert cognito.display_name == "a@b.c"  # no username claim: the email
    assert cognito.metadata["email"] == "a@b.c"
    assert cognito.metadata["provider"] == "aws-cognito"


@pytest.mark.parametrize(
    ("claims", "shown"),
    [
        ({"sub": "abc", "username": "danish", "email": "a@b.c"}, "danish"),
        # a username equal to the id (or missing) isn't a name worth showing
        ({"sub": "abc", "username": "abc", "email": "a@b.c"}, "a@b.c"),
        ({"sub": "abc"}, "abc"),
    ],
)
def test_the_ui_shows_the_username_not_the_internal_id(chat_app, claims, shown):
    user = SimpleNamespace(metadata={})
    result = chat_app.oauth_callback("aws-cognito", "tok", claims, user)
    assert (result.identifier, result.display_name) == ("abc", shown)


def test_the_data_layer_needs_its_settings(chat_app, clean_env, monkeypatch):
    monkeypatch.setattr(chat_app, "get_settings", clean_env)
    with pytest.raises(ValueError, match="CHAT_HISTORY"):
        chat_app.get_data_layer()


def test_the_data_layer_is_built_from_the_settings(chat_app, clean_env, monkeypatch):
    settings = clean_env(
        chat_history=ChatHistorySettings(dynamodb_table="t", s3_bucket="b")
    )
    monkeypatch.setattr(chat_app, "get_settings", lambda: settings)
    built = {}
    monkeypatch.setattr(
        chat_app, "S3StorageClient", lambda **kw: built.update(storage=kw) or "s3"
    )
    monkeypatch.setattr(
        chat_app, "DynamoDBDataLayer", lambda **kw: built.update(layer=kw) or "layer"
    )
    assert chat_app.get_data_layer() == "layer"
    assert built["storage"]["bucket"] == "b"
    assert built["layer"] == {"table_name": "t", "storage_provider": "s3"}


async def test_startup_opens_resources_and_shutdown_cleans_up(
    chat_app, clean_env, monkeypatch, tmp_path
):
    closed = []

    @asynccontextmanager
    async def fake_open(_settings, role):
        assert role == "agent"
        yield "resources"
        closed.append(True)

    monkeypatch.setattr(chat_app, "open_resources", fake_open)
    monkeypatch.setattr(chat_app, "get_settings", clean_env)
    monkeypatch.setattr(chat_app, "setup_logging", lambda *_a, **_k: None)
    await chat_app.startup()
    assert chat_app._app.resources == "resources"
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(chat_app, "CHAINLIT_FILES_DIR", staging)
    await chat_app.shutdown()
    assert closed == [True]
    assert not staging.exists()
    await chat_app.end_chat()


def test_a_broken_activity_marker_never_fails_a_chat(chat_app, monkeypatch):
    def broken(_path):
        raise OSError("read-only")

    monkeypatch.setattr(chat_app, "touch_activity_marker", broken)
    monkeypatch.setattr(
        chat_app, "get_settings", lambda: SimpleNamespace(activity_marker_path="/x")
    )
    chat_app._mark_activity()  # no exception


# --- the catalogue's startup, and the terminal chat ----------------------------------


async def test_open_catalogue_wires_the_pieces_and_closes_them(clean_env, monkeypatch):
    from frag.catalogue import service  # noqa: PLC0415

    settings = clean_env()
    qdrant = await fake_qdrant(settings.collection)
    closed = []
    s3 = FakeS3()
    s3.close = lambda: closed.append("s3")
    monkeypatch.setattr(service, "build_s3_client", lambda _region: s3)
    monkeypatch.setattr(service, "AsyncQdrantClient", lambda **_kw: qdrant)
    monkeypatch.setattr(
        service,
        "load_metadata",
        _async_value({101: {"category": "JEANS", "description": "d", "price": 1.0}}),
    )
    monkeypatch.setattr(service, "build_embedder", lambda _settings: FakeEmbedder())
    async with service.open_catalogue(settings) as catalogue:
        assert len(catalogue) == 1
        assert "JEANS" in catalogue.categories
    assert closed == ["s3"]


def _async_value(value):
    async def _inner(*_a, **_k):
        return value

    return _inner


class _TurnAgent:
    def __init__(self, results):
        self.results = list(results)
        self.turns = []

    async def run_turn(self, text, images, thread_id, callbacks):  # noqa: ARG002
        self.turns.append((text, images))
        return self.results.pop(0)


async def test_terminal_chat_prints_recommendations_and_follows_up(
    clean_env, monkeypatch, capsys
):
    from frag import cli  # noqa: PLC0415

    agent = _TurnAgent(
        [
            {
                "recommended_clothes_image_paths": [],
                "recommended_clothes_explanation": "",
            },
            {
                "recommended_clothes_image_paths": ["a.png"],
                "recommended_clothes_explanation": "They match.",
            },
        ]
    )
    monkeypatch.setattr(cli, "FashionAgent", lambda **_kw: agent)
    messages = iter([("first", []), ("second", ["i.jpg"]), None])

    async def read():
        return next(messages)

    monkeypatch.setattr(cli, "_read_message", read)
    resources = Resources(settings=clean_env(token_usage_csv=None))
    await cli.chat(resources)
    out = capsys.readouterr().out
    assert "No recommendations could be found" in out
    assert "a.png" in out
    assert "They match." in out
    assert agent.turns == [("first", []), ("second", ["i.jpg"])]


@pytest.mark.parametrize("command", ["chat", "eval", "mcp"])
async def test_cli_runs_each_command_with_its_role(clean_env, monkeypatch, command):
    from frag import cli  # noqa: PLC0415

    roles, ran = [], []

    @asynccontextmanager
    async def fake_open(_settings, role):
        roles.append(role)
        yield Resources(settings=clean_env(), catalogue="catalogue")

    async def record(name, *_a, **_k):
        ran.append(name)

    monkeypatch.setattr(cli, "get_settings", clean_env)
    monkeypatch.setattr(cli, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(cli, "open_resources", fake_open)
    monkeypatch.setattr(cli, "chat", lambda *a, **k: record("chat", *a, **k))
    monkeypatch.setattr(cli, "evaluate", lambda *a, **k: record("eval", *a, **k))
    monkeypatch.setattr(cli, "serve", lambda *a, **k: record("mcp", *a, **k))
    await cli._run(cli._parser().parse_args([command]))
    assert ran == [command]
    assert roles == [{"chat": "agent", "eval": "eval", "mcp": "mcp"}[command]]


async def test_cli_exits_non_zero_when_a_command_fails(clean_env, monkeypatch):
    from frag import cli  # noqa: PLC0415

    @asynccontextmanager
    async def failing_open(_settings, _role):
        msg = "qdrant is down"
        raise RuntimeError(msg)
        yield

    monkeypatch.setattr(cli, "get_settings", clean_env)
    monkeypatch.setattr(cli, "setup_logging", lambda *_a, **_k: None)
    monkeypatch.setattr(cli, "open_resources", failing_open)
    with pytest.raises(SystemExit) as exit_info:
        await cli._run(cli._parser().parse_args(["chat"]))
    assert exit_info.value.code == 1
