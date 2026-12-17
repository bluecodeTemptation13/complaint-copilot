"""Tests for the Microsoft Foundry (Azure OpenAI) provider. No network and no `openai`
package needed: a small fake module stands in for it."""
import json
import sys
import types

import pytest

from src.agents import llm
from src.agents.llm import AzureOpenAIClient, BadModelOutput, ModelError, make_client
from src.core import azure_client, store, vectors
from src.core.azure_client import AzureSetupError, make_openai, normalise_base_url

CONFIG = {"provider": "azure_openai", "model": "my-deployment", "max_tokens": 200, "temperature": 0}
SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


class FakeAPIError(Exception):
    def __init__(self, message="boom", code=None, status_code=500):
        super().__init__(message)
        self.code, self.status_code = code, status_code


def make_fake_openai():
    """A stand-in for the `openai` module with the names the code uses."""
    module = types.ModuleType("openai")
    for name in ("BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError",
                 "RateLimitError", "APIConnectionError", "APIStatusError"):
        setattr(module, name, type(name, (FakeAPIError,), {}))
    module.APIError = FakeAPIError
    module.APIStatusError.__bases__ = (FakeAPIError,)
    module.created = {}

    class OpenAI:
        def __init__(self, **kwargs):
            module.created.update(kwargs)

    module.OpenAI = OpenAI
    return module


@pytest.fixture
def fake_openai(monkeypatch):
    module = make_fake_openai()
    monkeypatch.setitem(sys.modules, "openai", module)
    return module


class FakeChat:
    """chat.completions.create returns `reply` or raises it."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def reply(arguments, name="t", finish="tool_calls", usage=(11, 4), with_call=True):
    call = types.SimpleNamespace(function=types.SimpleNamespace(name=name, arguments=arguments))
    message = types.SimpleNamespace(tool_calls=[call] if with_call else None)
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=message, finish_reason=finish)],
        usage=types.SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1]))


def client_with(monkeypatch, chat, config=CONFIG):
    monkeypatch.setattr(azure_client, "make_openai", lambda c: types.SimpleNamespace(chat=chat))
    return AzureOpenAIClient(config)


# ---- endpoint and sign-in -------------------------------------------------------------

def test_base_url_accepts_every_common_form():
    want = "https://r.openai.azure.com/openai/v1/"
    for given in ("https://r.openai.azure.com", "https://r.openai.azure.com/",
                  "https://r.openai.azure.com/openai/v1", "https://r.openai.azure.com/openai/v1/"):
        assert normalise_base_url(given) == want


def test_missing_endpoint_or_key_says_what_to_set(monkeypatch):
    monkeypatch.setattr(llm, "load_env", lambda *a, **k: None)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    with pytest.raises(AzureSetupError, match="AZURE_OPENAI_ENDPOINT"):
        make_openai({})
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r.openai.azure.com")
    with pytest.raises(AzureSetupError, match="AZURE_OPENAI_API_KEY"):
        make_openai({})
    with pytest.raises(AzureSetupError, match="Unknown auth"):
        make_openai({"auth": "password"})


def test_client_is_built_for_the_v1_endpoint(monkeypatch, fake_openai):
    monkeypatch.setattr(llm, "load_env", lambda *a, **k: None)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://r.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "secret-key")
    make_openai({})
    assert fake_openai.created["base_url"] == "https://r.openai.azure.com/openai/v1/"
    assert fake_openai.created["api_key"] == "secret-key"


def test_setup_problem_becomes_a_model_error(monkeypatch):
    monkeypatch.setattr(llm, "load_env", lambda *a, **k: None)
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    with pytest.raises(ModelError, match="AZURE_OPENAI_ENDPOINT"):
        AzureOpenAIClient(CONFIG)


# ---- chat call ------------------------------------------------------------------------

def test_forces_one_function_call_and_returns_its_arguments(monkeypatch, fake_openai):
    chat = FakeChat(reply('{"a": 1}'))
    client = client_with(monkeypatch, chat)
    result = client.call_tool("sys", "usr", "t", SCHEMA)
    assert result == {"output": {"a": 1}, "usage": {"input_tokens": 11, "output_tokens": 4}}
    sent = chat.calls[0]
    assert sent["model"] == "my-deployment" and client.model == "my-deployment"
    assert sent["tool_choice"] == {"type": "function", "function": {"name": "t"}}
    assert sent["tools"][0]["function"]["parameters"] == SCHEMA
    assert sent["max_completion_tokens"] == 200 and sent["temperature"] == 0
    assert sent["messages"][0] == {"role": "system", "content": "sys"}


def test_temperature_is_left_out_when_null(monkeypatch, fake_openai):
    chat = FakeChat(reply("{}"))
    client_with(monkeypatch, chat, {**CONFIG, "temperature": None}).call_tool("s", "u", "t", SCHEMA)
    assert "temperature" not in chat.calls[0]


@pytest.mark.parametrize("bad", [
    reply("not json"), reply("[1, 2]"), reply("{}", name="other"), reply("{}", with_call=False),
    reply("{}", with_call=False, finish="length")])
def test_unreadable_answers_are_bad_output_not_crashes(monkeypatch, fake_openai, bad):
    with pytest.raises(BadModelOutput):
        client_with(monkeypatch, FakeChat(bad)).call_tool("s", "u", "t", SCHEMA)


def test_cut_off_answer_says_to_raise_max_tokens(monkeypatch, fake_openai):
    with pytest.raises(BadModelOutput, match="max_tokens"):
        client_with(monkeypatch, FakeChat(reply("{}", with_call=False, finish="length"))).call_tool(
            "s", "u", "t", SCHEMA)


def test_content_filter_escalates_instead_of_crashing(monkeypatch, fake_openai):
    error = fake_openai.BadRequestError("filtered", code="content_filter")
    with pytest.raises(BadModelOutput, match="content filter"):
        client_with(monkeypatch, FakeChat(error)).call_tool("s", "u", "t", SCHEMA)


@pytest.mark.parametrize("name, expect", [
    ("AuthenticationError", "401"), ("PermissionDeniedError", "403"),
    ("NotFoundError", "my-deployment"), ("RateLimitError", "429"),
    ("APIConnectionError", "Cannot reach"), ("BadRequestError", "temperature")])
def test_setup_errors_are_not_swallowed(monkeypatch, fake_openai, name, expect):
    error = getattr(fake_openai, name)("details")
    with pytest.raises(ModelError, match=expect) as caught:
        client_with(monkeypatch, FakeChat(error)).call_tool("s", "u", "t", SCHEMA)
    assert not isinstance(caught.value, BadModelOutput)      # must not be retried or hidden


# ---- choosing the provider ------------------------------------------------------------

def test_make_client_picks_azure(monkeypatch, fake_openai):
    monkeypatch.setattr(azure_client, "make_openai", lambda c: object())
    assert isinstance(make_client(CONFIG), AzureOpenAIClient)


def test_model_config_variable_switches_the_file(monkeypatch):
    monkeypatch.delenv("MODEL_CONFIG", raising=False)
    assert llm.load_model_config()["provider"] == "ollama"
    monkeypatch.setenv("MODEL_CONFIG", "config/model.azure.json")
    assert llm.load_model_config()["provider"] == "azure_openai"


def test_azure_config_files_are_complete():
    config = json.loads(open("config/model.azure.json", encoding="utf-8").read())
    assert {"provider", "model", "max_tokens", "prompt_versions"} <= set(config)
    assert config["provider"] == "azure_openai" and "key" not in json.dumps(config).lower().replace(
        "api_key_env", "").replace("api_key", "")
    search = json.loads(open("config/search.azure.json", encoding="utf-8").read())
    assert search["provider"] == "azure_openai" and search["index_file"] != "data/processed/vectors.json"


# ---- embeddings -----------------------------------------------------------------------

class FakeEmbeddings:
    def __init__(self, drop=0):
        self.calls, self.drop = [], drop
        self.embeddings = self

    def create(self, model, input):
        self.calls.append((model, list(input)))
        items = [types.SimpleNamespace(index=i, embedding=[float(len(t))]) for i, t in enumerate(input)]
        items = items[self.drop:]
        return types.SimpleNamespace(data=list(reversed(items)))     # arrive out of order


def test_embeddings_are_batched_and_kept_in_order(fake_openai):
    texts = ["a" * (i + 1) for i in range(70)]
    client = FakeEmbeddings()
    out = vectors.embed_azure(texts, {"embedding_model": "emb"}, client=client)
    assert [len(batch) for _, batch in client.calls] == [64, 6]
    assert client.calls[0][0] == "emb"
    assert out == [[float(i + 1)] for i in range(70)]


def test_embeddings_count_mismatch_is_an_error(fake_openai):
    with pytest.raises(vectors.VectorError, match="wrong number"):
        vectors.embed_azure(["a", "b"], {"embedding_model": "emb"}, client=FakeEmbeddings(drop=1))


def test_embeddings_missing_deployment_is_explained(fake_openai):
    class Missing:
        embeddings = types.SimpleNamespace(
            create=lambda **k: (_ for _ in ()).throw(fake_openai.NotFoundError("x")))
    with pytest.raises(vectors.VectorError, match="deployment"):
        vectors.embed_azure(["a"], {"embedding_model": "emb"}, client=Missing())


def test_embed_routes_by_provider(monkeypatch):
    monkeypatch.setattr(vectors, "embed_azure", lambda texts, settings, client=None: [[1.0]] * len(texts))
    assert vectors.embed(["a", "b"], {"provider": "azure_openai"}) == [[1.0], [1.0]]


def test_each_search_config_has_its_own_index_file(monkeypatch):
    monkeypatch.delenv("SEARCH_CONFIG", raising=False)
    assert str(store.vectors_file()).replace("\\", "/") == "data/processed/vectors.json"
    monkeypatch.setenv("SEARCH_CONFIG", "config/search.azure.json")
    assert str(store.vectors_file()).replace("\\", "/") == "data/processed/vectors_azure.json"
    assert vectors.load_settings()["provider"] == "azure_openai"


def test_index_made_by_another_embedding_model_is_refused():
    """Switching embedding model must not silently reuse old vectors."""
    chunks = [{"paragraph_id": "p", "search_text": "t"}]
    old = vectors.build_index(chunks, {"embedding_model": "nomic-embed-text", "document_prefix": "d: "},
                              embedder=lambda texts, s: [[1.0]])
    with pytest.raises(vectors.VectorError, match="out of date"):
        vectors.check_index(chunks, old, {"embedding_model": "text-embedding-3-small",
                                          "document_prefix": ""})
