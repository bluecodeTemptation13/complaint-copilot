"""One place that talks to the model. Agents never import a vendor SDK.

AnthropicClient is a substitute for a Foundry deployment (quota was declined).
FakeClient is for tests; its outputs are never evaluation results.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ModelError(RuntimeError):
    pass


class BadModelOutput(ModelError):
    """The model answered, but not in the required shape. Safe to retry or escalate."""


def call_with_retry(client, system, user, tool_name, schema, tries: int = 2) -> dict:
    """Retry once on a malformed answer. Setup errors (key, server down) are not caught."""
    for attempt in range(tries):
        try:
            return client.call_tool(system, user, tool_name, schema)
        except BadModelOutput:
            if attempt == tries - 1:
                raise


def load_model_config() -> dict:
    return json.loads((ROOT / "config" / "model.json").read_text(encoding="utf-8"))


def load_prompt(name: str) -> str:
    return (ROOT / "config" / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip()


def load_env(path: Path = ROOT / ".env") -> None:
    """Tiny .env reader so no extra package is needed. Never prints values."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class AnthropicClient:
    def __init__(self, config: dict):
        load_env()
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ModelError("ANTHROPIC_API_KEY is not set. Put it in the .env file.")
        import anthropic  # imported here so tests do not need the package
        self._client = anthropic.Anthropic()
        self.config = config
        self.model = config["model"]

    def call_tool(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        """Force one tool call and return its arguments plus usage."""
        options = {}
        if self.config.get("temperature") is not None:   # set to null if a model rejects it
            options["temperature"] = self.config["temperature"]
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.config["max_tokens"],
            system=system,
            messages=[{"role": "user", "content": user}],
            tools=[{"name": tool_name, "description": "Return the result.",
                    "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name},
            **options,
        )
        for block in response.content:
            if block.type == "tool_use" and block.name == tool_name:
                return {"output": dict(block.input),
                        "usage": {"input_tokens": response.usage.input_tokens,
                                  "output_tokens": response.usage.output_tokens}}
        raise BadModelOutput("The model did not return the requested tool call.")


class OllamaClient:
    """Local model through Ollama. Free, runs on this machine, nothing leaves it.

    Uses Ollama structured output: the reply is forced to match the JSON schema.
    A small local model is weaker than a hosted one; evaluation numbers must
    be reported with the model name next to them.
    """

    def __init__(self, config: dict):
        self.config = config
        self.model = config["model"]
        self.url = config.get("ollama_url", "http://localhost:11434")

    def call_tool(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        import urllib.error
        import urllib.request
        options = {"num_ctx": self.config.get("num_ctx", 8192),
                   "num_predict": self.config["max_tokens"]}
        if self.config.get("temperature") is not None:
            options["temperature"] = self.config["temperature"]
        payload = {"model": self.model, "stream": False, "format": schema, "options": options,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": user}]}
        request = urllib.request.Request(
            self.url + "/api/chat", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        try:
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=600) as response:
                body = json.loads(response.read())
        except urllib.error.HTTPError as error:
            raise ModelError(f"Ollama returned {error.code}: {error.read().decode()[:300]}")
        except urllib.error.URLError as error:
            raise ModelError(f"Cannot reach Ollama. Is the app running? ({error.reason})")
        try:
            output = json.loads(body["message"]["content"])
        except (KeyError, ValueError):
            raise BadModelOutput("The model did not return valid JSON.")
        if not isinstance(output, dict):
            raise BadModelOutput("The model did not return a JSON object.")
        return {"output": output,
                "usage": {"input_tokens": body.get("prompt_eval_count", 0),
                          "output_tokens": body.get("eval_count", 0)}}


class FakeClient:
    """Returns prepared answers in order. For tests only."""

    model = "fake-model"

    def __init__(self, answers: list[dict]):
        self.answers, self.calls = list(answers), []

    def call_tool(self, system, user, tool_name, schema):
        self.calls.append({"tool": tool_name, "user": user})
        return {"output": self.answers.pop(0), "usage": {"input_tokens": 0, "output_tokens": 0}}


def make_client(config: dict | None = None):
    config = config or load_model_config()
    if config["provider"] == "anthropic":
        return AnthropicClient(config)
    if config["provider"] == "ollama":
        return OllamaClient(config)
    raise ModelError(f"Unknown provider: {config['provider']}")
