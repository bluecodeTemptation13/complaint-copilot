"""One place that talks to the model. Agents never import a vendor SDK.

AzureOpenAIClient talks to a model deployed in Microsoft Foundry (Azure OpenAI v1 API).
OllamaClient is the local stand-in used while Foundry quota was blocked.
AnthropicClient is another substitute, kept for completeness.
FakeClient is for tests; its outputs are never evaluation results.

Pick the provider in the config file. MODEL_CONFIG=config/model.azure.json (environment
variable) switches every script to Foundry without any code change.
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
    """config/model.json, or the file named by the MODEL_CONFIG environment variable."""
    chosen = os.environ.get("MODEL_CONFIG")
    path = Path(chosen) if chosen else ROOT / "config" / "model.json"
    if chosen and not path.is_absolute():
        path = Path.cwd() / path
    return json.loads(path.read_text(encoding="utf-8"))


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


class AzureOpenAIClient:
    """A model deployed in Microsoft Foundry, called through the OpenAI v1 API.

    Same contract as the other clients: force one function call and return its
    arguments. config["model"] is the DEPLOYMENT NAME. Reasoning models reject
    "temperature": set it to null for them and raise max_tokens, because their hidden
    reasoning counts against max_completion_tokens.
    """

    def __init__(self, config: dict):
        from src.core import azure_client
        self.config = config
        self.model = config["model"]
        try:
            self._client = azure_client.make_openai(config)
        except azure_client.AzureSetupError as error:
            raise ModelError(str(error))

    def call_tool(self, system: str, user: str, tool_name: str, schema: dict) -> dict:
        import openai
        options = {}
        if self.config.get("temperature") is not None:   # set to null if a model rejects it
            options["temperature"] = self.config["temperature"]
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                max_completion_tokens=self.config["max_tokens"],
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": user}],
                tools=[{"type": "function", "function": {
                    "name": tool_name, "description": "Return the result.", "parameters": schema}}],
                tool_choice={"type": "function", "function": {"name": tool_name}},
                **options)
        except openai.BadRequestError as error:
            if getattr(error, "code", None) == "content_filter":
                # Foundry's content filter blocked the text. Escalate, do not crash.
                raise BadModelOutput("Blocked by the Foundry content filter.")
            raise ModelError(f"Azure OpenAI rejected the request: {str(error)[:300]}. "
                             'If it mentions temperature, set "temperature": null.')
        except openai.AuthenticationError:
            raise ModelError("Azure OpenAI refused the sign-in (401). Check the key, or the "
                             "role Cognitive Services OpenAI User for Entra sign-in.")
        except openai.PermissionDeniedError:
            raise ModelError("Azure OpenAI denied access (403). Check the role and network settings.")
        except openai.NotFoundError:
            raise ModelError(f'Deployment "{self.model}" not found (404). Check the deployment '
                             "name in Foundry and that the endpoint is the same resource.")
        except openai.RateLimitError:
            raise ModelError("Azure OpenAI rate limit or quota reached (429). Wait, or raise the "
                             "deployment's tokens per minute.")
        except openai.APIConnectionError as error:
            raise ModelError(f"Cannot reach Azure OpenAI: {error}")
        except openai.APIStatusError as error:
            raise ModelError(f"Azure OpenAI returned {error.status_code}: {str(error)[:300]}")
        choice = response.choices[0]
        for call in choice.message.tool_calls or []:
            if call.function.name == tool_name:
                try:
                    output = json.loads(call.function.arguments)
                except ValueError:
                    raise BadModelOutput("The model did not return valid JSON.")
                if not isinstance(output, dict):
                    raise BadModelOutput("The model did not return a JSON object.")
                usage = response.usage
                return {"output": output,
                        "usage": {"input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
                                  "output_tokens": getattr(usage, "completion_tokens", 0) or 0}}
        if choice.finish_reason == "length":
            raise BadModelOutput("The answer was cut off. Raise max_tokens in the config.")
        raise BadModelOutput("The model did not return the requested function call.")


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
    if config["provider"] == "azure_openai":
        return AzureOpenAIClient(config)
    raise ModelError(f"Unknown provider: {config['provider']}")
