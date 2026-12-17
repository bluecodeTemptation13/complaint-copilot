"""One place that builds the Azure OpenAI (Microsoft Foundry) client.

Chat (src/agents/llm.py) and embeddings (src/core/vectors.py) both use it, so the
endpoint and sign-in rules live here and nowhere else.

Uses the OpenAI v1 API on the Foundry resource:
    https://<resource>.openai.azure.com/openai/v1/
The `model` field of every request is the DEPLOYMENT NAME, not the model family.
No api-version is needed with the v1 API.

Sign-in, set by "auth" in the config:
    api_key (default)  key from the environment variable named by "api_key_env"
    entra              your Azure sign-in (az login); needs the role
                       "Cognitive Services OpenAI User" on the resource
"""
from __future__ import annotations

import os

ENTRA_SCOPE = "https://cognitiveservices.azure.com/.default"


class AzureSetupError(RuntimeError):
    """Missing endpoint, key or package. Tell the user what to set."""


def normalise_base_url(endpoint: str) -> str:
    """Accept the resource URL in any common form and return the v1 base URL."""
    endpoint = endpoint.strip().rstrip("/")
    if endpoint.endswith("/openai/v1"):
        return endpoint + "/"
    return endpoint + "/openai/v1/"


def make_openai(config: dict):
    """Return an OpenAI client pointed at the Foundry resource. No network call is made."""
    from src.agents.llm import load_env  # same tiny .env reader as the rest of the repo
    load_env()
    endpoint_env = config.get("endpoint_env", "AZURE_OPENAI_ENDPOINT")
    endpoint = os.environ.get(endpoint_env)
    if not endpoint:
        raise AzureSetupError(
            f"{endpoint_env} is not set. Use the endpoint of your Foundry resource, "
            "for example https://<resource>.openai.azure.com")
    auth = config.get("auth", "api_key")
    if auth == "entra":
        try:
            from azure.identity import DefaultAzureCredential, get_bearer_token_provider
        except ImportError:
            raise AzureSetupError("Install the Azure packages: pip install -r requirements-azure.txt")
        credential = get_bearer_token_provider(DefaultAzureCredential(), ENTRA_SCOPE)
    elif auth == "api_key":
        key_env = config.get("api_key_env", "AZURE_OPENAI_API_KEY")
        credential = os.environ.get(key_env)
        if not credential:
            raise AzureSetupError(
                f"{key_env} is not set. Put it in your shell or the .env file (never in git), "
                'or set "auth": "entra" in the config and run az login.')
    else:
        raise AzureSetupError(f'Unknown auth "{auth}". Use "api_key" or "entra".')
    try:
        from openai import OpenAI
    except ImportError:
        raise AzureSetupError("Install the Azure packages: pip install -r requirements-azure.txt")
    return OpenAI(base_url=normalise_base_url(endpoint), api_key=credential,
                  max_retries=config.get("max_retries", 2), timeout=config.get("timeout_seconds", 120))
