"""Create the two agents in Microsoft Foundry Agent Service, and try them.

  python -m scripts.foundry_agents register
  python -m scripts.foundry_agents ask-resolution "1005.11(c)(1)" 2026-03-02
  python -m scripts.foundry_agents ask-triage "complaint text here"

Needs: pip install -r requirements-azure.txt, then `az login`, and these settings
(shell or .env, never committed):
  FOUNDRY_PROJECT_ENDPOINT   https://<resource>.services.ai.azure.com/api/projects/<project>
  FOUNDRY_MODEL_DEPLOYMENT_NAME   optional, default is "model" in config/model.azure.json
  DEADLINE_API_URL           base URL of the deadline Function, ending in /api
                             for example https://<app>.azurewebsites.net/api

What this adds: the Triage and Resolution agents exist in Foundry, and the Resolution agent
calls the deadline tool as an OpenAPI tool, so you can show both in the Foundry portal.
The controlled workflow in src/flow/pipeline.py still runs the full case: code sets risk,
code writes dates and rule sentences, the gate checks the draft. These agents are not a
second path around those checks.
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRIAGE_NAME, RESOLUTION_NAME = "complaint-triage", "complaint-resolution"

TRIAGE_SUFFIX = (
    "\nAnswer with one JSON object and nothing else, with the keys product, issue, confidence "
    "(high or low), amount_usd (number or null) and signals (an object with the six true or "
    "false keys: legal_threat, regulator_mentioned, fraud_or_identity_theft, "
    "unauthorized_transaction, funds_frozen_or_account_closed, repeated_contact_unresolved).")

RESOLUTION_INSTRUCTIONS = """You are the Resolution agent for a bank complaint team.
You are given a rule paragraph ID (for example 1005.11(c)(1)) and the date the bank received the notice.
Rules:
- Call the calculateDeadlines tool with rule_id and notice_date. Add new_account, pos_debit or outside_state only if the user says so.
- Never work out a date yourself. Use only dates the tool returns.
- Report, in plain words: the rule paragraph ID, the due date, how many days were counted and the unit, and which weekends or holidays were skipped.
- If the tool returns an error, say "Needs specialist review" and give the error. Do not guess.
- Do not promise a refund or an outcome."""


def need(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Set {name} first (see the top of scripts/foundry_agents.py).")
    return value


def load_env() -> None:
    from src.agents.llm import load_env as read_env
    read_env()


def project_client():
    try:
        from azure.ai.projects import AIProjectClient
        from azure.identity import DefaultAzureCredential
    except ImportError:
        raise SystemExit("Install the Azure packages: pip install -r requirements-azure.txt")
    return AIProjectClient(endpoint=need("FOUNDRY_PROJECT_ENDPOINT"), credential=DefaultAzureCredential())


def deployment() -> str:
    default = json.loads((ROOT / "config" / "model.azure.json").read_text(encoding="utf-8"))["model"]
    return os.environ.get("FOUNDRY_MODEL_DEPLOYMENT_NAME", default)


def deadline_tool():
    """The OpenAPI tool: the contract in openapi/deadline.json, pointed at the public Function."""
    try:
        import jsonref
        from azure.ai.projects.models import (OpenApiAnonymousAuthDetails, OpenApiFunctionDefinition,
                                              OpenApiTool)
    except ImportError:
        raise SystemExit("Install the Azure packages: pip install -r requirements-azure.txt")
    spec = json.loads((ROOT / "openapi" / "deadline.json").read_text(encoding="utf-8"))
    spec["servers"] = [{"url": need("DEADLINE_API_URL").rstrip("/")}]
    return OpenApiTool(openapi=OpenApiFunctionDefinition(
        name="calculateDeadlines", spec=jsonref.loads(json.dumps(spec)),
        description="Calculate response deadlines for a Reg E or Reg Z paragraph. Plain code, no model.",
        auth=OpenApiAnonymousAuthDetails()))


def register() -> None:
    from azure.ai.projects.models import PromptAgentDefinition
    project, model = project_client(), deployment()
    triage_text = (ROOT / "config" / "prompts" / "triage_v1.txt").read_text(encoding="utf-8").strip()
    triage = project.agents.create_version(
        agent_name=TRIAGE_NAME,
        definition=PromptAgentDefinition(model=model, instructions=triage_text + TRIAGE_SUFFIX))
    resolution = project.agents.create_version(
        agent_name=RESOLUTION_NAME,
        definition=PromptAgentDefinition(model=model, instructions=RESOLUTION_INSTRUCTIONS,
                                         tools=[deadline_tool()]))
    for agent in (triage, resolution):
        print(f"Agent {agent.name}: version {agent.version} (id {agent.id}) on deployment {model}")


def ask(agent_name: str, text: str) -> None:
    project = project_client()
    client = project.get_openai_client()
    response = client.responses.create(
        input=text, extra_body={"agent_reference": {"name": agent_name, "type": "agent_reference"}})
    print(response.output_text)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    load_env()
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("register")
    r = sub.add_parser("ask-resolution")
    r.add_argument("rule_id")
    r.add_argument("notice_date")
    t = sub.add_parser("ask-triage")
    t.add_argument("text")
    args = parser.parse_args()
    if args.command == "register":
        register()
    elif args.command == "ask-resolution":
        ask(RESOLUTION_NAME, f"Rule {args.rule_id}. The bank received the notice on {args.notice_date}.")
    else:
        ask(TRIAGE_NAME, f"<complaint>{args.text}</complaint>")


if __name__ == "__main__":
    main()
