# Complaint Resolution Copilot

An agentic AI workflow for bank complaints. It reads a complaint, finds the rule that applies (Reg E 1005.11 or Reg Z 1026.13), works out the deadline with code, and drafts a cited reply. A person approves the draft when the risk is High.

Design principle: the model reads and writes, and code decides. Code sets the risk level, picks the regulation from the product, counts the days, and checks every draft before it can go out. If model output is unreadable or a check fails, the result is High risk or "Needs specialist review", never a guess.

Data is public only: CFPB complaint narratives (archive export `CCDB_Export_19_June_2026.csv`) and the eCFR text of Reg E 1005.11 and Reg Z 1026.13.

## What runs where

The model, the embeddings and the evaluation judge run on Microsoft Foundry (Azure OpenAI deployments). The rest is built in code here, with a stand-in for each Azure service that is not deployed. Everything sits behind config files, so a part can be swapped without touching the agents.

| Part | Status | Azure target |
|---|---|---|
| Chat model | Live on Foundry: `gpt-5-mini` deployment (`config/model.azure.json`) | Same |
| Embeddings | Live on Foundry: `text-embedding-3-small` (`config/search.azure.json`) | Same |
| Evaluation | Live: Azure AI Evaluation SDK, judge is a separate Foundry deployment (`config/judge.azure.json`) | Same |
| Search | Vector search in code over 83 paragraph chunks, Azure embeddings | Azure AI Search |
| Agents | One fixed workflow in code. `scripts/foundry_agents.py` can register Triage and Resolution agents in Foundry Agent Service (written, not yet run live) | Foundry Agent Service |
| Deadline tool | Plain function and an HTTP service with an OpenAPI contract. An Azure Function wrapper is in `azure_function/` (not deployed) | Azure Function or MCP |
| Approval | Signed single-use link, 24 hour expiry | Logic App or Power Automate with Teams or email |
| Tracing | OpenTelemetry spans to `data/traces/trace.jsonl`. Application Insights export is coded, not yet run live | Foundry tracing or App Insights |
| Audit | SQLite table, UPDATE and DELETE refused by triggers | Azure SQL |

An offline fallback is kept for anyone without Azure access: the same code runs on a local model through Ollama (`config/model.json`, `config/search.json`, `config/judge.json`). It is not used for the Azure results below.

## Setup

Needs Python 3.11 and a Microsoft Foundry resource with a chat deployment and an embedding deployment. Commands are for Git Bash on Windows. For PowerShell use `py -m venv .venv` and `.venv\Scripts\Activate.ps1`. For macOS or Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

```bash
# 1. Python environment
py -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install -r requirements-azure.txt
pip install -r requirements-eval.txt      # only for the evaluation scripts

# 2. Check
python -m pytest -q                        # expect 124 passed, no model needed

# 3. Point the app at your Foundry resource (a .env file is ignored by Git; never commit keys)
#    AZURE_OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com
#    AZURE_OPENAI_API_KEY=<key>             (or set "auth": "entra" in the configs and run: az login)
#    Set "model" in config/model.azure.json and "embedding_model" in config/search.azure.json
#    to your deployment names, and "azure_deployment" in config/judge.azure.json.

# 4. Build the search index once with Azure embeddings
SEARCH_CONFIG=config/search.azure.json python -m scripts.build_vectors
```

Every command below that calls a model needs these three variables, so export them once per terminal:

```bash
export SEARCH_CONFIG=config/search.azure.json MODEL_CONFIG=config/model.azure.json JUDGE_CONFIG=config/judge.azure.json
```

Without them the defaults use the local Ollama setup (`ollama pull qwen2.5:7b` and `ollama pull nomic-embed-text`). To use the Claude API instead, copy the settings from `config/model.anthropic.json` and put `ANTHROPIC_API_KEY` in `.env`.

An optional `APPROVAL_SECRET` environment variable sets the key that signs approval links. If it is not set, one is created in `data/secret.key` (ignored by Git).

## Build the data and knowledge base

Run these once, in order. The processed samples, paragraph chunks and model-written questions are in the repo, so after a fresh clone you only need the last command (`python -m scripts.build_vectors`, with the variables above exported) because the embeddings file is ignored by Git. Without it, search falls back to keyword mode, which is weaker.

```bash
# 1. Complaint sample: download one export from the CFPB narratives archive
#    https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/
#    put it in data/raw/ (ignored by Git), then:
python -m scripts.prepare_data data/raw/CCDB_Export_19_June_2026.csv
#    -> data/processed/build_70.csv and holdout_30.csv (seed 42)

# 2. Regulation paragraphs from the official eCFR service
python -m scripts.build_kb                 # add --offline to reuse the saved XML

# 3. Allowed product and issue lists (reads the build set only)
python -m scripts.build_taxonomy

# 4. Index text: three model-written questions per paragraph, then embeddings
python -m scripts.build_questions          # resumes if stopped
python -m scripts.enrich_chunks --variant questions
python -m scripts.build_vectors
```

Do not open or tune on `holdout_30.csv`. It is used only by `scripts.eval_triage`.

## Run it

```bash
# Ask the knowledge base a question: returns paragraphs with ID and link
python -m scripts.ask_rule "How long does the bank have to investigate an account error?" --product "Checking or savings account"

# Deadline tool
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02 --new-account

# One complaint through triage and resolution (build set row number)
python -m scripts.run_case 0

# One complaint through the full flow: guardrail, triage, resolution, approval, audit
python -m scripts.run_flow 44
python -m scripts.decide <token> approve --approver "Your Name"
python -m scripts.decide <token> reject --approver "Your Name" --comment "Wrong rule"
python -m scripts.show_audit               # all rows, or add a complaint ID
```

A case makes three model calls and takes about 20 seconds on the Foundry deployment (about 40 to 60 seconds on a local 7B model).

### Deadline tool as an HTTP service (OpenAPI)

```bash
python -m src.api.deadline_api             # http://127.0.0.1:8080, stop with Ctrl+C
curl -s localhost:8080/openapi.json
curl -s -X POST localhost:8080/deadline -H "Content-Type: application/json" \
  -d '{"rule_id":"1005.11(c)(1)","notice_date":"2026-03-02"}'
```

Standard library only. The contract is `openapi/deadline.json`. The service calls the same `calculate_deadlines` function the agent uses in-process. It is not deployed to Azure Functions; that wrapper would be one HTTP trigger calling `handle()`.

### Live demo (one command)

```bash
python -m scripts.demo --high 44           # press Enter between steps
python -m scripts.demo --high 44 --no-pause
```

Steps: rule lookup, deadline tool, injection guardrail (blocked before any model call), a High risk case through approval (reject without a comment is refused, approve works once, a reused link is refused), a Normal risk case that skips approval, and the audit rows. It uses its own database, `data/demo.db`, recreated on each run.

## More Azure pieces (written, not run live)

- Tracing: set `APPLICATIONINSIGHTS_CONNECTION_STRING` and spans also go to Application Insights. Add `COPILOT_TRACE_GENAI=1` for per-call model spans (the Foundry Traces view). The local `trace.jsonl` is always written.
- Deadline tool as an Azure Function: `python -m scripts.package_function`, then deploy `build/function`. The OpenAPI contract is `openapi/deadline.json`.
- Foundry agents: `python -m scripts.foundry_agents register` creates the Triage and Resolution agents in Foundry Agent Service. The Resolution agent calls the deadline Function as an OpenAPI tool. It needs `FOUNDRY_PROJECT_ENDPOINT` and `DEADLINE_API_URL`. The controlled workflow above still runs the full case.

## Evaluate

```bash
python -m scripts.eval_guardrail           # no model, instant
python -m scripts.eval_rules               # 10 rule questions, needs requirements-eval.txt
python -m scripts.eval_triage              # 30 held-back complaints, run once per model and prompt version
python -m scripts.eval_triage --rerun --change "what changed"   # only after a recorded change
python -m scripts.results_table            # writes data/eval/RESULTS.md
```

`eval_triage` refuses to run twice for the same model and prompt version, so the held-back cases cannot be used to tune quietly. A rerun is marked as a rerun in the results file.

### Results

Run on Foundry (`gpt-5-mini`, judge `gpt-5-4-mini-judge`, embeddings `text-embedding-3-small`), December 2026, with the local qwen2.5:7b run from 2026-12-02 for comparison.

| Check | Foundry (gpt-5-mini) | Local (qwen2.5:7b) |
|---|---|---|
| Deadline unit tests | 5/5 pass | 5/5 pass |
| Injection guardrail | 8/11 attacks caught, 0/70 false alarms | same (no model) |
| Rule questions (10), retrieval top 3 | 8/10 | 9/10 |
| Rule questions, answered | 8/10 | 8/10 |
| Rule questions, citations valid | 10/10 | 9/10 |
| Rule questions, groundedness and relevance (out of 5) | 4.6 and 3.9, judged by a different model | 4.0 and 4.4, judged by the same model that wrote the answers (lenient) |
| Triage, 30 held back: product | 25/30 | 19/30 first run, 24/30 after the product check |
| Triage: issue (exact) | 10/30 | 9/30, then 11/30 |
| Triage: wrong regulation | 3/30 | 10/30, then 5/30 |
| Triage: High risk | 28/30 | 29/30 |
| Triage: invalid output | 0/30 | 0/30 |

The Foundry triage run is the first and only run for that model and prompt version. The product check was added after seeing the first local holdout run, so the local rerun figure and the gain over it are optimistic. The rule-question set was also used to compare indexing choices.

The one change made from these results: if the chosen regulation has no cue words in the complaint but the other has some, triage asks the model again with only that regulation's products as choices. It was chosen after seeing the first holdout run, so the rerun figure is optimistic.

## How it works

```
complaint -> guardrail -> triage -> resolution -> branch -> audit row + trace
                |            |          |
                |            |          +-- rule search, deadline tool, template reply, gate
                |            +-- model reports facts, code sets High or Normal risk
                +-- attack-like text is stopped before any model sees it

branch: no draft           -> Specialist review
        High risk + draft  -> Pending approval (person approves or rejects)
        Normal + draft     -> Not required
```

The gate (`src/agents/gate.py`) blocks a draft if a cited paragraph ID is not in the evidence, a date did not come from the deadline tool, or the text has a promise, a placeholder, a mention of provisional credit, or the wrong regulation name.

Deadline assumptions are in the docstring of `src/core/deadline.py`.

## Folder map

| Path | What is in it |
|---|---|
| `src/core/` | Deadline function, regulation parser, search and vectors |
| `src/agents/` | Model clients, triage, resolution, gate, guardrail, rule answers |
| `src/flow/` | Pipeline, approval tokens, audit table, tracing |
| `src/api/` | HTTP service for the deadline tool |
| `config/` | Model, prompts, risk rules, cue words, templates, test sets |
| `openapi/` | OpenAPI contract for the deadline service |
| `scripts/` | Everything you run, listed above |
| `tests/` | 124 tests, no model needed (a fake model stands in) |
| `data/` | Processed samples, regulation XML, eval results. Raw data, database, keys and traces are ignored by Git |

## Known limits

- Only the model, embeddings and judge run on Azure. Search in code, the approval link, the audit table and the tracing file stand in for AI Search, a Logic App, Azure SQL and Foundry tracing. The Azure Function, Foundry agent registration and Application Insights export are written but not run live.
- Triage is weak: issue accuracy is 10/30 and product accuracy 25/30 on the held-back cases. 28 of 30 came out High, which is safe but sends most work to a person.
- The Foundry judge is a different deployment from the one that writes the answers, but it is still an LLM judge on 10 questions. Treat the scores as a signal, not a measurement.
- The guardrail is a set of patterns and the product check is a word list. Both miss paraphrases and other languages.
- Samples are small (30 triage cases, 10 rule questions). One known retrieval miss: the 60-day notice paragraph. The rule-question set was also used to compare indexing choices, so that figure is optimistic.
- Normal risk has no human step. The draft gate is the only control for those cases.
- The 60-day notice window is not assessed, and the Reg Z two-billing-cycle limit may fall before the 90-day figure the tool shows.
- `syn_*` columns in the sample are synthetic and random. They may not match the narrative.
- The CFPB stopped publishing narratives in the live database in August 2026, so the official archive export is used. The sample is balanced by product (34/33/33), so it does not reflect real complaint volumes.
