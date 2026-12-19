# Complaint Resolution Copilot

This project handles bank complaints with a small AI workflow. It reads a complaint, finds the rule that applies (Reg E 1005.11 or Reg Z 1026.13), works out the deadline in code, and writes a reply that cites the rule. If the risk is High, a person has to approve the reply before it goes anywhere.

The idea behind it is simple: the model reads and writes, and code makes the decisions. Code sets the risk level, picks the regulation from the product, counts the days and checks every draft. If the model gives back something unreadable, or a check fails, the case goes to a person as High risk or "Needs specialist review". It never guesses.

The data is all public: CFPB complaint narratives (the archive export `CCDB_Export_19_June_2026.csv`) and the eCFR text of Reg E 1005.11 and Reg Z 1026.13.

## What runs where

The model, the embeddings, the evaluation judge, the deadline Function and the two Foundry agents all run on Azure. A few parts are still stand-ins that I built in code, and the table says which. Every part sits behind a config file, so it can be swapped without touching the agents.

| Part | Status | Azure target |
|---|---|---|
| Chat model | Live on Foundry: `gpt-5-mini` deployment (`config/model.azure.json`) | Same |
| Embeddings | Live on Foundry: `text-embedding-3-small` (`config/search.azure.json`) | Same |
| Evaluation | Live: Azure AI Evaluation SDK. The judge is a separate Foundry deployment (`config/judge.azure.json`) | Same |
| Agents | Two agents registered in Foundry Agent Service: `complaint-triage` and `complaint-resolution`. The full case still runs through the fixed workflow in code | Foundry Agent Service |
| Deadline tool | Live as an Azure Function (`azure_function/`). The Resolution agent calls it as an OpenAPI tool. The same code also runs in-process and as a local HTTP service | Azure Function |
| Tracing | Live: spans go to Application Insights and to `data/traces/trace.jsonl`. Foundry Monitor shows agent runs and token use | Foundry tracing or App Insights |
| Search | Live on Azure AI Search (Free tier): 83 paragraphs and their embeddings in one index, vector query (`config/search.azure_ai.json`). The in-code vector search is kept as the default and as the fallback | Same |
| Approval | Stand-in: a signed single-use link that expires after 24 hours | Logic App or Power Automate with Teams or email |
| Audit | Stand-in: a SQLite table where UPDATE and DELETE are blocked by triggers | Azure SQL |

I also kept an offline fallback for anyone without Azure access. The same code runs on a local model through Ollama (`config/model.json`, `config/search.json`, `config/judge.json`). None of the Azure results below come from it.

## Setup

You need Python 3.11 and a Microsoft Foundry resource with one chat deployment and one embedding deployment. The commands are for Git Bash on Windows. In PowerShell use `py -m venv .venv` and `.venv\Scripts\Activate.ps1`. On macOS or Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

```bash
# 1. Python environment
py -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install -r requirements-azure.txt
pip install -r requirements-eval.txt      # only for the evaluation scripts

# 2. Check that everything is fine
python -m pytest -q                        # expect 135 passed, no model needed

# 3. Point the app at your Foundry resource.
#    Put these in a .env file. Git ignores it, so never commit it.
#    AZURE_OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com
#    AZURE_OPENAI_API_KEY=<key>             (or set "auth": "entra" in the configs and run: az login)
#    APPLICATIONINSIGHTS_CONNECTION_STRING=<optional, for tracing>
#    Then set "model" in config/model.azure.json and "embedding_model" in
#    config/search.azure.json to your deployment names, and "azure_deployment"
#    in config/judge.azure.json.

# 4. Build the search index once, with Azure embeddings
SEARCH_CONFIG=config/search.azure.json python -m scripts.build_vectors
```

To use Azure AI Search instead of the in-code search, create a search service (the Free tier is enough) and put its URL and admin key in `.env` as `AZURE_SEARCH_ENDPOINT` and `AZURE_SEARCH_API_KEY`. Then:

```bash
export SEARCH_CONFIG=config/search.azure_ai.json
python -m scripts.build_azure_search      # creates the index and uploads the 83 paragraphs
```

The question is embedded with the same Foundry deployment and sent to the index as a vector query. Set `"mode": "azure_hybrid"` in that config to add keyword search. If the service cannot be reached, search falls back to keyword mode and `eval_rules` says so.

Any command below that calls a model needs these three variables. Export them once in each new terminal:

```bash
export SEARCH_CONFIG=config/search.azure.json MODEL_CONFIG=config/model.azure.json JUDGE_CONFIG=config/judge.azure.json
```

If you forget, the code quietly uses the local Ollama setup (`ollama pull qwen2.5:7b` and `ollama pull nomic-embed-text`). The first line of the demo prints the model name, so you can see which one you got. To use the Claude API instead, copy the settings from `config/model.anthropic.json` and put `ANTHROPIC_API_KEY` in `.env`.

You can also set `APPROVAL_SECRET` to choose the key that signs approval links. If you don't, one is created in `data/secret.key` (also ignored by Git).

## Build the data and the knowledge base

Run these once, in this order. The processed samples, the paragraph chunks and the model-written questions are already in the repo. So after a fresh clone you only need the last command (`python -m scripts.build_vectors`, with the variables above exported), because the embeddings file is not in Git. Without it, search falls back to keyword mode, which is weaker.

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
python -m scripts.build_questions          # picks up where it stopped if interrupted
python -m scripts.enrich_chunks --variant questions
python -m scripts.build_vectors
```

Please don't open or tune on `holdout_30.csv`. Only `scripts.eval_triage` should touch it.

## Run it

```bash
# Ask the knowledge base a question. You get paragraphs with their ID and link.
python -m scripts.ask_rule "How long does the bank have to investigate an account error?" --product "Checking or savings account"

# Deadline tool
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02
python -m scripts.show_deadline "1005.11(c)(1)" 2026-03-02 --new-account

# One complaint through triage and resolution (a row number from the build set)
python -m scripts.run_case 0

# One complaint through the whole flow: guardrail, triage, resolution, approval, audit
python -m scripts.run_flow 44
python -m scripts.decide <token> approve --approver "Your Name"
python -m scripts.decide <token> reject --approver "Your Name" --comment "Wrong rule"
python -m scripts.show_audit               # all rows, or add a complaint ID
```

One case makes three model calls and takes about 20 seconds on the Foundry deployment. On a local 7B model it takes 40 to 60 seconds.

### The deadline tool as an HTTP service

```bash
python -m src.api.deadline_api             # http://127.0.0.1:8080, stop with Ctrl+C
curl -s localhost:8080/openapi.json
curl -s -X POST localhost:8080/deadline -H "Content-Type: application/json" \
  -d '{"rule_id":"1005.11(c)(1)","notice_date":"2026-03-02"}'
```

This uses only the standard library. The contract is in `openapi/deadline.json`. The service calls the same `calculate_deadlines` function that the workflow calls in-process.

### The live demo (one command)

```bash
python -m scripts.demo --high 44           # press Enter between steps
python -m scripts.demo --high 44 --no-pause
```

The steps are:

1. A rule lookup.
2. The deadline tool.
3. The injection guardrail, which blocks the text before any model sees it.
4. A High risk case through approval. Rejecting without a comment is refused, approving works once, and using the same link again is refused.
5. A Normal risk case, which skips approval.
6. The audit rows.

The demo uses its own database, `data/demo.db`, and recreates it on every run.

## The Azure pieces

### Deadline tool as an Azure Function

`azure_function/` holds one HTTP trigger with two routes: `GET /api/health` and `POST /api/deadline`. To deploy it:

```bash
python -m scripts.package_function         # builds build/function
```

Zip that folder and deploy it to a Function App (Python 3.11, Functions v4) with `az functionapp deployment source config-zip --build-remote true`. The routes need the `/api` prefix. Check it with:

```bash
curl https://<your-app>.azurewebsites.net/api/health
curl -X POST https://<your-app>.azurewebsites.net/api/deadline -H "Content-Type: application/json" \
  -d '{"rule_id":"1005.11(c)(1)","notice_date":"2026-03-02"}'
```

The second call should give a due date of 2026-03-16, the same as the local function.

### Foundry agents

```bash
export FOUNDRY_PROJECT_ENDPOINT="https://<resource>.services.ai.azure.com/api/projects/<project>"
export DEADLINE_API_URL="https://<your-app>.azurewebsites.net/api"
python -m scripts.foundry_agents register
python -m scripts.foundry_agents ask-resolution "1005.11(c)(1)" 2026-03-02
python -m scripts.foundry_agents ask-triage "Someone took 500 dollars from my account and I did not make this transaction."
```

`register` creates the Triage and Resolution agents in Foundry Agent Service. The Resolution agent calls the deployed Function as an OpenAPI tool. You sign in with `az login` or run it in Azure Cloud Shell, and your user needs the Azure AI User role on the project. These agents are registered and tested with single calls. The full case still goes through the fixed workflow above, so the checks and the audit trail stay in code. Connect Application Insights to the project before you run the agents, otherwise Foundry will not show their traces.

### Tracing

Put `APPLICATIONINSIGHTS_CONNECTION_STRING` in `.env` and every run also sends its spans to Application Insights. Set `COPILOT_TRACE_GENAI=1` to get one span per model call, with the model name and token counts. The local `data/traces/trace.jsonl` is always written either way.

```bash
export COPILOT_TRACE_GENAI=1
python -m scripts.demo --high 44 --no-pause
```

Give it a few minutes, then open the Application Insights Logs and run:

```
union requests, dependencies, traces
| where timestamp > ago(3h)
| summarize count() by itemType, name
| order by count_ desc
```

You should see spans named `complaint`, `guardrail`, `triage`, `resolution` and `record`, plus `chat gpt-5-mini-1` and `embeddings text-embedding-3-small`. Foundry's Traces page lists the two agent runs (`complaint-triage` and `complaint-resolution`) with duration, tokens and cost. Opening one shows the agent call, the model call and the deadline tool call. Foundry only records agent runs after the project is connected to Application Insights (Manage, Project details, Connections), so connect it first, then run the agents. The demo's pipeline spans are in the Application Insights Logs.

If the demo prints `GenAI spans skipped`, the tracing helper package is the wrong version. `requirements-azure.txt` pins `opentelemetry-util-genai==1.0b0` to avoid that.

## Evaluate

```bash
python -m scripts.eval_guardrail           # no model, instant
python -m scripts.eval_rules               # 10 rule questions, needs requirements-eval.txt
python -m scripts.eval_triage              # 30 held-back complaints, run once per model and prompt version
python -m scripts.eval_triage --rerun --change "what changed"   # only after a recorded change
python -m scripts.results_table            # writes data/eval/RESULTS.md
```

`eval_triage` refuses to run twice for the same model and prompt version, so nobody can quietly tune on the held-back cases. A rerun is marked as a rerun in the results file.

### Results

These runs are on Foundry (`gpt-5-mini`, judge `gpt-5-4-mini-judge`, embeddings `text-embedding-3-small`), December 2026. The local qwen2.5:7b run from 2026-12-02 is next to them for comparison.

| Check | Foundry (gpt-5-mini) | Local (qwen2.5:7b) |
|---|---|---|
| Deadline unit tests | 5/5 pass | 5/5 pass |
| Injection guardrail | 8/11 attacks caught, 0/70 false alarms | same (no model) |
| Rule questions (10), retrieval top 3 | 8/10 | 9/10 |
| Rule questions, answered | 8/10 | 8/10 |
| Rule questions, citations valid | 10/10 | 9/10 |
| Rule questions, groundedness and relevance (out of 5) | 4.7 and 3.9, judged by a different model | 4.0 and 4.4, judged by the same model that wrote the answers (lenient) |
| Triage, 30 held back: product | 25/30 | 19/30 first run, 24/30 after the product check |
| Triage: issue (exact) | 10/30 | 9/30, then 11/30 |
| Triage: wrong regulation | 3/30 | 10/30, then 5/30 |
| Triage: High risk | 28/30 | 29/30 |
| Triage: invalid output | 0/30 | 0/30 |

The Foundry triage run is the first and only run for that model and prompt version. I added the product check after seeing the first local run on the held-back cases, so the local rerun numbers, and the gain over the first run, look better than they really are. I also used the rule-question set to compare indexing choices.

The one change I made based on these results: if the chosen regulation has no cue words in the complaint but the other regulation has some, triage asks the model again with only that regulation's products as choices.

## How it works

```
complaint -> guardrail -> triage -> resolution -> branch -> audit row + trace
                |            |          |
                |            |          +-- rule search, deadline tool, template reply, gate
                |            +-- model reports facts, code sets High or Normal risk
                +-- attack-like text is stopped before any model sees it

branch: no draft           -> Specialist review
        High risk + draft  -> Pending approval (a person approves or rejects)
        Normal + draft     -> Not required
```

The gate (`src/agents/gate.py`) blocks a draft if any of these is true: a cited paragraph ID is not in the evidence, a date did not come from the deadline tool, or the text contains a promise, a placeholder, a mention of provisional credit, or the wrong regulation name.

The deadline assumptions are written in the docstring of `src/core/deadline.py`.

## Folder map

| Path | What is in it |
|---|---|
| `src/core/` | Deadline function, regulation parser, search and vectors |
| `src/agents/` | Model clients, triage, resolution, gate, guardrail, rule answers |
| `src/flow/` | Pipeline, approval tokens, audit table, tracing |
| `src/api/` | HTTP service for the deadline tool |
| `azure_function/` | The Azure Function version of the deadline tool |
| `config/` | Model, prompts, risk rules, cue words, templates, test sets |
| `openapi/` | OpenAPI contract for the deadline tool |
| `scripts/` | Everything you run, as listed above |
| `tests/` | 135 tests, no model needed (a fake model stands in) |
| `data/` | Processed samples, regulation XML, eval results. Raw data, the database, keys and traces are ignored by Git |

## Known limits

- Approval and audit are stand-ins for a Logic App and Azure SQL. Search runs on Azure AI Search (Free tier, one index of 83 paragraphs). The two Foundry agents are registered and tested one call at a time, but the full case runs through the fixed workflow in code, not through the agents.
- Triage is weak. Issue accuracy is 10/30 and product accuracy is 25/30 on the held-back cases. 28 of the 30 came out High. That is safe, but it sends most of the work to a person.
- The Foundry judge is a different deployment from the model that writes the answers. It is still an LLM judge on only 10 questions, so treat the scores as a signal, not a measurement.
- The guardrail is a set of patterns and the product check is a word list. Both miss paraphrases and other languages.
- The samples are small (30 triage cases, 10 rule questions). One known retrieval miss is the 60-day notice paragraph.
- Normal risk has no human step. The draft gate is the only control for those cases.
- The 60-day notice window is not assessed. The Reg Z two-billing-cycle limit may also fall before the 90-day figure the tool shows.
- The `syn_*` columns in the sample are synthetic and random, so they may not match the narrative.
- The CFPB stopped publishing narratives in the live database in August 2026, so I used the official archive export. The sample is balanced by product (34/33/33), so it does not reflect real complaint volumes.
