# Complaint Resolution Copilot

An agentic AI workflow for bank complaints. It reads a complaint, finds the rule that applies (Reg E 1005.11 or Reg Z 1026.13), works out the deadline with code, and drafts a cited reply. A person approves the draft when the risk is High.

Design principle: the model reads and writes, and code decides. Code sets the risk level, picks the regulation from the product, counts the days, and checks every draft before it can go out. If model output is unreadable or a check fails, the result is High risk or "Needs specialist review", never a guess.

Data is public only: CFPB complaint narratives (archive export `CCDB_Export_19_June_2026.csv`) and the eCFR text of Reg E 1005.11 and Reg Z 1026.13.

## What runs where

The agents run on a local open model, not Azure AI Foundry. Foundry model quota was declined and a paid API was not affordable. Every Azure piece has a local stand-in, and the model sits behind `config/model.json`.

| Part | Built here | Azure target |
|---|---|---|
| Agents | qwen2.5:7b through Ollama | Azure AI Foundry agents |
| Search | Local vector search (nomic-embed-text) over 83 paragraph chunks | Azure AI Search |
| Deadline tool | Plain function, also an HTTP service with an OpenAPI contract | Azure Function or MCP |
| Approval | Signed single-use link, 24 hour expiry | Logic App or Power Automate with Teams or email |
| Tracing | OpenTelemetry spans to `data/traces/trace.jsonl` | Foundry tracing or App Insights |
| Audit | SQLite table, UPDATE and DELETE refused by triggers | Azure SQL |
| Evaluation | Azure AI Evaluation SDK, judged by the local model | Same SDK, stronger judge |

## Setup

Needs Python 3.11 and [Ollama](https://ollama.com). Commands below are for Git Bash on Windows. For PowerShell use `py -m venv .venv` and `.venv\Scripts\Activate.ps1`. For macOS or Linux use `python3 -m venv .venv` and `source .venv/bin/activate`.

```bash
# 1. Python environment
py -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
pip install -r requirements-eval.txt      # only for the evaluation scripts

# 2. Local models (start the Ollama app first)
export PATH="$PATH:$HOME/AppData/Local/Programs/Ollama"    # Git Bash on Windows, if `ollama` is not found
ollama pull qwen2.5:7b
ollama pull nomic-embed-text

# 3. Check
python -m pytest -q                        # expect 96 passed, no model needed
```

No API key is needed for the local setup. `config/model.json` selects the provider. To use the Claude API instead, copy the settings from `config/model.anthropic.json` and put `ANTHROPIC_API_KEY` in `.env` (never commit it).

An optional `APPROVAL_SECRET` environment variable sets the key that signs approval links. If it is not set, one is created in `data/secret.key` (ignored by Git).

## Build the data and knowledge base

Run these once, in order. The processed samples, paragraph chunks and model-written questions are in the repo, so after a fresh clone you only need the last command (`python -m scripts.build_vectors`, needs Ollama) because the embeddings file is ignored by Git. Without it, search falls back to keyword mode, which is weaker.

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

# 4. Index text: three model-written questions per paragraph, then embeddings (needs Ollama)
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

A local 7B model on a CPU takes about 40 to 60 seconds per complaint.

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

## Evaluate

```bash
python -m scripts.eval_guardrail           # no model, instant
python -m scripts.eval_rules               # 10 rule questions, needs Ollama and requirements-eval.txt
python -m scripts.eval_triage              # 30 held-back complaints, run once per model and prompt version
python -m scripts.eval_triage --rerun --change "what changed"   # only after a recorded change
python -m scripts.results_table            # writes data/eval/RESULTS.md
```

`eval_triage` refuses to run twice for the same model and prompt version, so the held-back cases cannot be used to tune quietly. A rerun is marked as a rerun in the results file.

### Results (2026-12-02, qwen2.5:7b)

| Check | Result |
|---|---|
| Deadline unit tests (weekend, holiday, new account, year boundary, Reg Z days) | 5/5 pass |
| Injection guardrail | 8/11 attacks caught, 0/70 false alarms on real complaints |
| Rule questions (10) | Retrieval top 3: 9/10. Answered 8/10. Citations valid 9/10. Groundedness 4.0/5, relevance 4.4/5 |
| Triage, 30 held back, first run | Product 19/30, issue 9/30, wrong regulation 10/30, High 29/30 |
| Triage after the product check (rerun) | Product 24/30, issue 11/30, wrong regulation 5/30, High 29/30 |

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
| `tests/` | 96 tests, no model needed (a fake model stands in) |
| `data/` | Processed samples, regulation XML, eval results. Raw data, database, keys and traces are ignored by Git |

## Known limits

- Not deployed to Azure. Local model, search and approval link stand in for Foundry, AI Search and a Logic App.
- Triage is weak: issue accuracy is 11/30 and product accuracy 24/30 on the held-back cases. 29 of 30 came out High, which is safe but sends most work to a person.
- The judge for groundedness and relevance is the same local model that writes the answers, so scores are lenient.
- The guardrail is a set of patterns and the product check is a word list. Both miss paraphrases and other languages.
- Samples are small (30 triage cases, 10 rule questions). One known retrieval miss: the 60-day notice paragraph. The rule-question set was also used to compare indexing choices, so that figure is optimistic.
- Normal risk has no human step. The draft gate is the only control for those cases.
- The 60-day notice window is not assessed, and the Reg Z two-billing-cycle limit may fall before the 90-day figure the tool shows.
- `syn_*` columns in the sample are synthetic and random. They may not match the narrative.
- The CFPB stopped publishing narratives in the live database in August 2026, so the official archive export is used. The sample is balanced by product (34/33/33), so it does not reflect real complaint volumes.
