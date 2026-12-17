"""Evaluate rule answers: retrieval, citations, groundedness, relevance.

  python -m scripts.eval_rules

Needs the model running (Ollama, or Foundry settings) and: pip install -r requirements-eval.txt
Groundedness and relevance come from the Azure AI Evaluation SDK. The judge is
config/judge.json, or the file named by JUDGE_CONFIG (config/judge.azure.json for a
Foundry deployment). Writes data/eval/rules_results_<model>.json and prints a table.
"""
import json
import os
import re
import sys
from pathlib import Path

from src.agents.llm import load_model_config, make_client
from src.agents.rules_qa import answer_rule_question
from src.core.retrieve import make_search
from src.core.store import load_chunks

sys.stdout.reconfigure(encoding="utf-8")
try:
    from azure.ai.evaluation import GroundednessEvaluator, RelevanceEvaluator
except ImportError:
    raise SystemExit("Install the SDK first: pip install -r requirements-eval.txt")

config = load_model_config()
client = make_client(config)
chunks = load_chunks()
search = make_search(chunks, 5)
spec = json.loads(Path("config/rule_questions.json").read_text(encoding="utf-8"))


def load_judge() -> tuple[dict, str]:
    """Model configuration for the evaluation SDK, and the judge's name for the report."""
    raw = json.loads(Path(os.environ.get("JUDGE_CONFIG", "config/judge.json")).read_text(encoding="utf-8"))
    raw.pop("note", None)
    if raw.get("provider") == "azure_openai":
        from src.agents.llm import load_env
        load_env()
        endpoint, key = os.environ.get(raw.get("endpoint_env", "AZURE_OPENAI_ENDPOINT")), \
            os.environ.get(raw.get("api_key_env", "AZURE_OPENAI_API_KEY"))
        if not endpoint or not key:
            raise SystemExit("Set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY for the judge.")
        # the evaluation SDK takes the resource URL, not the /openai/v1 path
        endpoint = endpoint.rstrip("/").removesuffix("/openai/v1")
        model_config = {"type": "azure_openai", "azure_endpoint": endpoint, "api_key": key,
                        "azure_deployment": raw["azure_deployment"]}
        if raw.get("api_version"):
            model_config["api_version"] = raw["api_version"]
        return model_config, raw["azure_deployment"]
    return {"type": "openai", **raw}, raw["model"]


judge, judge_name = load_judge()
# A reasoning judge (gpt-5 family) rejects max_tokens; the SDK switches to
# max_completion_tokens when is_reasoning_model=True. Set "reasoning_model": false in the
# judge config for a non-reasoning judge.
_raw_judge = json.loads(Path(os.environ.get("JUDGE_CONFIG", "config/judge.json")).read_text(encoding="utf-8"))
reasoning = bool(_raw_judge.get("reasoning_model", _raw_judge.get("provider") == "azure_openai"))
extra = {"is_reasoning_model": True} if reasoning else {}
groundedness, relevance = GroundednessEvaluator(judge, **extra), RelevanceEvaluator(judge, **extra)

if search.last_mode == "keyword":
    print("WARNING: search is in keyword mode (vector search not used). Check the embedding settings (SEARCH_CONFIG) and that the index was "
          "built, or the retrieval numbers will not match the vector results.")

rows = []
modes = set()
for q in spec["questions"]:
    r = answer_rule_question(client, q["question"], q["product"], search, config, spec["top"])
    modes.add(search.last_mode)
    hit = any(e in r["retrieved_ids"] for e in q["expected"])
    cited_ok = bool(r["cited_paragraph_ids"]) and not any("not in evidence" in p for p in r["problems"])
    g = rel = None
    if r["answer"]:
        try:
            g = groundedness(query=q["question"], response=r["answer"], context=r["context"])
            rel = relevance(query=q["question"], response=r["answer"])
        except Exception as error:          # record the failure, keep going
            r["problems"].append(f"judge failed: {type(error).__name__}")
    row = {"id": q["id"], "question": q["question"], "retrieved": r["retrieved_ids"],
           "expected": q["expected"], "retrieval_hit": hit, "decision": r["decision"],
           "citations_valid": cited_ok, "answer": r["answer"],
           "groundedness": (g or {}).get("groundedness"), "relevance": (rel or {}).get("relevance"),
           "problems": r["problems"]}
    rows.append(row)
    print(f"{q['id']} hit={hit!s:<5} {r['decision']:<22} ground={row['groundedness']} rel={row['relevance']}")

def mean(key):
    values = [r[key] for r in rows if isinstance(r[key], (int, float))]
    return round(sum(values) / len(values), 2) if values else None

summary = {"model": client.model, "judge": judge_name, "search_mode": "/".join(sorted(modes)),
           "prompt_version": rows and
           config["prompt_versions"].get("rules_qa", "rules_qa_v1"),
           "retrieval_top3": f"{sum(r['retrieval_hit'] for r in rows)}/{len(rows)}",
           "answered": f"{sum(r['decision'] == 'Answered' for r in rows)}/{len(rows)}",
           "citations_valid": f"{sum(r['citations_valid'] for r in rows)}/{len(rows)}",
           "groundedness_mean_of_5": mean("groundedness"), "relevance_mean_of_5": mean("relevance"),
           "scored": f"{sum(isinstance(r['groundedness'], (int, float)) for r in rows)}/{len(rows)}"}
Path("data/eval").mkdir(parents=True, exist_ok=True)
out_name = "rules_results_" + re.sub(r"[^A-Za-z0-9.-]+", "-", client.model) + ".json"
Path("data/eval", out_name).write_text(
    json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\n" + json.dumps(summary, indent=1))
