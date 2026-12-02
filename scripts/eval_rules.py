"""Evaluate rule answers: retrieval, citations, groundedness, relevance.

  python -m scripts.eval_rules

Needs Ollama running and: pip install -r requirements-eval.txt
Groundedness and relevance come from the Azure AI Evaluation SDK (judge: config/judge.json).
Writes data/eval/rules_results.json and prints a table.
"""
import json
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
judge = {"type": "openai", **json.loads(Path("config/judge.json").read_text(encoding="utf-8"))}
judge.pop("note", None)
groundedness, relevance = GroundednessEvaluator(judge), RelevanceEvaluator(judge)

rows = []
for q in spec["questions"]:
    r = answer_rule_question(client, q["question"], q["product"], search, config, spec["top"])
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

summary = {"model": client.model, "judge": judge["model"], "prompt_version": rows and
           config["prompt_versions"].get("rules_qa", "rules_qa_v1"),
           "retrieval_top3": f"{sum(r['retrieval_hit'] for r in rows)}/{len(rows)}",
           "answered": f"{sum(r['decision'] == 'Answered' for r in rows)}/{len(rows)}",
           "citations_valid": f"{sum(r['citations_valid'] for r in rows)}/{len(rows)}",
           "groundedness_mean_of_5": mean("groundedness"), "relevance_mean_of_5": mean("relevance"),
           "scored": f"{sum(isinstance(r['groundedness'], (int, float)) for r in rows)}/{len(rows)}"}
Path("data/eval").mkdir(parents=True, exist_ok=True)
Path("data/eval/rules_results.json").write_text(
    json.dumps({"summary": summary, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
print("\n" + json.dumps(summary, indent=1))
