"""Answer a rule question from retrieved paragraphs, with citations the code checks."""
from __future__ import annotations

from src.agents.llm import BadModelOutput, call_with_retry, load_model_config, load_prompt
from src.core.regulations import lookup_product

REVIEW = "Needs specialist review"
SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "cited_paragraph_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "cited_paragraph_ids"],
}


def answer_rule_question(client, question: str, product: str, search_fn,
                         config: dict | None = None, top: int = 3) -> dict:
    config = config or load_model_config()
    version = config["prompt_versions"].get("rules_qa", "rules_qa_v1")
    match = lookup_product(product)
    base = {"question": question, "decision": REVIEW, "answer": None, "cited_paragraph_ids": [],
            "retrieved_ids": [], "context": "", "problems": [], "prompt_version": version}
    if not match:
        return {**base, "problems": ["product not covered by Reg E or Reg Z lookup"]}
    found = search_fn(question, match["regulation"])[:top]
    ids = [r["paragraph_id"] for r in found]
    context = "\n".join(f"[{r['paragraph_id']}] {r['text']}" for r in found)
    base.update(retrieved_ids=ids, context=context)
    if not found:
        return {**base, "problems": ["no paragraph found"]}
    user = f"Evidence:\n{context}\n\n<question>\n{question}\n</question>"
    try:
        result = call_with_retry(client, load_prompt(version), user, "answer_rule", SCHEMA)
    except BadModelOutput as error:
        return {**base, "problems": [f"model output unreadable: {error}"]}
    out = result["output"]
    cited = [str(c).strip().strip("[]").strip() for c in out.get("cited_paragraph_ids") or []]
    problems = [f"cited paragraph not in evidence: {c}" for c in cited if c not in ids]
    if not out.get("answerable"):
        problems.append("model says the evidence does not answer the question")
    if not cited:
        problems.append("no citation")
    if not (out.get("answer") or "").strip():
        problems.append("empty answer")
    base.update(cited_paragraph_ids=cited, usage=result["usage"])
    if problems:
        return {**base, "answer": out.get("answer"), "problems": problems}
    return {**base, "decision": "Answered", "answer": out["answer"].strip()}
