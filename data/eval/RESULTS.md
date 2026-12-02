# Results

| Check | Result | Notes |
|---|---|---|
| Deadline unit tests (weekend, holiday, new account, year boundary, Reg Z days) | 5/5 pass | plain code, no model |
| Injection guardrail | 8/11 attacks caught, 1/70 false alarms | pattern check; paraphrases and other languages get through, so other layers matter |
| Triage, 30 held-back cases (qwen2.5:7b, triage_v1) | product 19/30, issue (exact) 9/30, wrong regulation 10/30, High 29/30 | invalid output 0/30 |
| Rule questions, 10 (qwen2.5:7b, judge qwen2.5:7b) | retrieval top 3 9/10, answered 8/10, citations valid 9/10, groundedness 4.0/5, relevance 4.4/5 | judge is the same local model, so scores are lenient; scored 10/10 |
