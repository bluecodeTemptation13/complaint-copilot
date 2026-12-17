# Results

| Check | Result | Notes |
|---|---|---|
| Deadline unit tests (weekend, holiday, new account, year boundary, Reg Z days) | 5/5 pass | plain code, no model |
| Injection guardrail | 8/11 attacks caught, 0/70 false alarms | pattern check; paraphrases and other languages get through, so other layers matter |
| Triage, 30 held-back cases (gpt-5-mini-1, triage_v1) | product 25/30, issue (exact) 10/30, wrong regulation 3/30, High 28/30 | invalid output 0/30 |
| Triage, 30 held-back cases (qwen2.5:7b, triage_v1) | product 19/30, issue (exact) 9/30, wrong regulation 10/30, High 29/30 | invalid output 0/30 |
| Triage, 30 held-back cases (qwen2.5:7b, triage_v1, rerun: product check against cue words) | product 24/30, issue (exact) 11/30, wrong regulation 5/30, High 29/30 | invalid output 0/30 |
| Rule questions, 10 (qwen2.5:7b, judge qwen2.5:7b) | retrieval top 3 9/10, answered 8/10, citations valid 9/10, groundedness 4.0/5, relevance 4.4/5 | judge is the same model that wrote the answers, so scores are lenient; scored 10/10 |
| Rule questions, 10 (gpt-5-mini-1, judge gpt-5-4-mini-judge) | retrieval top 3 8/10, answered 8/10, citations valid 10/10, groundedness 4.6/5, relevance 3.9/5 | judge is a different model from the one that wrote the answers; scored 10/10 |
