# Agentic triage for pediatric asthma and type 1 diabetes (research prototype)

BSc thesis code, IIC University of Technology: *Standardized Agentic Workflows for Pediatric Asthma
and Type 1 Diabetes Symptom Triage: Evaluating Deterministic Rule Validation Against Multi-Agent Tool
Use via Model Context Protocol (MCP).*

> **Not a medical device. Not medical advice.** Every threshold in `src/triage/rules.py` is an
> EXAMPLE placeholder. Replace each with the GINA (asthma) or ISPAD (T1D) value and cite edition + page.

## The three systems

All three get the same parent message, the same simulated parent for follow-up questions, the same
question budget (`MAX_QUESTIONS = 4`) and the same clinical knowledge. Only **who reads** and
**who decides** changes.

| System | Reads the message | Asks follow-ups | Decides the level | LLM? |
| --- | --- | --- | --- | --- |
| **A** Rules only (`A_rules`) | keyword / regex extractor | for fields the rules need | rule engine (via MCP) | no |
| **B** LLM only (`B_llm`) | LLM agent | LLM chooses what to ask | the LLM, from the rule text in its prompt | yes |
| **C** Hybrid (`C_hybrid`, ours) | LLM intake agent | for fields the rules need | LLM triage agent **proposes**, rule engine **validates** (MCP) | yes |

C's policy (`--policy`):
- `max` (default): final = the more urgent of rules and LLM. Rules are a **floor**: the LLM can escalate, never downgrade.
- `rules_final`: final = rules; the LLM proposal is only logged. This is an ablation, not a fourth system.

`REF_oracle` is the rule engine on the case's **true** facts. It is a reference ceiling, not a system:
the gap between C and the oracle is extraction error, the gap between the oracle and gold is rule error.

```mermaid
flowchart LR
  P[Parent message] --> I[Intake agent<br/>LLM: text to SymptomRecord]
  I -- missing fields --> Q[Follow-up question] --> I
  I --> T[Triage agent<br/>LLM proposes level]
  I --> M[(MCP server<br/>triage-rules)]
  M -- evaluate_triage --> V{Validator<br/>policy}
  T --> V
  V --> E[Explainer agent<br/>wording only]
  V --> L[(Audit log)]
```

Safety properties (each has a test):
- the rule engine is deterministic (same input, same output);
- a red flag that cannot be checked never yields less than `URGENT_SAME_DAY`;
- in C the LLM can never lower the rules' level;
- if C cannot read the case at all, it fails safe to `URGENT_SAME_DAY`;
- no agent repeats a question; every system respects the question budget.

## Layout

| Path | Role |
| --- | --- |
| `src/triage/schemas.py` | Typed contracts: `SymptomRecord`, `TriageLevel`, `TriageDecision` |
| `src/triage/rules.py` | Rules as data, each with a guideline source; `rules_as_text()` for the LLM prompts |
| `src/triage/engine.py` | Pure rule engine: staged DAG, missing-red-flag safety floor |
| `src/triage/mcp_server.py` | MCP server exposing `required_fields`, `evaluate_triage`, `get_rule` |
| `src/triage/mcp_client.py` | Starts the server over stdio and calls tools |
| `src/triage/keyword_extractor.py` | System A's deterministic reader and answer parser |
| `src/triage/agent.py` | Agents: Intake, Triage (proposer), LLM-only, Explainer |
| `src/triage/systems.py` | Systems A, B, C and the oracle behind one `run(text, parent)` interface |
| `src/triage/parent.py` | Simulated parent (evaluation) and human parent (CLI) |
| `src/triage/questions.py` | Follow-up questions by field; the shared question budget |
| `src/triage/llm.py` | Swappable LLM: Ollama / any OpenAI-compatible API, `FakeLLM` (tests), `DryRunLLM` |
| `eval/run_eval.py`, `eval/report.py`, `eval/metrics.py` | Experiment runner, report, safety metrics and tests |
| `eval/judge.py`, `eval/run_judge.py` | LLM-as-a-judge for explanation quality (approved objective 4), with bias controls and a kappa check against human scores |
| `data/cases_dev.jsonl` | 24 toy development cases (gold = placeholder rules; **relabel before real runs**) |

## Run it (GitHub Codespaces or locally)

```bash
pip install -e ".[dev]"
pytest -q                                   # 58 tests, no model needed

# whole pipeline with no model (wiring check only, results are meaningless)
python eval/run_eval.py --model dry-run --runs 1 && python eval/report.py results/*.csv

# with a local model
curl -fsSL https://ollama.com/install.sh | sh
ollama serve > /tmp/ollama.log 2>&1 &
ollama pull qwen2.5:3b
python -m triage.cli --system c             # try a, b or c interactively
python eval/run_eval.py --runs 3            # all three systems, 3 runs each for B and C
python eval/report.py results/<file>.csv

# a cloud model instead: any OpenAI-compatible endpoint
export LLM_BASE_URL=https://api.example.com/v1 LLM_API_KEY=... TRIAGE_MODEL=<model>
```

Each run saves a CSV (one row per case x system x run) and a JSON file with the model, policy and settings.
The report gives accuracy, under-triage with a bootstrap 95% CI, over-triage, invalid answers,
consistency across runs, questions asked, LLM calls and latency, plus paired McNemar tests and a list
of every under-triaged case.

## Before the real experiments
1. Replace every placeholder threshold in `rules.py` with the guideline value and page reference.
2. Build the test set (Synthea-based and hand-written cases) and label gold levels **independently of the rules**.
3. Freeze the test set, model, prompts and policy; commit a pre-registration file; then run once.

## Learning the code
Read `docs/CODE_TUTORIAL.md`: a file-by-file walkthrough, with every place you need to change marked **CHANGE HERE**.

## AI use
Code was written with AI assistance (Claude) and reviewed and tested by the author. The clinical
rules, case labels, evaluation and thesis text are the author's own. Declared in the thesis AI-use statement.
