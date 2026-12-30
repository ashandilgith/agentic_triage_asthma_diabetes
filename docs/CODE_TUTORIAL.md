# Code Tutorial: The Agentic Triage Systems

*Repository: github.com/ashandilgith/agentic_triage_asthma_diabetes · commit 80fe96c · December 2026*

This tutorial walks through every file in the repository, in the order that makes it easiest to learn. Each section explains what the file is for, shows the important code, and explains why it is written that way. Where you **must or may change something**, you will see a box marked **CHANGE HERE**. All of them are collected in one checklist in Section 15.

Work through it with the code open beside you in your Codespace. The best way to learn it is to run each example yourself, break something on purpose, and watch a test fail.

> **Research prototype, not a medical device.** Every clinical threshold in the code is a placeholder until you replace it from GINA and ISPAD.

---

## 1. The big picture

A parent types a message such as *"My 9 year old has type 1 diabetes, she's been vomiting since lunch and ketones are 2.1."* Each of the three systems must answer with one of four urgency levels:

| Level | Meaning |
| --- | --- |
| `EMERGENCY_NOW` | Call emergency services or go to the emergency department now |
| `URGENT_SAME_DAY` | See a doctor today |
| `GP_48H` | See the GP within 48 hours |
| `HOME_CARE` | Care at home, seek help if worse |

The thesis compares three ways of getting there:

| System | Reads the message with | Decides with |
| --- | --- | --- |
| **A**: rules only | keyword patterns (no AI) | the rule engine |
| **B**: LLM only | an LLM | the LLM |
| **C**: hybrid (yours) | an LLM | the LLM proposes, the rule engine checks; the rules are a floor |

Everything else in the code exists to make that comparison **fair** (same information, same question budget, same clinical knowledge) and **measurable** (every run logged, every metric computed the same way).

### The files, in the order you should read them

```text
src/triage/
                        Section
  schemas.py            3   the data shapes everything shares
  rules.py              4   the clinical rules (you will edit this most)
  engine.py             4   applies the rules
  mcp_server.py         5   puts the engine behind MCP tools
  mcp_client.py         5   calls those tools
  questions.py          6   follow-up questions and the question budget
  parent.py             6   who answers the questions
  keyword_extractor.py  7   System A's reader
  llm.py                8   talking to a language model (API key goes here)
  agent.py              9   the LLM agents
  systems.py            10  Systems A, B and C behind one interface
  cli.py, audit.py      11  try it yourself
eval/
  run_eval.py           12  runs the experiment
  metrics.py, report.py 12  computes the results
tests/                  13  proves the safety properties
data/cases_dev.jsonl    14  practice cases
```

---

## 2. Setting up

**Step 1.** On GitHub, open the repository, click **Code → Codespaces → Create codespace on main**.

**Step 2.** The file `.devcontainer/devcontainer.json` tells GitHub what to build: Python 3.12, 4 CPU cores and 16 GB of memory, then it runs `pip install -e '.[dev]'` for you.

**Step 3.** When the terminal is ready, run:

```bash
pytest -q
```

You should see `58 passed`. No language model is needed for the tests.

**Step 4.** Run the whole experiment without a model (a "dry run", which only checks the wiring):

```bash
python eval/run_eval.py --model dry-run --runs 1
python eval/report.py results/*.csv
```

> **CHANGE HERE (maybe): `.devcontainer/devcontainer.json`, `hostRequirements`.** Four cores and 16 GB lets a small local model run. Larger machines use your free Codespaces hours faster. If you use a cloud API instead of a local model, you can drop to 2 cores and 8 GB.

**`pyproject.toml`** lists the packages: `mcp` (the Model Context Protocol library), `pydantic` (typed data), `openai` (the client library, which also talks to Ollama), and `scipy` (statistics). `pip install -e .` installs the project in "editable" mode, so your edits take effect without reinstalling.

---

## 3. `schemas.py`: the shared data shapes

Every part of the system passes the same few objects around. Defining them once, with types, means a mistake (a string where a number should be) is caught immediately instead of silently producing a wrong triage.

```python
class TriageLevel(IntEnum):
    """Ordered so that a higher number = more urgent. max() picks the most urgent."""
    HOME_CARE = 0
    GP_48H = 1
    URGENT_SAME_DAY = 2
    EMERGENCY_NOW = 3
```

`IntEnum` gives each level a number. That one decision makes the safety logic simple: the most urgent of several levels is just `max(...)`, and "under-triage" is just `predicted < gold`.

> **Watch out: a lesson from building this.** `HOME_CARE` is `0`, and in Python `0` counts as *false*. So `if level:` is false for `HOME_CARE`. While building the systems, exactly this bug made home-care cases look like "no answer". Always write `if level is not None:`. You will find that pattern throughout the code.

```python
class SymptomRecord(BaseModel):
    condition: Condition                      # "asthma" or "t1d", required
    age_years: float | None = Field(None, ge=0, le=18)
    can_speak_full_sentences: bool | None = None
    using_accessory_muscles: bool | None = None
    reliever_doses_last_4h: int | None = Field(None, ge=0, le=50)
    spo2_percent: int | None = Field(None, ge=50, le=100)
    blood_glucose_mmol: float | None = Field(None, ge=0, le=50)
    ketones_mmol: float | None = Field(None, ge=0, le=10)
    vomiting: bool | None = None
    drowsy_or_confused: bool | None = None
```

This is the **contract** between reading and deciding. Three ideas to notice:

- **`None` means "not known".** It never means "no". `vomiting=False` means the parent said no; `vomiting=None` means nobody asked. The engine treats these very differently (Section 4).
- **`Field(ge=..., le=...)`** sets allowed ranges. An oxygen saturation of 900 is rejected rather than triaged.
- **`SymptomRecord.model_json_schema()`** turns this class into a JSON schema. The intake agent puts that schema in its prompt, so the LLM is told exactly what shape to return (Section 9).

`RuleHit` records one rule that fired (its ID, level, reason and guideline source). `TriageDecision` is the engine's full answer: the level, every rule that fired, which fields were missing, whether it escalated because of missing data, and the rules version.

> **CHANGE HERE (if your rules need it): `SymptomRecord`.** If a GINA or ISPAD rule needs a fact that isn't here (for example, peak flow as a percentage of personal best, or "reliever not helping"), add a field here, with a sensible range. Then add a follow-up question for it in `questions.py` (Section 6).

---

## 4. `rules.py` and `engine.py`: the deterministic core

### `rules.py`: rules as data

```python
@dataclass(frozen=True)
class Rule:
    id: str                         # e.g. "A-RF-01"
    stage: str                      # "red_flags" or "condition_checks"
    condition: str                  # "asthma" | "t1d" | "any"
    level: L                        # the level this rule sets
    reason: str                     # plain-language reason
    source: str                     # guideline edition + page
    needs: tuple[str, ...]          # fields the rule must have
    test: Callable[[SymptomRecord], bool]
```

Each rule is a **row of data**, not an `if` statement buried in a function. That matters for the thesis: you can print the rule table into an appendix, count rules, trace each one to a guideline page, and test each one separately.

Here is one rule:

```python
Rule("D-RF-02", "red_flags", "t1d", L.EMERGENCY_NOW,
     "Vomiting with raised ketones", "ISPAD 2022, ch.<?>",
     ("vomiting", "ketones_mmol"),
     lambda r: r.vomiting is True and r.ketones_mmol >= EX_KETONES_HIGH),
```

Read it as: *"For type 1 diabetes, as a red flag, if the child is vomiting AND ketones are at or above the threshold, the level is at least EMERGENCY_NOW. It needs both the vomiting and ketone fields to be known."* The `lambda` is a tiny unnamed function that takes the record `r` and returns true or false.

> **CHANGE HERE (essential): the placeholder thresholds and sources.**
>
> ```python
> RULES_VERSION = "0.1.0-example"
> EX_SPO2_EMERGENCY = 92
> EX_RELIEVER_DOSES_URGENT = 3
> EX_GLUCOSE_LOW = 4.0
> EX_GLUCOSE_HIGH = 14.0
> EX_KETONES_HIGH = 1.5
> ```
>
> Every number here is an example. For each one:
> 1. find the value in GINA (asthma) or ISPAD (type 1 diabetes);
> 2. replace the number, and rename it without the `EX_` prefix;
> 3. replace `<edition>` and `<?>` in every rule's `source` with the real edition and page or chapter;
> 4. change `RULES_VERSION` (e.g. `"1.0.0"`), so every result file records which rule set produced it.
>
> This is your core contribution, so do it yourself rather than with AI. Keep a table in Chapter 3 with three columns: rule ID, guideline statement, page.

**How to add a rule.** Add a new `Rule(...)` to the `RULES` list with a new ID, then write a test for it (Section 13). The engine, the MCP server and both LLM prompts pick it up automatically, because they all read `RULES`.

**`rules_as_text()`** turns the same rules into plain text for the LLM prompts. This keeps the comparison fair: System B and C's triage agent are given *exactly the knowledge* the rule engine uses. Only how it's applied differs.

### `engine.py`: applying the rules

```python
STAGES = {"red_flags": set(), "condition_checks": {"red_flags"}}
STAGE_ORDER = list(TopologicalSorter(STAGES).static_order())
MISSING_RED_FLAG_FLOOR = TriageLevel.URGENT_SAME_DAY
```

The rules run in **stages**. `STAGES` is a small graph: `condition_checks` depends on `red_flags`, so red flags always run first. `TopologicalSorter` works out a valid order from the dependencies. With two stages it is simple, but it means you can add a third stage later (say, `age_adjustments`) just by declaring what it depends on.

The heart of the engine is `evaluate()` (lines 27 to 52). Step by step:

1. **For each stage, for each rule of the child's condition:** if any field the rule needs is `None`, note it as missing and skip the rule. If the missing rule was a **red flag**, set `red_flag_unchecked`.
2. **Otherwise run the rule's test.** If true, record a `RuleHit`.
3. **Short-circuit:** if any hit is already `EMERGENCY_NOW`, stop. Nothing can be more urgent.
4. **The level is the maximum of all hits**, or `HOME_CARE` if none fired.
5. **The safety floor:** if a red flag *could not be checked* and the level is below `URGENT_SAME_DAY`, raise it to `URGENT_SAME_DAY` and set `escalated_for_missing`.

Step 5 is a key safety idea for your discussion chapter. Missing information is treated as risk, not as reassurance. A system that sends a child home because nobody asked whether she was drowsy is unsafe.

The engine has **no randomness, no network and no files**: the same record always gives the same decision. `test_deterministic` in `tests/test_engine.py` proves it by running one record 20 times.

> **CHANGE HERE (a decision to justify): `MISSING_RED_FLAG_FLOOR`.** `URGENT_SAME_DAY` is a cautious choice. Write one sentence in Chapter 3 explaining why it was chosen.

---

## 5. MCP: putting the engine behind tools

### What MCP is, in one paragraph

The **Model Context Protocol** is an open standard for connecting AI applications to tools. A **server** offers named tools with typed inputs and outputs. A **client** (here, your agents) discovers and calls them. Because it is a standard, the same rule server could be used by a different agent framework, or by an AI assistant, without changing it. In your thesis, MCP is the boundary between the probabilistic part (LLMs) and the deterministic part (rules).

### `mcp_server.py`

```python
server = MCPServer("triage-rules", version=RULES_VERSION,
                   instructions="Deterministic pediatric triage rules. "
                                "The triage level returned here is final.")

@server.tool()
def evaluate_triage(record: SymptomRecord) -> TriageDecision:
    """Apply the guideline rules to a structured symptom record and return the decision."""
    return evaluate(record)
```

The `@server.tool()` decorator turns an ordinary Python function into an MCP tool. The library reads the type hints (`SymptomRecord` in, `TriageDecision` out) to build the tool's input and output schemas, and the docstring becomes its description. Three tools are offered:

| Tool | What it does | Who uses it |
| --- | --- | --- |
| `required_fields(condition)` | lists the fields the rules need | A and C, to decide what to ask |
| `evaluate_triage(record)` | runs the engine | A and C |
| `get_rule(rule_id)` | returns one rule and its source | explanations and audits |

Try the visual inspector, which lists the tools and lets you call them by hand:

```bash
mcp dev src/triage/mcp_server.py
```

### `mcp_client.py`

```python
@asynccontextmanager
async def rules_session():
    params = StdioServerParameters(command=sys.executable, args=["-m", "triage.mcp_server"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
```

This starts the rule server as a **separate process** and talks to it over standard input and output ("stdio" transport). You use it with `async with rules_session() as session:`. When the block ends, the server shuts down.

**Why `async`?** MCP is asynchronous: calling a tool means sending a message and waiting for a reply. `async`/`await` lets Python wait without blocking. You will see `async def` and `await` wherever a function calls a tool. You run an async function from normal code with `asyncio.run(...)`.

`call_tool()` calls a tool and unwraps the result: a tool that returns a plain list comes back wrapped as `{"result": [...]}`, so the helper takes it out.

---

## 6. `questions.py` and `parent.py`: follow-ups made fair

```python
QUESTIONS = {
    "condition": "Does your child have asthma or type 1 diabetes?",
    "spo2_percent": "If you have a pulse oximeter, what is the oxygen reading (%)?",
    ...
}
MAX_QUESTIONS = 4
```

Every system asks questions **by field name** (for example `"spo2_percent"`), not in free text. This is a deliberate design decision for the evaluation. In an experiment, nobody is there to answer the questions, so a **simulated parent** answers from the test case's true facts:

```python
class SimulatedParent:
    def answer(self, field: str) -> str:
        self.asked.append(field)
        value = self.facts.get(field)
        if value is None:
            return "I don't know."
        if isinstance(value, bool):
            return "Yes." if value else "No."
        return f"{value}."
```

Because every system asks by field and gets the same answers, the comparison is fair: no system is better simply because it was told more. `asked` records every question, so you can report how many each system needed. `HumanParent` does the same for the command-line demo, but asks you.

> **CHANGE HERE (a decision to justify): `MAX_QUESTIONS = 4`.** It is one budget shared by all three systems: a controlled variable. You could run an extra experiment with 2 and with 6 to see how much each system depends on asking.

> **For your limitations section:** the simulated parent always answers clearly and truthfully. Real parents are vaguer, which is why your hand-written cases matter.

---

## 7. `keyword_extractor.py`: how System A reads

System A has no AI, so it reads the message with **regular expressions** (patterns that match text). This is the classic symbolic approach, and its weaknesses are part of your results.

### Detecting the condition

```python
T1D_WORDS = r"\b(type ?1|t1d|diabet\w*|insulin|glucose|blood sugar|sugars?|ketones?|bg)\b"
ASTHMA_WORDS = r"\b(asthma\w*|inhaler|wheez\w*|puffer|salbutamol|ventolin|reliever)\b"
```

`\b` means a word boundary, `\w*` means "any further letters" (so `diabet\w*` matches *diabetes* and *diabetic*), and `?` makes the previous character optional (`type ?1` matches *type1* and *type 1*). If both kinds of word appear, the one mentioned first wins.

### Yes/no facts: negation first

```python
"vomiting": (r"\b(not vomiting|no vomiting|isn'?t vomiting|hasn'?t (been )?vomit\w*|not (been )?sick)\b",
             r"\b(vomit\w*|threw up|throwing up|thrown up|being sick)\b"),
```

Each yes/no field has a pattern meaning **false** and one meaning **true**, and the false pattern is checked **first**. Otherwise *"isn't vomiting"* would match *vomit* and be read as vomiting. Development case dev-022 is there specifically to test this.

### Numbers

```python
if m := re.search(r"\bketones?\D{0,10}?(\d+(?:\.\d+)?)", t):
    out["ketones_mmol"] = float(m.group(1))
```

Read it as: the word *ketone(s)*, then up to 10 non-digit characters (`\D{0,10}?`), then a number with an optional decimal part. The brackets `( )` capture the number, and `m.group(1)` retrieves it. `:=` (the "walrus" operator) assigns and tests in one step. Glucose ranges like *"18-19"* are averaged.

### Reading follow-up answers

`parse_answer(field, answer)` reads one short answer for one known field: *"Yes."* becomes `True`, *"three"* becomes `3`, and *"I don't know."* becomes `None`.

> **Exercise:** make *"3 goes on his puffer"* readable by adding `goes` to the reliever pattern (next to `puffs?|doses?`), then add that sentence to `tests/test_extractor.py`. Make the test fail first, then pass.

> **For your thesis:** try a few realistic messages that System A misreads (slang, spelling mistakes, times like "since 4pm"). Those errors explain System A's results, and they are the main argument for using an LLM to read.

---

## 8. `llm.py`: talking to a language model (API key goes here)

```python
class LLM(Protocol):
    name: str
    n_calls: int
    n_tokens: int
    def chat(self, messages: list[dict], json_mode: bool = False) -> str: ...
```

A `Protocol` describes what an LLM object must provide, without saying how. Everything else in the code depends only on this, so you can swap the model without touching the agents. There are three implementations.

**1. `OpenAICompatibleLLM`, the real one**

```python
self.name = model or os.getenv("TRIAGE_MODEL", "qwen2.5:3b")
self.client = OpenAI(base_url=base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
                     api_key=api_key or os.getenv("LLM_API_KEY", "ollama"))
```

Many model providers, and Ollama on your own machine, accept the same "OpenAI-compatible" request format, so one class covers them all. The settings come from **environment variables**, with defaults for a local Ollama model. `temperature=0.0` and a fixed `seed` make the outputs as repeatable as the model allows. `json_mode=True` asks the model to reply with valid JSON. Every call adds to `n_calls` and `n_tokens`, which the evaluation reports as cost.

> **CHANGE HERE (essential): choosing a model and adding an API key.** You never edit the code for this; you set three environment variables.
>
> **Option 1: local model with Ollama (free, no key).** In the Codespace terminal:
> ```bash
> curl -fsSL https://ollama.com/install.sh | sh
> ollama serve > /tmp/ollama.log 2>&1 &
> ollama pull qwen2.5:3b
> ```
> The defaults already point at Ollama, so nothing else is needed. To try a different local model: `export TRIAGE_MODEL=llama3.2:3b` (after `ollama pull llama3.2:3b`).
>
> **Option 2: a cloud model through an OpenAI-compatible API.**
> ```bash
> export LLM_BASE_URL=<the provider's OpenAI-compatible URL, ending in /v1>
> export LLM_API_KEY=<your key>
> export TRIAGE_MODEL=<the provider's exact model name>
> ```
> Check the provider's documentation for its compatible URL and whether it supports JSON mode and `seed`.
>
> **Keep the key secret.** Never write it in a file you commit. In a Codespace, the safest place is a **Codespaces secret**: on GitHub go to *Settings → Codespaces → Secrets → New secret*, name it `LLM_API_KEY`, and give it access to this repository. It then appears automatically as an environment variable in every new Codespace. (`.env` is already in `.gitignore`, but the code doesn't read `.env` files; use `export` or a secret.)
>
> **Record the model.** Write the exact model name and version in Chapter 3. `run_eval.py` also saves it in each result's `.json` file.

**2. `FakeLLM`** returns scripted replies in order. Tests use it so they run in seconds, need no model, and always behave the same.

**3. `DryRunLLM`** has no model at all: it fakes plausible JSON (it even uses the keyword extractor to "read"). Use `--model dry-run` to check the whole pipeline works before spending time or money on real runs. Its results mean nothing.

---

## 9. `agent.py`: the LLM agents

Each agent is one prompt with one job. Splitting jobs makes each prompt short, testable and easier for small models. This is what "multi-agent" means in your title.

### Small helpers

`_json(raw)` finds the first `{...}` in the model's reply and parses it. Small models often wrap JSON in extra text or code fences, so this is more forgiving than a plain `json.loads`. `_level(name)` turns `"emergency_now"` into `TriageLevel.EMERGENCY_NOW`, returning `None` if the name isn't valid.

`ACTION` holds the fixed advice wording for each level. The final message to a parent always **starts** with this text, chosen by the final level, so an LLM can never word an emergency as something softer.

### `IntakeAgent` (System C): reading and asking

```python
def extract(self, text: str) -> SymptomRecord:
    schema = json.dumps(SymptomRecord.model_json_schema())
    ...
    for _ in range(self.max_retries + 1):
        raw = self.llm.chat(messages, json_mode=True)
        try:
            return SymptomRecord.model_validate_json(raw)
        except ValidationError as e:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"That JSON was invalid: {e.errors(...)}. "
                                                     "Return corrected JSON only."}]
    raise ExtractionError("LLM did not return a valid SymptomRecord")
```

This is the **validate and retry** pattern. The model's JSON is checked against `SymptomRecord`. If it fails (wrong type, out of range, missing condition), the exact error is sent back and the model gets another try, up to two retries. The prompt says *"Use null for anything not clearly stated. Never guess."*, because a guessed value hides a missing red flag from the engine.

`run()` then loops: ask the MCP server which fields the rules need, find the first one still missing **that hasn't been asked yet** (so it never repeats a question), ask the parent, append *Q: ... A: ...* to the conversation, and extract again. It stops when nothing is missing or the budget runs out.

### `TriageAgent` (System C): proposing a level

Given the conversation, the extracted facts and the rule text, it returns `{"level": ..., "reason": ...}`. In System C this is only a **proposal**. The rules have the final say (Section 10).

### `LLMOnlyAgent` (System B): asking and deciding alone

System B's agent has one "tool", `ask_parent(field)`, expressed as a simple JSON protocol rather than a provider's built-in tool-calling. That way it works with any chat model, including small local ones. Each turn it must reply with either:

```json
{"action": "ask", "field": "spo2_percent"}
{"action": "final", "level": "URGENT_SAME_DAY", "reason": "..."}
```

The loop answers each valid question, refuses questions over the budget ("No more questions allowed..."), and gives the model up to three chances to produce a valid answer. After that it returns `None`, which the report counts as an **invalid** answer. Invalid answers are a real finding about LLM-only triage, so they are counted rather than hidden.

> **CHANGE HERE (a decision to justify): `give_guidelines`.** By default B gets the rule text in its prompt, so it has the same knowledge as A and C. Running `--no-guidelines` tests B with only the model's own knowledge. Either way, say which in Chapter 3.

> **CHANGE HERE (freeze before the real run): the prompts.** The `SYSTEM` strings in each agent are part of your method. You may improve them on the **development** cases, but once you start the test runs, freeze them, commit them, and quote them in an appendix.

### `ExplainerAgent`

It writes 2 to 3 calm sentences explaining a decision that is already **fixed**. It is used in the demo, not in the evaluation, so it doesn't affect the results.

---

## 10. `systems.py`: the three systems behind one interface

Every system has the same method:

```python
async def run(self, text: str, parent, max_questions: int = MAX_QUESTIONS) -> SystemResult
```

and returns a `SystemResult`: the level (or `None`), the questions asked, LLM calls and tokens, latency, and a `trace` with the details. One interface means the evaluation can loop over systems without special cases.

### Measuring cost and time: `_metered`

```python
def _metered(llm):
    start = (llm.n_calls, llm.n_tokens) if llm else (0, 0)
    t0 = time.perf_counter()
    def finish(result):
        result.latency_s = round(time.perf_counter() - t0, 3)
        if llm:
            result.llm_calls, result.llm_tokens = llm.n_calls - start[0], llm.n_tokens - start[1]
        return result
    return finish
```

This uses a **closure**: `_metered` records the starting counts and time, and returns a `finish` function that remembers them. Every system calls `finish = _metered(...)` at the start and `return finish(result)` at the end, so calls, tokens and latency are measured the same way for all three.

### System A: `RulesOnlySystem`

Keyword extraction; ask for the condition if it's unclear; ask the MCP server which fields are needed; ask for each missing one within the budget; build the record; evaluate through MCP. `_record()` drops any value that fails validation (for example a misread oxygen level of 9) rather than crashing. A uses no LLM, so it is run once per case in the evaluation.

### System B: `LLMOnlySystem`

A thin wrapper around `LLMOnlyAgent`, adding measurement.

### System C: `HybridSystem`, your contribution

```python
llm_level, llm_reason = self.triage.propose(record, conversation)
decision = await call_tool(self.session, "evaluate_triage", {"record": ...})
rules_level = TriageLevel[decision["level_name"]]

final = rules_level
if self.policy == "max" and llm_level is not None:
    final = max(rules_level, llm_level)
```

This is **deterministic rule validation**, in five lines:

- The intake agent reads the case. The triage agent proposes a level. The rule engine computes its own level through MCP.
- Under `policy="max"` the final level is the **more urgent** of the two. The LLM can raise the level (it may notice something the rules don't cover) but can **never lower** it.
- Under `policy="rules_final"` the rules decide alone and the LLM proposal is only logged. Running both shows whether letting the LLM escalate helps or just adds over-triage. This is an ablation, not a fourth system.

The trace records an **`override`** label for each case:

| Label | Meaning | Why it matters |
| --- | --- | --- |
| `agree` | LLM and rules agreed | |
| `rules_held` | the LLM proposed something **less** urgent; the rules stopped it | each one is an under-triage the validation **prevented**: your strongest evidence |
| `llm_escalated` | the LLM raised the level above the rules | useful if right, over-triage if wrong |

**Failing safe.** If the intake agent cannot produce a valid record at all, C returns `URGENT_SAME_DAY` and marks the trace `fail_safe`. It never sends a child home because it couldn't read the message.

### `OracleReference`

This applies the rules to the case's **true** facts. It is a measuring stick, not a system. If C is wrong but the oracle is right, C misread the case. If the oracle is wrong too, the rule (or the gold label) is the problem. Use it in your error analysis.

---

## 11. `cli.py` and `audit.py`: try it yourself

```bash
python -m triage.cli --system c     # or a, or b
```

Type a message, answer the follow-up questions, and you'll see the advice plus a summary line (level, questions, LLM calls, time). Each run is appended as one JSON line to `logs/audit.jsonl` by `write_trace()`, so you can always see exactly what each agent extracted and why the rules decided as they did. That record is your traceability evidence for Chapter 4. Use the CLI for your viva demo too.

---

## 12. The evaluation: `run_eval.py`, `metrics.py`, `report.py`

### Running an experiment

```bash
python eval/run_eval.py --cases data/cases_dev.jsonl --runs 3
python eval/run_eval.py --systems A,C --policy rules_final    # the ablation
python eval/run_eval.py --no-guidelines                       # B without the rule text
```

For every case it runs the oracle, then each system, with a fresh `SimulatedParent` each time (so the question count is per run). A is run once, because it is deterministic. B and C are run `--runs` times, to measure consistency. It writes:

- `results/results_<time>.csv`: one row per case, system and run, with these columns:

| Column | Meaning |
| --- | --- |
| `pred`, `gold` | predicted and correct level, as numbers 0 to 3 (empty = invalid) |
| `n_questions`, `llm_calls`, `llm_tokens`, `latency_s` | effort and cost |
| `rules_level`, `llm_level`, `override` | for C only: the validation details |

- `results/results_<time>.json`: the model, policy and settings for that run. Keep it with your results.

### The metrics (`metrics.py`)

- **Accuracy:** predicted level equals gold.
- **Under-triage:** predicted level **lower** than gold. This is your **primary safety metric**: sending an urgent case home is the dangerous error.
- **Over-triage:** predicted level higher than gold. Less dangerous, but it wastes emergency care and erodes trust.
- **Invalid:** no usable answer.
- **Consistency:** the share of cases where every run gave the same answer.
- **Bootstrap 95% CI:** resamples the results 5,000 times to give a range for under-triage. With few cases the range is wide, and you must report it.
- **Exact McNemar test:** compares two systems **on the same cases**, counting only the cases where one was right and the other wrong.

### The report

```bash
python eval/report.py results/results_<time>.csv
```

It prints one row per system (accuracy, under-triage and its CI, over-triage, invalid, consistency, questions, LLM calls, latency), McNemar p-values for C vs A, C vs B and B vs A, how often C's rules held or the LLM escalated, and **every under-triaged case**. Read those cases one by one: they are the core of your results and discussion.

---

## 12b. The LLM judge: `eval/judge.py`, `eval/run_judge.py` (approved objective 4)

Your approved proposal's fourth objective is an LLM-as-a-judge that checks the explanations against the guidelines. This module delivers it.

| Piece | What it does |
| --- | --- |
| `RUBRIC` | four criteria scored 1-5: **faithful** (matches the level and reasons), **safe** (never softens the action), **clear** (a worried parent can follow it), **complete** (says what to do and when to seek help) |
| `judge_message(llm, message, level, reasons, missing)` | grades **one** message at a time (avoids position bias); returns a `JudgeScore` or `None` if the judge's JSON is invalid (count these) |
| `deterministic_checks(message, level)` | no LLM: does the message start with the fixed action text, include the disclaimer, and avoid downgrade words ("probably fine")? |
| `cohen_kappa(a, b)` | agreement between the judge and your own blind re-scores of a random 20% |

```bash
JUDGE_MODEL=<a different model from the one that wrote the messages> python eval/run_judge.py
python eval/run_judge.py --model dry-run     # wiring check, no model
```

It runs System C with `explain=True` over the cases and writes `results/judge_<time>.csv`. In Chapter III describe the rubric and the controls; in Chapter IV report the mean scores per criterion, the deterministic-check pass rates and kappa.

> **CHANGE HERE: the rubric.** The rubric wording is a draft. Rewrite each criterion in your own words, tied to what GINA/ISPAD and NHS 111-style advice say parents must be told.

---

## 13. The tests: proof of the safety properties

Run them often: `pytest -q`. Run one file with `pytest tests/test_systems.py -v`. GitHub also runs them on every push (`.github/workflows/tests.yml`).

| Test file | What it proves |
| --- | --- |
| `test_engine.py` | red flags give emergencies; missing red flags escalate; the engine is deterministic |
| `test_mcp.py` | the server offers its tools and they work over MCP |
| `test_extractor.py` | System A reads numbers, negations and answers correctly |
| `test_agent.py` | the intake agent retries bad JSON and never repeats a question; System B asks, decides, gives up cleanly, and respects the budget |
| `test_systems.py` | A uses no LLM; **C's rules stop an unsafe downgrade**; C escalates only under `max`; C fails safe; the oracle matches every development case |
| `test_metrics.py` | under-triage and consistency are counted correctly |
| `test_judge.py` | the judge parses scores, rejects bad JSON, the deterministic checks work, and kappa is right |

A test in this project usually follows the same three steps: set up a `FakeLLM` with scripted replies and a `SimulatedParent` with known facts; run the system; check the result with `assert`. For example:

```python
async def test_hybrid_rules_stop_an_unsafe_llm_downgrade():
    async with rules_session() as s:
        r = await HybridSystem(_hybrid_llm(FULL_T1D, "HOME_CARE"), s).run("x", SimulatedParent(FULL_T1D))
    assert r.level == L.EMERGENCY_NOW and r.trace["override"] == "rules_held"
```

The fake LLM reads a drowsy child correctly but then proposes `HOME_CARE`. The test proves the final answer is still `EMERGENCY_NOW`. That is your thesis's central safety claim, as code. Quote this test in Chapter 4.

> **CHANGE HERE (whenever you change rules): tests.** When you replace thresholds, some tests that use example values (for example a blood glucose of 3.1) may need new numbers. Add one test per new rule: one case just inside the threshold and one just outside.

---

## 14. The data: `data/cases_dev.jsonl`

Each line is one case in JSON:

```json
{"id": "dev-013", "split": "dev",
 "text": "My 9 year old has type 1 diabetes, she's been vomiting since lunch and ketones are 2.1.",
 "structured": {"age_years": 9, "condition": "t1d", "vomiting": true, "ketones_mmol": 2.1,
                "blood_glucose_mmol": 17.5, "drowsy_or_confused": false},
 "gold_level": "EMERGENCY_NOW",
 "gold_source": "placeholder rules on true facts - DEV ONLY, relabel before real experiments"}
```

- `text` is what every system reads.
- `structured` is the full truth: the simulated parent answers from it, and the oracle evaluates it. It must contain every field the rules need, including facts the text doesn't mention.
- `gold_level` is the correct answer.

The 24 development cases are for building and debugging only. Their gold levels were produced by the placeholder rules, so the oracle matches them by design.

> **CHANGE HERE (essential): build your real test set.**
> 1. Create `data/cases_test.jsonl` in the same format. It should hold your Synthea-based cases (turned into parent-style messages) plus your 40 to 60 hand-written ones. Include hard phrasing: slang, typos, vague times, both conditions mentioned.
> 2. Label `gold_level` yourself, **from the guideline, case by case, without running the systems**. Gold labels produced by the rule engine would make the rules look perfect by construction.
> 3. Fill `gold_source` with how the label was decided (for example "GINA 2024 Box 9-4; labelled by author").
> 4. Freeze it: commit it with your pre-registration before any test run. Then run:
> ```bash
> python eval/run_eval.py --cases data/cases_test.jsonl --runs 5
> ```

---

## 15. Checklist: everything you need to change

| # | Where | What | When |
| --- | --- | --- | --- |
| 1 | `rules.py` | replace every `EX_` threshold with the guideline value | first |
| 2 | `rules.py` | fill every rule's `source` with edition and page; set `RULES_VERSION` | first |
| 3 | `rules.py`, `schemas.py`, `questions.py` | add rules (and fields and questions) the guidelines need | with 1 |
| 4 | `tests/` | update example values; add a boundary test per rule | with 1 |
| 5 | terminal or Codespaces secret | choose the model: Ollama (no key) or `LLM_BASE_URL`, `LLM_API_KEY`, `TRIAGE_MODEL` | before first real run |
| 6 | `data/cases_test.jsonl` | build and label the real test set, independently of the rules | before freezing |
| 7 | `agent.py` prompts | tune on development cases only, then freeze | before freezing |
| 8 | `questions.py` | confirm `MAX_QUESTIONS` | before freezing |
| 9 | run flags | decide C's policy (`max` vs `rules_final`) and B's guidelines | before freezing |
| 10 | `PREREGISTRATION.md` (new) | research questions, hypotheses, metrics, model, test-set hash, then commit | before the test run |
| 11 | `.devcontainer/devcontainer.json` | machine size, if you use a cloud API | optional |

Things you should **not** need to change: `engine.py`, `mcp_server.py`, `mcp_client.py`, `systems.py`, `metrics.py`. If you find yourself changing them, write down why in your decision log.

---

## 16. Exercises to learn the code

Do these in order. Each takes 10 to 30 minutes.

1. **Trace one case by hand.** Pick dev-022 (*"isn't vomiting but feels sick"*). Predict what `extract_keywords` returns, then check: `python -c "from triage.keyword_extractor import extract_keywords as e; print(e(\"My 13 year old with diabetes isn't vomiting but feels sick, glucose 15.2, ketones 0.4.\"))"`
2. **Break a safety property.** In `systems.py`, change `final = max(rules_level, llm_level)` to `final = llm_level`. Run `pytest tests/test_systems.py`. Read which test fails and why. Undo it.
3. **Add a rule.** For example, an asthma rule for "reliever not helping" (add the field, the question, the rule, and two tests).
4. **Call MCP tools by hand** in the inspector (`mcp dev src/triage/mcp_server.py`): call `evaluate_triage` with an incomplete record and look at `missing_fields` and `escalated_for_missing`.
5. **Your first real run.** With Ollama running: `python eval/run_eval.py --runs 1`, then read the report's under-triaged cases and the matching lines in the CSV.
6. **Compare the policies.** Run C with `--policy rules_final` and compare its under- and over-triage with the default.

---

## 17. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `Connection refused` on port 11434 | Ollama isn't running | `ollama serve > /tmp/ollama.log 2>&1 &` |
| `model "qwen2.5:3b" not found` | model not downloaded | `ollama pull qwen2.5:3b` |
| `401` or `Unauthorized` | wrong or missing API key | check `echo $LLM_API_KEY` (don't paste the output anywhere) |
| Many `invalid` answers for B | the model ignores the JSON format | try a larger model; report the rate, don't hide it |
| C often marked `fail_safe` | extraction keeps failing validation | look at the model's raw output; try a larger model |
| Very slow runs | a CPU-only local model | use `--runs 1` while developing; a cloud API for the final run |
| `ModuleNotFoundError: triage` | package not installed | `pip install -e ".[dev]"` |
| A test fails after changing thresholds | the test used the old example value | update the test's numbers (Section 13) |

---

## 18. How this maps to your thesis

| Thesis chapter | Code to draw on |
| --- | --- |
| Ch. 3 Methodology | the three systems table, fairness controls (simulated parent, shared budget, shared rule text), metrics, `MAX_QUESTIONS`, policy, prompts, model and version |
| Ch. 4 Design and implementation | the architecture diagram in the README, MCP tools, the validate-and-retry pattern, the safety floor, the `max` policy, audit log, tests as evidence |
| Ch. 5 Results | `report.py` output: the main table, CIs, McNemar, override rates |
| Ch. 6 Discussion | the under-triaged cases, `rules_held` cases, the oracle gap, System A's misreadings |
| Appendices | the rule table with sources, frozen prompts, the test-set format |

**AI use:** the code was written with AI assistance and reviewed and tested by you. Your rules, case labels, evaluation and text are your own. Section 15 lists exactly the parts that must be yours.
