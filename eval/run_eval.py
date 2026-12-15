"""Run systems A, B and C (plus the oracle reference) over a case file and save every result.

Usage:
  python eval/run_eval.py --cases data/cases_dev.jsonl --runs 3
  python eval/run_eval.py --systems A,C --policy rules_final        # ablation
  python eval/run_eval.py --no-guidelines                           # B without the rule text
  python eval/report.py results/<file>.csv                          # tables + statistics
"""
import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

from triage.llm import DryRunLLM, OpenAICompatibleLLM
from triage.mcp_client import rules_session
from triage.parent import SimulatedParent
from triage.schemas import TriageLevel
from triage.systems import HybridSystem, LLMOnlySystem, OracleReference, RulesOnlySystem

FIELDS = ["case_id", "condition", "system", "run", "pred", "gold", "n_questions", "llm_calls",
          "llm_tokens", "latency_s", "rules_level", "llm_level", "override"]


async def run(cases, llm, runs, which, policy, guidelines) -> list[dict]:
    rows = []
    async with rules_session() as session:
        systems = {"A": RulesOnlySystem(session),
                   "B": LLMOnlySystem(llm, give_guidelines=guidelines) if llm else None,
                   "C": HybridSystem(llm, session, policy=policy) if llm else None}
        oracle = OracleReference()
        for case in cases:
            gold = int(TriageLevel[case["gold_level"]])
            ref = await oracle.run_on_facts(case["structured"])
            rows.append(dict(case_id=case["id"], condition=case["structured"]["condition"], system=ref.system,
                             run=0, pred=int(ref.level), gold=gold, n_questions=0, llm_calls=0,
                             llm_tokens=0, latency_s=0))
            for key in which:
                system = systems[key]
                for run_i in range(1 if key == "A" else runs):   # A is deterministic
                    r = await system.run(case["text"], SimulatedParent(case["structured"]))
                    rows.append(dict(case_id=case["id"], condition=case["structured"]["condition"],
                                     system=r.system, run=run_i,
                                     pred=None if r.level is None else int(r.level), gold=gold,
                                     n_questions=len(r.questions), llm_calls=r.llm_calls,
                                     llm_tokens=r.llm_tokens, latency_s=r.latency_s,
                                     rules_level=r.trace.get("rules_level"), llm_level=r.trace.get("llm_level"),
                                     override=r.trace.get("override")))
            print(f"{case['id']} done", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/cases_dev.jsonl")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--model", default=None)
    ap.add_argument("--systems", default="A,B,C")
    ap.add_argument("--policy", default="max", choices=["max", "rules_final"])
    ap.add_argument("--no-guidelines", action="store_true")
    args = ap.parse_args()

    which = [s.strip().upper() for s in args.systems.split(",")]
    cases = [json.loads(line) for line in open(args.cases) if line.strip()]
    llm = None
    if {"B", "C"} & set(which):
        llm = DryRunLLM() if args.model == "dry-run" else OpenAICompatibleLLM(model=args.model)
    rows = asyncio.run(run(cases, llm, args.runs, which, args.policy, not args.no_guidelines))

    out = Path("results") / f"results_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    meta = {"model": llm.name if llm else None, "policy": args.policy, "guidelines_for_B": not args.no_guidelines,
            "runs": args.runs, "cases": args.cases}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {out}\nNext: python eval/report.py {out}")


if __name__ == "__main__":
    main()
