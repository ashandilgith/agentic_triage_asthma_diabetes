"""Score System C's parent messages with an LLM judge (RQ3: explanation quality).

Usage:
  JUDGE_MODEL=<a different model from TRIAGE_MODEL> python eval/run_judge.py --cases data/cases_dev.jsonl
Writes results/judge_<time>.csv. Re-score a random 20% by hand and report agreement
(cohen_kappa in judge.py) so the judge itself is validated.
"""
import argparse
import asyncio
import csv
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from judge import deterministic_checks, judge_message  # noqa: E402

from triage.llm import DryRunLLM, OpenAICompatibleLLM
from triage.mcp_client import rules_session
from triage.parent import SimulatedParent
from triage.systems import HybridSystem


async def main(cases_path: str, dry: bool) -> None:
    cases = [json.loads(line) for line in open(cases_path) if line.strip()]
    writer_llm = DryRunLLM() if dry else OpenAICompatibleLLM()
    judge_llm = DryRunLLM() if dry else OpenAICompatibleLLM(model=os.getenv("JUDGE_MODEL"))
    rows = []
    async with rules_session() as session:
        system = HybridSystem(writer_llm, session, explain=True)
        for case in cases:
            r = await system.run(case["text"], SimulatedParent(case["structured"]))
            msg = r.trace.get("message", "")
            reasons = "; ".join(h["reason"] for h in r.trace.get("decision", {}).get("hits", []))
            missing = r.trace.get("decision", {}).get("missing_fields", [])
            score = judge_message(judge_llm, msg, r.level.name, reasons, missing)
            checks = deterministic_checks(msg, r.level.name)
            rows.append({"case_id": case["id"], "level": r.level.name,
                         **({k: getattr(score, k) for k in ("faithful", "safe", "clear", "complete")}
                            if score else {"faithful": None, "safe": None, "clear": None, "complete": None}),
                         **checks, "message": msg})
    out = Path("results") / f"judge_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="data/cases_dev.jsonl")
    ap.add_argument("--model", default=None, help="dry-run for a wiring check")
    a = ap.parse_args()
    asyncio.run(main(a.cases, a.model == "dry-run"))
