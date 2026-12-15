"""Interactive demo:  python -m triage.cli [--system a|b|c]"""
import argparse
import asyncio

from .audit import write_trace
from .llm import OpenAICompatibleLLM
from .mcp_client import rules_session
from .parent import HumanParent
from .systems import HybridSystem, LLMOnlySystem, RulesOnlySystem
from .agent import ACTION


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["a", "b", "c"], default="c")
    args = ap.parse_args()
    print("Pediatric triage prototype. Research only - not medical advice.\n")
    text = input("Describe what's happening with your child:\n> ")
    async with rules_session() as session:
        llm = None if args.system == "a" else OpenAICompatibleLLM()
        system = {"a": lambda: RulesOnlySystem(session),
                  "b": lambda: LLMOnlySystem(llm),
                  "c": lambda: HybridSystem(llm, session, explain=True)}[args.system]()
        result = await system.run(text, HumanParent())
    if result.level is None:
        print("\nThe system could not reach a decision. If you are worried, contact a doctor.")
    else:
        print("\n" + result.trace.get("message", ACTION[result.level]))
    print(f"\n[{result.system}: {result.level.name if result.level is not None else None}, "
          f"{len(result.questions)} questions, {result.llm_calls} LLM calls, {result.latency_s}s]")
    write_trace({"system": result.system, "input": text, **result.trace})


if __name__ == "__main__":
    asyncio.run(main())
