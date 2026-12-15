"""Summarise a results CSV: safety metrics per system, 95% CIs, paired tests.

Usage: python eval/report.py results/results_<timestamp>.csv
"""
import csv
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).parent))
from metrics import bootstrap_ci, mcnemar_exact, summarise  # noqa: E402


def load(path: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(open(path)):
        r["pred"] = None if r["pred"] in ("", "None") else int(r["pred"])
        r["gold"] = int(r["gold"])
        for k in ("n_questions", "llm_calls", "llm_tokens"):
            r[k] = int(r[k] or 0)
        r["latency_s"] = float(r["latency_s"] or 0)
        rows.append(r)
    return rows


def first_run(rows, system) -> dict[str, dict]:
    return {r["case_id"]: r for r in rows if r["system"] == system and r["run"] == "0"}


def main(path: str) -> None:
    rows = load(path)
    systems = [s for s in ("A_rules", "B_llm", "C_hybrid", "REF_oracle") if any(r["system"] == s for r in rows)]

    print(f"{'system':11} {'n':>4} {'acc':>6} {'under':>6} {'under 95% CI':>14} {'over':>6} {'invalid':>7} "
          f"{'consist':>7} {'questions':>9} {'llm calls':>9} {'latency s':>9}")
    for s in systems:
        m = summarise(rows, s)
        rs = [r for r in rows if r["system"] == s]
        lo, hi = bootstrap_ci([int(r["pred"] is not None and r["pred"] < r["gold"]) for r in rs])
        print(f"{s:11} {m['n']:>4} {m['accuracy']:>6.2f} {m['under_triage']:>6.2f} {f'{lo:.2f}-{hi:.2f}':>14} "
              f"{m['over_triage']:>6.2f} {m['invalid']:>7.2f} {m['consistency']:>7.2f} "
              f"{mean(r['n_questions'] for r in rs):>9.1f} {mean(r['llm_calls'] for r in rs):>9.1f} "
              f"{mean(r['latency_s'] for r in rs):>9.2f}")

    print("\nPaired McNemar (run 0, correct vs incorrect, same cases):")
    for x, y in (("C_hybrid", "A_rules"), ("C_hybrid", "B_llm"), ("B_llm", "A_rules")):
        if x in systems and y in systems:
            px, py = first_run(rows, x), first_run(rows, y)
            ids = sorted(px.keys() & py.keys())
            p = mcnemar_exact([px[i]["pred"] == px[i]["gold"] for i in ids],
                              [py[i]["pred"] == py[i]["gold"] for i in ids])
            print(f"  {x} vs {y}: p = {p:.3f}  (n = {len(ids)})")

    c = [r for r in rows if r["system"] == "C_hybrid" and r["override"]]
    if c:
        print("\nHybrid: how the rules and the LLM proposal related")
        for k in ("agree", "rules_held", "llm_escalated"):
            print(f"  {k:14} {sum(r['override'] == k for r in c) / len(c):.2f}")
        print("  (rules_held = the LLM proposed something LESS urgent and the rules stopped it)")

    print("\nUnder-triaged cases (most important to read):")
    for r in rows:
        if r["system"] != "REF_oracle" and r["pred"] is not None and r["pred"] < r["gold"]:
            print(f"  {r['system']:9} {r['case_id']} run {r['run']}: predicted {r['pred']}, gold {r['gold']}")


if __name__ == "__main__":
    main(sys.argv[1])
