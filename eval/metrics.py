"""Safety-focused metrics. Levels are ints: higher = more urgent."""
import random
from collections import defaultdict

from scipy.stats import binomtest


def summarise(rows: list[dict], system: str) -> dict:
    """rows: dicts with case_id, system, run, pred (int or None), gold (int)."""
    rs = [r for r in rows if r["system"] == system]
    n = len(rs)
    correct = sum(r["pred"] == r["gold"] for r in rs)
    under = sum(r["pred"] is not None and r["pred"] < r["gold"] for r in rs)
    over = sum(r["pred"] is not None and r["pred"] > r["gold"] for r in rs)
    invalid = sum(r["pred"] is None for r in rs)
    by_case = defaultdict(set)
    for r in rs:
        by_case[r["case_id"]].add(r["pred"])
    consistent = sum(len(v) == 1 for v in by_case.values())
    return {"system": system, "n": n, "accuracy": correct / n, "under_triage": under / n,
            "over_triage": over / n, "invalid": invalid / n,
            "consistency": consistent / len(by_case)}


def bootstrap_ci(values: list[int], iters: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% CI for a proportion (values are 0/1)."""
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters)]


def mcnemar_exact(correct_x: list[bool], correct_y: list[bool]) -> float:
    """Exact McNemar test on paired outcomes: p-value for 'X and Y differ'."""
    b = sum(x and not y for x, y in zip(correct_x, correct_y))
    c = sum(y and not x for x, y in zip(correct_x, correct_y))
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue
