"""Append-only JSONL audit log: one line per triage, enough to replay and explain it."""
import json
from pathlib import Path

AUDIT_PATH = Path("logs/audit.jsonl")


def write_trace(trace: dict, path: Path = AUDIT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, default=str) + "\n")
