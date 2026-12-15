"""MCP server: exposes the rule engine as typed tools any MCP client can call.

Run on its own:   triage-rules-server        (stdio transport)
Inspect it:       mcp dev src/triage/mcp_server.py
"""
from mcp.server.mcpserver import MCPServer

from .engine import evaluate, required_fields as _required_fields
from .rules import RULES, RULES_VERSION
from .schemas import SymptomRecord, TriageDecision

server = MCPServer("triage-rules", version=RULES_VERSION,
                   instructions="Deterministic pediatric triage rules. "
                                "The triage level returned here is final.")


@server.tool()
def required_fields(condition: str) -> list[str]:
    """List the symptom fields needed to triage this condition ('asthma' or 't1d')."""
    return _required_fields(condition)


@server.tool()
def evaluate_triage(record: SymptomRecord) -> TriageDecision:
    """Apply the guideline rules to a structured symptom record and return the decision."""
    return evaluate(record)


@server.tool()
def get_rule(rule_id: str) -> dict:
    """Return one rule's details and guideline source, for explanations and audits."""
    for r in RULES:
        if r.id == rule_id:
            return {"id": r.id, "level": r.level.name, "reason": r.reason, "source": r.source}
    raise ValueError(f"Unknown rule {rule_id}")


def main() -> None:
    server.run()  # stdio


if __name__ == "__main__":
    main()
