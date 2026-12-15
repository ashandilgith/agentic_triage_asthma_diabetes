from triage.mcp_client import call_tool, rules_session


async def test_server_tools_round_trip():
    async with rules_session() as s:
        names = {t.name for t in (await s.list_tools()).tools}
        assert {"required_fields", "evaluate_triage", "get_rule"} <= names

        fields = await call_tool(s, "required_fields", {"condition": "asthma"})
        assert "spo2_percent" in fields

        d = await call_tool(s, "evaluate_triage",
                            {"record": {"condition": "asthma", "can_speak_full_sentences": False}})
        assert d["level_name"] == "EMERGENCY_NOW"

        rule = await call_tool(s, "get_rule", {"rule_id": "A-RF-01"})
        assert rule["level"] == "EMERGENCY_NOW"
