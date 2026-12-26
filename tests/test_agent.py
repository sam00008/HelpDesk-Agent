import json
from pathlib import Path

import pytest

from app.agent import build_agent
from app.rag import chunk
from app.tools import ToolError, create_ticket

GOLDEN = json.loads((Path(__file__).parent / "golden.json").read_text())


@pytest.fixture(scope="module")
def agent():
    return build_agent(ticket=lambda summary: "TKT-TEST")


@pytest.mark.parametrize("case", GOLDEN, ids=[c["query"] for c in GOLDEN])
def test_golden(agent, case):
    assert case["expect"] in agent.invoke({"query": case["query"]})["answer"]


def test_chunk_overlap():
    assert chunk("a b c d e", size=3, overlap=1) == ["a b c", "c d e"]
    with pytest.raises(ValueError):
        chunk("a b", size=2, overlap=2)


def test_retry_reuses_request_id(monkeypatch):
    monkeypatch.setenv("TICKET_TOKEN", "t")
    seen = []

    def flaky(summary, request_id, token):
        seen.append(request_id)
        if len(seen) < 3:
            raise ConnectionError("down")
        return "TKT-1"

    assert create_ticket("x", call=flaky, delay=0) == "TKT-1"
    assert len(set(seen)) == 1


def test_missing_token(monkeypatch):
    monkeypatch.delenv("TICKET_TOKEN", raising=False)
    with pytest.raises(ToolError):
        create_ticket("x")


def test_real_mcp_round_trip(monkeypatch):
    monkeypatch.setenv("TICKET_TOKEN", "t")
    assert create_ticket("printer broken").startswith("TKT-")


def _ask(llm):
    return build_agent(llm=llm).invoke({"query": "How do I reset my password?"})["answer"]


def test_llm_answer_keeps_source():
    prompts = []
    answer = _ask(lambda p: prompts.append(p) or "Use the portal.")
    assert answer == "Use the portal. [source: password.md]"
    assert "self-service portal" in prompts[0]


def test_llm_not_found():
    assert "could not find" in _ask(lambda p: "NOT_FOUND")


def test_llm_failure_falls_back():
    def broken(prompt):
        raise TimeoutError

    assert "self-service portal" in _ask(broken)
