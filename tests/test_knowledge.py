from knowledge.ingest import split_markdown
from knowledge.store import KnowledgeBase


def test_split_and_retrieve():
    md = "# Pullback\n\n## Entry Rules\nBuy when price touches the 20 EMA in an uptrend.\n\n## Risk\nStops under swing low."
    kb = KnowledgeBase()
    for c in split_markdown(md, "t.md", "test"):
        kb.add(c)
    kb.add(split_markdown("# Gap\n## Why\nEarnings gaps drift.", "g.md", "test")[0])
    r = kb.retrieve("20 EMA uptrend entry", k=2)
    assert r and r[0]["source"] == "t.md" and r[0]["claim_type"] == "rule"
    assert kb.retrieve("zzzz", k=2) == []
    assert kb.retrieve("stops swing low", claim_types={"risk"})[0]["claim_type"] == "risk"
