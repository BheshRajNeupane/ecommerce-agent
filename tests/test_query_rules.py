from ai_service.rag.query.rewrite import apply_term_map, normalise
from ai_service.rag.query.source_selector import rule_sources
from ai_service.rag.query.understanding import needs_llm


def test_normalise():
    assert normalise("  Red   DRESS ") == "red dress"


def test_nepali_terms():
    assert apply_term_map("Ramro jutta") == "good shoes"
    assert apply_term_map("nike") == "nike"


def test_needs_llm():
    assert not needs_llm("nike shoes")
    assert needs_llm("red dress under 3000")
    assert needs_llm("gift for my dad who likes trekking")


def test_rule_sources():
    assert rule_sources("Where is my order?") == ["orders"]
    assert rule_sources("what is the return policy") == ["faq_policy"]
    assert rule_sources("blue jacket") == []
    assert rule_sources("adidas tracksuit") == []  # word boundary: not "track"
    assert not needs_llm("blue colors")             # "rs" inside a word is not a price hint
