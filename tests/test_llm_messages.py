from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from ai_service.llm.messages import cached_system, extract_text, trim_history


def test_cached_system_has_cache_control():
    msg = cached_system("rules")
    block = msg.content[0]
    assert block["text"] == "rules"
    assert block["cache_control"] == {"type": "ephemeral"}


def test_extract_text_handles_str_and_blocks():
    assert extract_text(AIMessage(content="hello")) == "hello"
    chunk = AIMessageChunk(content=[
        {"type": "thinking", "thinking": "hidden"},
        {"type": "text", "text": "Hi "},
        {"type": "text", "text": "there"},
    ])
    assert extract_text(chunk) == "Hi there"
    assert extract_text(AIMessageChunk(content=[{"type": "tool_use", "id": "1", "name": "x", "input": {}}])) == ""


def test_trim_history_never_starts_with_tool_message():
    msgs = [
        HumanMessage("q1"),
        AIMessage(content="", tool_calls=[{"id": "c1", "name": "search_products", "args": {}}]),
        ToolMessage(content="[]", tool_call_id="c1"),
        AIMessage("a1"),
        HumanMessage("q2"),
        AIMessage("a2"),
    ]
    trimmed = trim_history(msgs, max_messages=4)
    assert isinstance(trimmed[0], HumanMessage)
    assert len(trimmed) <= 4
