"""Message helpers shared by agents, chains and the SSE stream."""

from typing import Any

from langchain_core.messages import BaseMessage, SystemMessage, trim_messages


def cached_system(text: str) -> SystemMessage:
    """System prompt with a prompt-cache breakpoint.

    Claude caches the prefix tools → system up to this block, so repeat turns pay the
    cheap cache-read price. Rules to keep the cache hitting:
    - the text must be byte-identical every call (no dates, user names, cart contents)
    - tools must be bound in the same order every call
    Prompts shorter than the model's minimum cacheable size are simply not cached (no error).
    """
    return SystemMessage(
        content=[{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]
    )


def extract_text(message: BaseMessage | Any) -> str:
    """Plain text from a message or streaming chunk.

    Anthropic chunks may carry content as a list of blocks (text, thinking, tool_use);
    only text blocks are user-visible.
    """
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "".join(parts)


def trim_history(messages: list[BaseMessage], max_messages: int) -> list[BaseMessage]:
    """Keep the last `max_messages` messages without breaking tool_use/tool_result pairs.

    start_on="human" guarantees the window starts at a user turn, so it never begins
    with an orphan ToolMessage (Claude rejects that).
    """
    return trim_messages(
        messages,
        strategy="last",
        token_counter=len,  # count messages, not tokens
        max_tokens=max_messages,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )
