"""Building blocks shared by all chains."""

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from pydantic import ValidationError

from ai_service.llm.messages import cached_system
from ai_service.prompts.registry import load_prompt

# Retry ONLY on bad model output. HTTP errors/timeouts are already retried by ChatAnthropic
# (max_retries per route); retrying them here too would multiply waiting time.
PARSE_ERRORS: tuple[type[BaseException], ...] = (ValidationError, OutputParserException)


def prompt(system_prompt_name: str, human_template: str, *, cache: bool = False) -> ChatPromptTemplate:
    """System prompt from prompts/<name>.md + a human template with {variables}.

    The system prompt is passed as a message OBJECT, not a template string, so braces
    inside the .md file are never treated as variables. cache=True adds a prompt-cache
    breakpoint (worth it for long system prompts reused on every request).
    """
    from ai_service.settings import get_settings

    text = load_prompt(system_prompt_name)
    anthropic = get_settings().llm_provider.lower() == "anthropic"  # cache_control blocks are Anthropic-only
    system = cached_system(text) if cache and anthropic else SystemMessage(content=text)
    return ChatPromptTemplate.from_messages([system, ("human", human_template)])
