"""Prompts live as .md files next to this module; their version is a content hash.

- Editing a prompt changes its version automatically → every llm_call row records which
  prompt produced it, so a quality drop can be traced to a prompt change.
- System prompts must stay static (prompt caching). Per-request values go in the user
  message via render().
"""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

PROMPT_DIR = Path(__file__).parent
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{\{\s*(\w+)\s*\}\}")


@lru_cache(maxsize=64)
def load_prompt(name: str) -> str:
    path = PROMPT_DIR / f"{name}.md"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt '{name}' not found at {path}")
    text = _COMMENT.sub("", path.read_text(encoding="utf-8")).strip()
    if not text:
        raise ValueError(f"Prompt '{name}' is empty")
    return text


@lru_cache(maxsize=64)
def prompt_version(name: str) -> str:
    return hashlib.sha256(load_prompt(name).encode()).hexdigest()[:12]


def render(name: str, **values: object) -> str:
    """Fill {{placeholders}}. Missing values raise, so a typo can't ship a broken prompt."""
    template = load_prompt(name)

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in values:
            raise KeyError(f"Prompt '{name}' needs a value for '{key}'")
        return str(values[key])

    return _PLACEHOLDER.sub(_sub, template)
