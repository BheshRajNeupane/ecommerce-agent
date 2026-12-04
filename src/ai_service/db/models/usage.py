"""Cost + tool audit."""

class LlmCall:  # (Base)
    """Cost ledger, one row per model call.

    Table ai.llm_call
    Columns:
      id bigint identity
      thread_id, message_id null
      route, model, prompt_version
      input_tokens, output_tokens, cache_read_tokens, cache_write_tokens
      cost_usd numeric(12,6)
      latency_ms, status, error
      user_id, vendor_id, trace_id
      created_at  index
    """

    __tablename__ = "llm_call"


class ToolCall:  # (Base)
    """Tool audit.

    Table ai.tool_call
    Columns:
      id bigint identity
      thread_id null, message_id null
      tool_name, args jsonb (redacted), args_hash
      status ok|error|timeout, latency_ms, error
      trace_id, created_at
    """

    __tablename__ = "tool_call"


