"""Chat storage models (define with Mapped[...] columns when implementing)."""

class ChatThread:  # (Base)
    """One conversation.

    Table ai.chat_thread
    Columns:
      id uuid pk
      user_id varchar(64)
      actor_role customer|vendor|admin
      vendor_id varchar(64) null
      agent varchar(32)
      title varchar(200) null
      status active|archived|deleted
      channel web|app
      message_count int
      last_message_at timestamptz
      metadata jsonb
      created_at, updated_at, deleted_at
      index (user_id, last_message_at desc) where deleted_at is null
    """

    __tablename__ = "chat_thread"


class ChatMessage:  # (Base)
    """One turn (PII redacted).

    Table ai.chat_message
    Columns:
      id uuid pk
      thread_id fk → chat_thread (cascade)
      seq int  unique(thread_id, seq)
      role user|assistant|tool|system
      content text
      blocks jsonb  (product cards, confirm, citations)
      tool_name, tool_call_id null
      status streaming|complete|error|cancelled
      model, prompt_version, trace_id
      input_tokens, output_tokens, latency_ms
      error_code null
      created_at
    """

    __tablename__ = "chat_message"


class MessageFeedback:  # (Base)
    """Thumbs up/down.

    Table ai.message_feedback
    Columns:
      id uuid pk
      message_id fk (cascade)
      user_id
      rating smallint (-1|1)
      reason varchar(32), comment text
      created_at
      unique(message_id, user_id)
    """

    __tablename__ = "message_feedback"


