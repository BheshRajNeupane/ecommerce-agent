"""Approval-gated actions audit."""

class AgentAction:  # (Base)
    """Write action proposed by agent, decided by user.

    Table ai.agent_action
    Columns:
      id uuid pk
      thread_id fk, message_id fk null
      action_type cancel_order|add_to_cart|refund|...
      external_action_id varchar(64)  (Nest actionId)
      status proposed|approved|rejected|expired|committed|failed
      summary jsonb (from Nest)
      created_at, decided_at
    """

    __tablename__ = "agent_action"


