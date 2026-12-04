"""LCEL chains: ChatPromptTemplate | model | parser, with retry and fallbacks.

Each builder is cached: a chain is built once per process and reused.
Call with `await chain.ainvoke({...}, config=...)`; pass callbacks in config for cost/tracing.
"""
