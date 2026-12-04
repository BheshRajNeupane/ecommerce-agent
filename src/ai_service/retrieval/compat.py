"""Import LangChain's classic retrievers across versions.

LangChain 1.0 moved EnsembleRetriever / ContextualCompressionRetriever from `langchain`
to the `langchain-classic` package. This keeps the rest of the code version-agnostic.
"""

try:
    from langchain_classic.retrievers import ContextualCompressionRetriever, EnsembleRetriever
except ImportError:  # langchain < 1.0
    from langchain.retrievers import ContextualCompressionRetriever, EnsembleRetriever  # type: ignore[no-redef]

__all__ = ["ContextualCompressionRetriever", "EnsembleRetriever"]
