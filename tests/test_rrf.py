"""Hybrid retrieval: EnsembleRetriever merge + fallbacks (no network)."""

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from ai_service.retrieval.compat import EnsembleRetriever
from ai_service.retrieval.hybrid import build_product_search


class Fixed(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return self.docs


def doc(pid: str) -> Document:
    return Document(page_content=pid, metadata={"product_id": pid})


async def test_ensemble_merges_and_dedupes_by_product_id():
    keyword = Fixed(docs=[doc("p1"), doc("p2")])
    vector = Fixed(docs=[doc("p2"), doc("p3")])
    ensemble = EnsembleRetriever(retrievers=[keyword, vector], weights=[0.5, 0.5], id_key="product_id")
    ids = [d.metadata["product_id"] for d in await ensemble.ainvoke("shoes")]
    assert ids[0] == "p2"  # found by both → highest fused rank
    assert sorted(ids) == ["p1", "p2", "p3"]  # no duplicates


async def test_hybrid_falls_back_to_vector_when_keyword_fails(ctx, fake_deps):
    # FakeNest has no keyword-search response → KeywordRetriever raises → vector-only fallback
    deps = fake_deps(payloads=[{"product_id": "p9", "title": "Boots", "status": "active"}])
    search = build_product_search(ctx, deps, k=5)
    docs = await search.ainvoke("boots")
    assert [d.metadata["product_id"] for d in docs] == ["p9"]
