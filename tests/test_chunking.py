from ai_service.rag.chunking import chunk_text, content_hash, product_to_text, to_documents


def test_product_to_text_orders_fields_and_joins_lists():
    text = product_to_text({
        "description": "Waterproof leather.",
        "title": "Trekking Boots",
        "tags": ["hiking", "outdoor"],
        "attributes": {"size": "42"},
    })
    lines = text.split("\n")
    assert lines[0] == "Trekking Boots"
    assert "hiking, outdoor" in text
    assert "size: 42" in text
    assert lines[-1] == "Waterproof leather."


def test_product_to_text_truncates_long_description():
    text = product_to_text({"title": "X", "description": "a" * 5000})
    assert len(text) < 2100


def test_chunk_text_respects_size_and_skips_empty():
    assert chunk_text("   ") == []
    chunks = chunk_text("word " * 600, max_chars=200, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)


def test_to_documents_adds_positions():
    docs = to_documents(["a", "b"], {"source": "faq:1"})
    assert [d.metadata["chunk_index"] for d in docs] == [0, 1]
    assert docs[0].metadata["source"] == "faq:1"


def test_content_hash_is_stable():
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("abc") != content_hash("abd")
