from src.rag_pipeline.pipeline import RAGPipeline


def test_format_context_labels_table_chunks_distinctly_from_text():
    docs = ["some table content", "some narrative text"]
    metadatas = [
        {"source": "paper.pdf", "page": 2, "content_type": "table"},
        {"source": "paper.pdf", "page": 3, "content_type": "text"},
    ]

    context = RAGPipeline._format_context(docs, metadatas)

    assert "[Table: paper.pdf, Page: 2]" in context
    assert "[Source: paper.pdf, Page: 3]" in context


def test_format_context_defaults_to_source_label_when_content_type_missing():
    context = RAGPipeline._format_context(["text"], [{"source": "a.pdf", "page": 1}])
    assert "[Source: a.pdf, Page: 1]" in context
