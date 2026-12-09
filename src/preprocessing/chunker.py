from typing import List, Dict
import hashlib
import logging

logger = logging.getLogger(__name__)


def make_chunk_id(doc_id: str, page: int, kind: str, index: int, text: str) -> str:
    """
    Deterministic chunk id: re-indexing the same document yields the same ids, so the
    vector store's upsert overwrites chunks instead of piling up duplicates. The content
    hash keeps ids distinct when the same document is chunked with different settings.
    """
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}_p{page}_{kind}{index}_{digest}"


class RecursiveChunker:
    """
    Industry-standard chunker that splits text based on a hierarchy 
    to preserve semantic meaning and metadata for citations.
    """
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = ["\n\n", "\n", ". ", " ", ""],
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators

    def chunk_text(
        self,
        text: str,
        doc_metadata: Dict,
    ) -> List[Dict]:
        """
        Splits text and attaches metadata compatible with RAGPipeline.index_chunks.
        """
        # Safely extract metadata for citation traceability
        file_name = doc_metadata.get("source", "unknown")
        page_num = doc_metadata.get("page", 0)
        doc_id = doc_metadata.get("doc_id", file_name)

        split_texts = self._recursive_split(text, self.separators)

        chunks = []
        current_char = 0  # track position to estimate line

        for index, chunk_content in enumerate(split_texts):
            # rough line estimate: count newlines up to this chunk
            prefix = text[:current_char]
            approx_line = prefix.count("\n") + 1

            chunks.append(
                {
                    "chunk_id": make_chunk_id(doc_id, page_num, "c", index, chunk_content),
                    "text": chunk_content,
                    # flat metadata so RAGPipeline.index_chunks can read it
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "page_number": page_num,
                    "line": approx_line,
                    "content_type": "text",
                }
            )

            current_char += len(chunk_content)

        return chunks

    def chunk_page(self, page_data: Dict) -> List[Dict]:
        """
        Chunks a page's narrative text normally, and keeps each table
        detected on the page (see pdf_loader._extract_tables) as its own
        whole chunk, since splitting a table mid-row destroys it.
        """
        chunks = self.chunk_text(page_data.get("text", ""), doc_metadata=page_data)

        file_name = page_data.get("source", "unknown")
        page_num = page_data.get("page", 0)
        doc_id = page_data.get("doc_id", file_name)

        for index, table_markdown in enumerate(page_data.get("tables", [])):
            chunks.append(
                {
                    "chunk_id": make_chunk_id(doc_id, page_num, "t", index, table_markdown),
                    "text": table_markdown,
                    "doc_id": doc_id,
                    "file_name": file_name,
                    "page_number": page_num,
                    "line": None,
                    "content_type": "table",
                }
            )

        return chunks

    def _recursive_split(self, text: str, separators: List[str]) -> List[str]:
        """
        Handles the sliding-window splitting logic.
        """
        final_chunks = []
        current_start = 0

        while current_start < len(text):
            end = min(current_start + self.chunk_size, len(text))
            chunk = text[current_start:end]
            final_chunks.append(chunk)

            if end == len(text):
                break

            current_start += (self.chunk_size - self.chunk_overlap)

        return final_chunks
