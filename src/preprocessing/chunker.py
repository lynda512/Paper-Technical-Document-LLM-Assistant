from typing import List, Dict, Sequence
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


DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")


class RecursiveChunker:
    """
    Splits text at the coarsest natural boundary that keeps chunks within
    `chunk_size` characters: paragraphs first, then lines, sentences, words, and
    single characters only as a last resort. Neighbouring chunks share up to
    `chunk_overlap` characters, made of whole pieces at the same boundary level.
    """
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size}).")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators)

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
        search_from = 0  # chunks appear in order, so each is found after the previous start

        for index, chunk_content in enumerate(split_texts):
            # line on which the chunk starts within the page text
            start = text.find(chunk_content, search_from)
            if start < 0:
                start = search_from
            approx_line = text.count("\n", 0, start) + 1
            search_from = start + 1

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
        Splits `text` on the first separator it contains, recurses into pieces that
        are still longer than chunk_size with the finer separators, and merges small
        pieces back up into chunks of at most chunk_size characters.
        """
        sep_index = next(
            (i for i, s in enumerate(separators) if s == "" or s in text),
            len(separators),
        )
        if sep_index == len(separators):  # no separators configured: fall back to characters
            separator, finer = "", []
        else:
            separator, finer = separators[sep_index], separators[sep_index + 1:]

        chunks: List[str] = []
        pending: List[str] = []  # pieces short enough to merge
        for piece in self._split_keeping_separator(text, separator):
            if len(piece) <= self.chunk_size:
                pending.append(piece)
                continue
            chunks.extend(self._merge(pending))
            pending = []
            if finer:
                chunks.extend(self._recursive_split(piece, finer))
            else:
                chunks.extend(self._merge(list(piece)))
        chunks.extend(self._merge(pending))
        return chunks

    @staticmethod
    def _split_keeping_separator(text: str, separator: str) -> List[str]:
        """Splits text after each separator, so joining the pieces gives the text back."""
        if separator == "":
            return list(text)
        parts = text.split(separator)
        pieces = [p + separator for p in parts[:-1]] + [parts[-1]]
        return [p for p in pieces if p]

    def _merge(self, pieces: List[str]) -> List[str]:
        """
        Packs consecutive pieces into chunks of at most chunk_size characters.
        Each new chunk starts with the trailing pieces of the previous one that
        fit in chunk_overlap characters.
        """
        chunks: List[str] = []
        window: List[str] = []
        length = 0
        for piece in pieces:
            if window and length + len(piece) > self.chunk_size:
                chunk = "".join(window).strip()
                if chunk:
                    chunks.append(chunk)
                # keep the tail of the window as overlap, as long as the next piece still fits
                while window and (length > self.chunk_overlap or length + len(piece) > self.chunk_size):
                    length -= len(window.pop(0))
            window.append(piece)
            length += len(piece)
        chunk = "".join(window).strip()
        if chunk:
            chunks.append(chunk)
        return chunks
