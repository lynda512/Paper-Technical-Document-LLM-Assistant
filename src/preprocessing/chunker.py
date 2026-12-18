from typing import List, Dict, Sequence, Union
import hashlib
import logging
import re

logger = logging.getLogger(__name__)


def make_chunk_id(doc_id: str, page: int, kind: str, index: Union[int, str], text: str) -> str:
    """
    Deterministic chunk id: re-indexing the same document yields the same ids, so the
    vector store's upsert overwrites chunks instead of piling up duplicates. The content
    hash keeps ids distinct when the same document is chunked with different settings.
    """
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{doc_id}_p{page}_{kind}{index}_{digest}"


DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", " ", "")

# Longest table chunk, in characters. Markdown tables average about 1.75 characters per
# MiniLM token (1.25 for the densest), and the embedder reads 256 tokens. On the Euro
# NCAP protocols, 320 characters leaves 5 of 205 table chunks over that limit (by at most
# ~40 tokens, from very wide rows), against 36 of 62 whole tables before splitting.
DEFAULT_TABLE_MAX_CHARS = 320

_MARKDOWN_SEPARATOR_ROW = re.compile(r"^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)*\|?$")


class RecursiveChunker:
    """
    Splits text at the coarsest natural boundary that keeps chunks within
    `chunk_size` characters: paragraphs first, then lines, sentences, words, and
    single characters only as a last resort. Neighbouring chunks share up to
    `chunk_overlap` characters, made of whole pieces at the same boundary level.

    Tables are chunked separately: a table up to `table_max_chars` stays whole, and a
    longer one is split into groups of whole rows, each repeating the header.
    """
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Sequence[str] = DEFAULT_SEPARATORS,
        table_max_chars: int = DEFAULT_TABLE_MAX_CHARS,
    ):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap ({chunk_overlap}) must be smaller than chunk_size ({chunk_size}).")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators)
        self.table_max_chars = table_max_chars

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
        Chunks a page's narrative text normally, and each table detected on the
        page (see pdf_loader._extract_tables) separately: whole if it fits in
        table_max_chars, otherwise as groups of whole rows under a repeated header,
        so no row is cut and every piece can still be read on its own.
        """
        chunks = self.chunk_text(page_data.get("text", ""), doc_metadata=page_data)

        file_name = page_data.get("source", "unknown")
        page_num = page_data.get("page", 0)
        doc_id = page_data.get("doc_id", file_name)

        for index, table_markdown in enumerate(page_data.get("tables", [])):
            pieces = self.split_table(table_markdown)
            for part, piece in enumerate(pieces):
                # an unsplit table keeps its plain index, so its id doesn't change
                piece_index = index if len(pieces) == 1 else f"{index}-{part}"
                chunks.append(
                    {
                        "chunk_id": make_chunk_id(doc_id, page_num, "t", piece_index, piece),
                        "text": piece,
                        "doc_id": doc_id,
                        "file_name": file_name,
                        "page_number": page_num,
                        "line": None,
                        "content_type": "table",
                    }
                )

        return chunks

    def split_table(self, table_markdown: str) -> List[str]:
        """
        Splits a markdown table longer than table_max_chars into groups of whole rows.
        Each group starts with the header (the first row, plus the |---| row when there
        is one), so a piece still says what its columns mean. Empty rows are dropped.
        A single row longer than the budget becomes a piece of its own, never cut.
        """
        if len(table_markdown) <= self.table_max_chars:
            return [table_markdown]

        lines = [line for line in table_markdown.strip().split("\n") if line.strip()]
        header_len = 2 if len(lines) > 1 and _MARKDOWN_SEPARATOR_ROW.match(lines[1].strip()) else 1
        header, rows = lines[:header_len], lines[header_len:]
        rows = [r for r in rows if r.replace("|", "").strip()]
        if not rows:
            return [table_markdown]

        header_text = "\n".join(header)
        pieces: List[str] = []
        group: List[str] = []
        length = len(header_text)
        for row in rows:
            if group and length + 1 + len(row) > self.table_max_chars:
                pieces.append("\n".join([header_text] + group))
                group, length = [], len(header_text)
            group.append(row)
            length += 1 + len(row)
        pieces.append("\n".join([header_text] + group))
        return pieces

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
