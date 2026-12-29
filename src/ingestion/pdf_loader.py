from pathlib import Path
from typing import List, Dict, Any
import fitz  # PyMuPDF
import logging

from src.ingestion.cleaning import clean_document
from src.ingestion.math_letters import plain_math_letters
from src.ingestion.symbol_fonts import decode_page_symbols

logger = logging.getLogger(__name__)

def _extract_tables(page) -> List[str]:
    """
    Detects tables on a page and returns each as a markdown string.
    Technical PDFs (results tables, spec sheets) lose row/column
    structure under plain text extraction, so tables are pulled out
    separately and kept intact for chunking/citation.
    Detections with fewer than 2 rows/columns are dropped as noise
    (PyMuPDF's heuristic table finder sometimes misfires on figures).
    """
    markdown_tables = []
    try:
        found = page.find_tables()
    except Exception:
        return markdown_tables

    for table in found.tables:
        if table.row_count < 2 or table.col_count < 2:
            continue
        try:
            markdown_tables.append(table.to_markdown())
        except Exception:
            continue
    return markdown_tables


def load_pdf_pages(
    path: Path,
    strip_boilerplate: bool = True,
    skip_front_matter: bool = True,
) -> List[Dict[str, Any]]:
    """
    One dict per page with text, tables, page number and source. By default, running
    headers/footers, page numbers and leading front matter (cover, copyright, table of
    contents) are removed; see src/ingestion/cleaning.py.
    """
    pages_data = []
    with fitz.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            tables = _extract_tables(page)
            # "0 points \uf0b3 2.62kN" -> "0 points ≥ 2.62kN" (Symbol/Wingdings fonts)
            text, *tables = decode_page_symbols(page, text, *tables)
            # "𝐶𝑜𝑟𝑟𝑒𝑐𝑡𝑖𝑜𝑛 𝐹𝑎𝑐𝑡𝑜𝑟" -> "Correction Factor" (Unicode math letters in formulas)
            text = plain_math_letters(text)
            tables = [plain_math_letters(t) for t in tables]
            if text or tables:
                pages_data.append({
                    "text": text,
                    "tables": tables,        # markdown-formatted tables detected on this page
                    "page": page_num,         # Must match UI key 'page'
                    "source": path.name      # Must match UI key 'source'
                })
    return clean_document(pages_data, strip_boilerplate=strip_boilerplate, skip_front_matter=skip_front_matter)

def load_pdfs_from_dir(dir_path: Path, **clean_options) -> List[Dict[str, Any]]:
    """
    Discovers PDFs and flattens them into a list of page-level dictionaries.
    This prepares the data for more granular 'Task and Use Case' level analysis.
    """
    all_pages = []
    pdf_files = list(dir_path.glob("*.pdf"))
    
    if not pdf_files:
        logger.warning(f"No PDFs found in {dir_path}")
        return []

    for pdf_path in pdf_files:
        logger.info(f"Processing: {pdf_path.name}")
        pages = load_pdf_pages(pdf_path, **clean_options)
        all_pages.extend(pages)
        
    return all_pages