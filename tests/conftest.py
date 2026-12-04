from pathlib import Path
from typing import Callable, List

import fitz
import pytest


@pytest.fixture
def make_pdf(tmp_path: Path) -> Callable[[str, List[str]], Path]:
    """Builds a real (tiny) PDF on disk so ingestion tests don't need fixture binaries."""

    def _make(filename: str, pages: List[str]) -> Path:
        doc = fitz.open()
        for text in pages:
            page = doc.new_page()
            page.insert_text((72, 72), text)
        path = tmp_path / filename
        doc.save(path)
        doc.close()
        return path

    return _make
