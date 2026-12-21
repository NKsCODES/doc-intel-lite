import shutil

import pytest

from docintel import chunking, ocr

needs_tesseract = pytest.mark.skipif(shutil.which("tesseract") is None, reason="tesseract not installed")


def test_digital_pdf_uses_text_layer(digital_pdf):
    pages = ocr.extract_pages(digital_pdf)
    assert len(pages) == 1
    assert pages[0].method == "text-layer"
    assert "liquidity coverage ratio" in pages[0].text


@needs_tesseract
def test_scanned_pdf_falls_back_to_ocr(scanned_pdf):
    pages = ocr.extract_pages(scanned_pdf)
    assert pages[0].method == "ocr"
    text = pages[0].text.lower()
    assert "liquidity coverage ratio" in text
    assert "treasury board" in text


def test_unsupported_type_raises(tmp_path):
    bad = tmp_path / "file.xyz"
    bad.write_text("x")
    with pytest.raises(ValueError):
        ocr.extract_pages(bad)


def test_chunks_keep_source_page_and_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(60))
    pages = [ocr.Page("doc.pdf", 4, text, "text-layer")]
    chunks = chunking.chunk_pages(pages, max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(c.source == "doc.pdf" and c.page == 4 for c in chunks)
    assert all(len(c.text.split()) <= 60 for c in chunks)
    # consecutive chunks share overlapping words
    assert set(chunks[0].text.split()[-10:]) & set(chunks[1].text.split()[:15])


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunking.chunk_pages([], max_words=10, overlap_words=10)
