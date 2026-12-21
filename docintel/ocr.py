"""Text extraction for PDFs and images.

Digital PDFs keep their text layer (fast, exact). Scanned PDFs and images go through
Tesseract OCR. Each page is returned with its source and method so answers can cite it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
MIN_TEXT_CHARS = 25  # below this, a PDF page is treated as scanned


@dataclass(frozen=True)
class Page:
    source: str
    page: int
    text: str
    method: str  # "text-layer" or "ocr"


def ocr_image(image, lang: str = "eng") -> str:
    """Run Tesseract on a PIL image after light preprocessing (grayscale)."""
    import pytesseract

    return pytesseract.image_to_string(image.convert("L"), lang=lang).strip()


def extract_pages(path: str | Path, lang: str = "eng", dpi: int = 300) -> list[Page]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in IMAGE_SUFFIXES:
        from PIL import Image

        with Image.open(path) as img:
            return [Page(str(path), 1, ocr_image(img, lang), "ocr")]
    if suffix == ".pdf":
        return _extract_pdf(path, lang, dpi)
    if suffix in {".txt", ".md"}:
        return [Page(str(path), 1, path.read_text(encoding="utf-8"), "text-layer")]
    raise ValueError(f"Unsupported file type: {suffix}")


def _extract_pdf(path: Path, lang: str, dpi: int) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[Page] = []
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = (pdf_page.extract_text() or "").strip()
        if len(text) >= MIN_TEXT_CHARS:
            pages.append(Page(str(path), i, text, "text-layer"))
            continue
        # Scanned page: render only this page and OCR it.
        from pdf2image import convert_from_path

        images = convert_from_path(str(path), dpi=dpi, first_page=i, last_page=i)
        pages.append(Page(str(path), i, ocr_image(images[0], lang), "ocr"))
    return pages
