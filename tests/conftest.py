import pytest

from docintel.chunking import Chunk


@pytest.fixture
def finance_chunks():
    return [
        Chunk("c0", "board.pdf", 1, "HDFC Bank appointed Anita Rao as Chief Risk Officer in 2024."),
        Chunk("c1", "risk.pdf", 3, "Anita Rao flagged rising credit losses of ₹1,200 crore in FY2025."),
        Chunk("c2", "news.pdf", 2, "Monsoon rainfall in Kerala was above average in 2023 according to IMD."),
        Chunk("c3", "treasury.pdf", 5, "The Treasury Board approved a USD 500 million bond issue with a 7.2% coupon."),
    ]


@pytest.fixture
def digital_pdf(tmp_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    path = tmp_path / "digital.pdf"
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setFont("Helvetica", 14)
    c.drawString(72, 760, "The liquidity coverage ratio of Axis Bank was 128% in Q2 FY25.")
    c.drawString(72, 735, "The Treasury Board reviews this ratio every quarter.")
    c.showPage()
    c.save()
    return path


@pytest.fixture
def scanned_pdf(tmp_path, digital_pdf):
    """Image-only PDF: no text layer, so extraction must fall back to OCR."""
    from pdf2image import convert_from_path

    image = convert_from_path(str(digital_pdf), dpi=200)[0]
    path = tmp_path / "scanned.pdf"
    image.convert("RGB").save(path, "PDF", resolution=200)
    return path
