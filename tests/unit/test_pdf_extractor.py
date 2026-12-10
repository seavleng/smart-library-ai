import pymupdf
import pytest

from app.services.pdf_exceptions import InvalidPDFError
from app.services.pdf_extractor import extract_pdf_pages


def create_test_pdf(pdf_path):
    """Create a small valid PDF for testing."""

    pdf = pymupdf.open()

    page = pdf.new_page()
    page.insert_text(
        (72, 72),
        "This is a PDF extraction test.",
    )

    pdf.save(pdf_path)
    pdf.close()


def test_extract_valid_pdf(tmp_path):
    pdf_path = tmp_path / "valid.pdf"

    create_test_pdf(pdf_path)

    pages = extract_pdf_pages(str(pdf_path))

    assert len(pages) == 1
    assert pages[0]["page_number"] == 1
    assert "PDF extraction test" in pages[0]["text"]


def test_reject_non_pdf_extension(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("This is not a PDF.")

    with pytest.raises(InvalidPDFError):
        extract_pdf_pages(str(file_path))


def test_reject_empty_pdf(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    pdf_path.write_bytes(b"")

    with pytest.raises(InvalidPDFError):
        extract_pdf_pages(str(pdf_path))


def test_reject_invalid_pdf(tmp_path):
    pdf_path = tmp_path / "invalid.pdf"
    pdf_path.write_text("This is not a valid PDF.")

    with pytest.raises(InvalidPDFError):
        extract_pdf_pages(str(pdf_path))


def test_reject_missing_pdf(tmp_path):
    pdf_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        extract_pdf_pages(str(pdf_path))
