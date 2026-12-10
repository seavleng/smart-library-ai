from pathlib import Path

import pymupdf

from app.services.pdf_exceptions import InvalidPDFError


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """
    Extract text from a PDF file, page by page.
    Validate the PDF and handle common PDF errors.
    """

    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    if path.suffix.lower() != ".pdf":
        raise InvalidPDFError("Only PDF files are supported.")

    if path.stat().st_size == 0:
        raise InvalidPDFError("The PDF file is empty.")

    extracted_pages = []

    try:
        with pymupdf.open(path) as pdf:

            if pdf.needs_pass:
                raise InvalidPDFError(
                    "Password-protected PDF files are not supported."
                )

            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()

                extracted_pages.append({
                    "page_number": page_number,
                    "text": text,
                })

    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise InvalidPDFError(
            "The uploaded file is not a valid or readable PDF."
        ) from error

    return extracted_pages
