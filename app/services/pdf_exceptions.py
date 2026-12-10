class InvalidPDFError(Exception):
    """
    Raised when a PDF file is invalid,
    unreadable, or contains no extractable text.
    """
