import re


def split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences while preserving punctuation.
    Supports common English and Khmer sentence endings.
    """

    sentences = re.split(
        r"(?<=[.!?។])\s+",
        text.strip(),
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def chunk_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[str]:
    """
    Split text into paragraph-aware chunks.
    Try to preserve complete sentences.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    text = text.strip()

    if not text:
        return []

    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]

    chunks = []
    current_sentences = []
    current_length = 0

    def save_chunk():
        if current_sentences:
            chunks.append(" ".join(current_sentences))

    for paragraph in paragraphs:
        sentences = split_into_sentences(paragraph)

        for sentence in sentences:
            sentence_length = len(sentence)

            if sentence_length > chunk_size:
                if current_sentences:
                    save_chunk()
                    current_sentences = []
                    current_length = 0

                # Handle an unusually long sentence without
                # splitting it in the middle.
                chunks.append(sentence)
                continue

            additional_length = (
                sentence_length
                if not current_sentences
                else sentence_length + 1
            )

            if (
                current_sentences
                and current_length + additional_length > chunk_size
            ):
                previous_sentences = current_sentences.copy()
                save_chunk()

                # Keep a small overlap from previous sentences.
                overlap_sentences = []
                overlap_length = 0

                for previous in reversed(previous_sentences):
                    if overlap_length + len(previous) > chunk_overlap:
                        break

                    overlap_sentences.insert(0, previous)
                    overlap_length += len(previous)

                current_sentences = overlap_sentences
                current_length = sum(
                    len(item) for item in current_sentences
                ) + max(0, len(current_sentences) - 1)

            if current_sentences:
                current_length += 1

            current_sentences.append(sentence)
            current_length += sentence_length

    save_chunk()

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[dict]:
    """
    Split extracted PDF pages into chunks.
    Preserve page numbers and unique chunk IDs.
    """

    all_chunks = []
    chunk_id = 1

    for page in pages:
        page_chunks = chunk_text(
            page["text"],
            chunk_size,
            chunk_overlap,
        )

        for chunk in page_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "page_number": page["page_number"],
                "text": chunk,
            })

            chunk_id += 1

    return all_chunks
