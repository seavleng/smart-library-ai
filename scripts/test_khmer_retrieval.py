import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from app.services.embedding_service import (
    generate_embedding,
    generate_embeddings,
)
from app.services.pdf_extractor import extract_pdf_pages
from app.services.text_chunker import chunk_pages

pages = extract_pdf_pages("data/uploads/khmer_test_book.pdf")

chunks = chunk_pages(
    pages=pages,
    chunk_size=500,
    chunk_overlap=50,
)

document_embeddings = generate_embeddings(
    [chunk["text"] for chunk in chunks]
)

questions = [
    "តើបញ្ញាសិប្បនិម្មិតជាអ្វី?",
    "តើ RAG ជាអ្វី?",
    "តើ Embedding គឺជាអ្វី?",
]

print("========== KHMER RETRIEVAL TEST ==========")

for question in questions:
    print("\nQuestion:", question)

    codes = [ord(char) for char in question]
    print("Question character codes:", codes)

    query_embedding = generate_embedding(question)

    scores = []

    for index, document_embedding in enumerate(document_embeddings):
        similarity = sum(
            a * b
            for a, b in zip(
                query_embedding,
                document_embedding,
                strict=True,
            )
        )

        scores.append({
            "page": chunks[index]["page_number"],
            "similarity": similarity,
        })

    scores.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    for result in scores:
        print(
            f"Page {result['page']} | "
            f"Similarity: {result['similarity']:.4f}"
        )

    print("Best matching page:", scores[0]["page"])

