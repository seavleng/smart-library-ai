import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.rag_service import ask_question


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/rag",
    tags=["RAG"],
)


class AskQuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    collection_id: str = Field(..., min_length=1)
    document_id: str | None = None
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/ask")
def ask_document_question(request: AskQuestionRequest):
    """
    Ask a question using Retrieval-Augmented Generation.
    """

    try:
        result = ask_question(
            question=request.question,
            collection_id=request.collection_id,
            document_id=request.document_id,
            top_k=request.top_k,
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error

    except Exception as error:
        logger.exception("RAG question processing failed")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate an answer.",
        ) from error
