from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes.document import router as document_router
from app.api.routes.rag import router as rag_router
from app.core.database import initialize_database


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize application resources during startup.
    """

    initialize_database()

    yield


app = FastAPI(
    title="Smart Library AI Service",
    description="A reusable RAG service for document-based AI features.",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(document_router)
app.include_router(rag_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to Smart Library AI Service",
        "status": "running",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "smart-library-ai",
    }
