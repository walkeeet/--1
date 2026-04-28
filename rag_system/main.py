import os
from contextlib import asynccontextmanager
from typing import Optional, List
from pathlib import Path

from fastapi import FastAPI, HTTPException, status, Query, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from rag_system.config import settings
from rag_system.models import (
    SearchQuery,
    SearchResponse,
    IndexDocumentRequest,
    IndexDocumentResponse,
    DeleteDocumentRequest,
    DeleteDocumentResponse,
    IndexStatistics,
)
from rag_system.retriever import RAGRetriever
from rag_system.langgraph_integration import RAGAgent, AdvancedRAGAgent


retriever: Optional[RAGRetriever] = None
rag_agent: Optional[RAGAgent] = None
advanced_rag_agent: Optional[AdvancedRAGAgent] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, rag_agent, advanced_rag_agent

    retriever = RAGRetriever()
    rag_agent = RAGAgent(retriever=retriever)
    advanced_rag_agent = AdvancedRAGAgent(retriever=retriever)

    yield

    if retriever:
        retriever.save_index()


app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class HealthResponse(BaseModel):
    status: str
    version: str
    index_ready: bool
    document_count: int
    chunk_count: int


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    global retriever

    if retriever is None:
        return HealthResponse(
            status="initializing",
            version=settings.VERSION,
            index_ready=False,
            document_count=0,
            chunk_count=0,
        )

    stats = retriever.get_statistics()
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        index_ready=True,
        document_count=stats.total_documents,
        chunk_count=stats.total_chunks,
    )


@app.post(f"{settings.API_V1_STR}/search", response_model=SearchResponse, tags=["Search"])
async def search_documents(search_query: SearchQuery):
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        response = retriever.search_with_response(search_query)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search failed: {str(e)}",
        )


@app.post(f"{settings.API_V1_STR}/search/langgraph", response_model=SearchResponse, tags=["Search"])
async def search_with_langgraph(
    query: str = Body(..., embed=True),
    top_k: int = Query(settings.TOP_K_RESULTS, ge=1, le=50),
    score_threshold: Optional[float] = Query(None, ge=0, le=1),
    use_advanced: bool = Query(False, description="Use advanced RAG pipeline with re-ranking"),
):
    global rag_agent, advanced_rag_agent

    if rag_agent is None or advanced_rag_agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG agent not initialized",
        )

    try:
        agent = advanced_rag_agent if use_advanced else rag_agent
        response = agent.search(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        search_results = [
            {
                "id": chunk.id,
                "content": chunk.content,
                "score": chunk.score,
                "metadata": {
                    "source": chunk.metadata.source if chunk.metadata else None,
                    "filename": chunk.metadata.filename if chunk.metadata else None,
                    "file_type": chunk.metadata.file_type if chunk.metadata else None,
                    "chunk_index": chunk.metadata.chunk_index if chunk.metadata else None,
                    "total_chunks": chunk.metadata.total_chunks if chunk.metadata else None,
                } if chunk.metadata else None,
                "embedding": None,
            }
            for chunk in response.search_results
        ]

        return SearchResponse(
            query=query,
            top_k=top_k,
            actual_count=len(search_results),
            results=search_results,
            search_time_ms=0,
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search with LangGraph failed: {str(e)}",
        )


@app.post(f"{settings.API_V1_STR}/index", response_model=IndexDocumentResponse, tags=["Indexing"])
async def index_document(request: IndexDocumentRequest):
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        response = retriever.index_document_with_response(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing failed: {str(e)}",
        )


@app.post(f"{settings.API_V1_STR}/index/upload", response_model=IndexDocumentResponse, tags=["Indexing"])
async def index_uploaded_file(
    file: UploadFile = File(...),
    chunk_size: Optional[int] = Query(None, ge=100, le=5000),
    chunk_overlap: Optional[int] = Query(None, ge=0, le=1000),
):
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    temp_dir = Path("./temp_uploads")
    temp_dir.mkdir(parents=True, exist_ok=True)

    file_path = temp_dir / file.filename
    try:
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        request = IndexDocumentRequest(
            file_path=str(file_path.absolute()),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        response = retriever.index_document_with_response(request)
        return response
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing uploaded file failed: {str(e)}",
        )
    finally:
        if file_path.exists():
            file_path.unlink()


@app.post(f"{settings.API_V1_STR}/index/directory", tags=["Indexing"])
async def index_directory(
    directory_path: str = Body(..., embed=True),
    recursive: bool = Body(False, embed=True),
    chunk_size: Optional[int] = Body(None, embed=True),
    chunk_overlap: Optional[int] = Body(None, embed=True),
):
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        indexed_ids = retriever.index_directory(
            directory_path=directory_path,
            recursive=recursive,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        return {
            "status": "success",
            "indexed_documents": indexed_ids,
            "total_indexed": len(indexed_ids),
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Indexing directory failed: {str(e)}",
        )


@app.delete(f"{settings.API_V1_STR}/documents", response_model=DeleteDocumentResponse, tags=["Documents"])
async def delete_document(request: DeleteDocumentRequest):
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        success = retriever.delete_document(request.document_id)
        if success:
            return DeleteDocumentResponse(
                success=True,
                message=f"Successfully deleted document: {request.document_id}",
            )
        else:
            return DeleteDocumentResponse(
                success=False,
                message=f"Document not found: {request.document_id}",
            )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Deletion failed: {str(e)}",
        )


@app.get(f"{settings.API_V1_STR}/documents", tags=["Documents"])
async def list_documents():
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        documents = retriever.list_documents()
        return {
            "documents": documents,
            "count": len(documents),
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Listing documents failed: {str(e)}",
        )


@app.get(f"{settings.API_V1_STR}/statistics", response_model=IndexStatistics, tags=["Statistics"])
async def get_statistics():
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        stats = retriever.get_statistics()
        return stats
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Getting statistics failed: {str(e)}",
        )


@app.delete(f"{settings.API_V1_STR}/index", tags=["Indexing"])
async def clear_index():
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        retriever.clear_index()
        return {
            "status": "success",
            "message": "Index cleared successfully",
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Clearing index failed: {str(e)}",
        )


@app.post(f"{settings.API_V1_STR}/index/save", tags=["Indexing"])
async def save_index():
    global retriever

    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG retriever not initialized",
        )

    try:
        retriever.save_index()
        return {
            "status": "success",
            "message": "Index saved successfully",
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Saving index failed: {str(e)}",
        )
