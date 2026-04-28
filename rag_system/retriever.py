import time
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod

from rag_system.config import settings
from rag_system.models import (
    DocumentChunk,
    DocumentMetadata,
    SearchQuery,
    SearchResult,
    SearchResponse,
    IndexDocumentRequest,
    IndexDocumentResponse,
    IndexStatistics,
)
from rag_system.document_loader import DocumentLoader
from rag_system.document_splitter import DocumentSplitter
from rag_system.embedding_generator import EmbeddingGenerator
from rag_system.vector_store import FAISSVectorStore


class BaseRetriever(ABC):
    @abstractmethod
    def search(self, query: str, top_k: int = 5, **kwargs) -> List[DocumentChunk]:
        pass

    @abstractmethod
    def index_document(self, file_path: str, **kwargs) -> str:
        pass

    @abstractmethod
    def delete_document(self, document_id: str) -> bool:
        pass

    @abstractmethod
    def get_statistics(self) -> IndexStatistics:
        pass


class RAGRetriever(BaseRetriever):
    def __init__(
        self,
        vector_store: Optional[FAISSVectorStore] = None,
        embedding_generator: Optional[EmbeddingGenerator] = None,
        document_loader: Optional[DocumentLoader] = None,
        document_splitter: Optional[DocumentSplitter] = None,
    ):
        self.vector_store = vector_store or FAISSVectorStore()
        self.embedding_generator = embedding_generator or EmbeddingGenerator()
        self.document_loader = document_loader or DocumentLoader()
        self.document_splitter = document_splitter or DocumentSplitter()

    def search(
        self,
        query: str,
        top_k: int = settings.TOP_K_RESULTS,
        score_threshold: Optional[float] = None,
        include_metadata: bool = True,
        include_embeddings: bool = False
    ) -> List[DocumentChunk]:
        query_embedding = self.embedding_generator.embed(query).embedding

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            score_threshold=score_threshold,
            include_metadata=include_metadata,
            include_embeddings=include_embeddings,
        )

        return results

    def search_with_response(self, search_query: SearchQuery) -> SearchResponse:
        start_time = time.time()

        results = self.search(
            query=search_query.query,
            top_k=search_query.top_k,
            score_threshold=search_query.score_threshold,
            include_metadata=search_query.include_metadata,
            include_embeddings=search_query.include_embeddings,
        )

        search_time_ms = (time.time() - start_time) * 1000

        search_results = [
            SearchResult(
                id=chunk.id,
                content=chunk.content,
                score=chunk.score,
                metadata=chunk.metadata,
                embedding=chunk.embedding,
            )
            for chunk in results
        ]

        return SearchResponse(
            query=search_query.query,
            top_k=search_query.top_k,
            actual_count=len(results),
            results=search_results,
            search_time_ms=search_time_ms,
        )

    def index_document(
        self,
        file_path: str,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        content, metadata = self.document_loader.load(file_path)

        if extra_metadata:
            metadata.extra_metadata.update(extra_metadata)

        chunks = self.document_splitter.split(
            content=content,
            metadata=metadata,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        chunks_with_embeddings = self.embedding_generator.embed_chunks(chunks)

        added_ids = self.vector_store.add_chunks(chunks_with_embeddings)

        return metadata.source

    def index_document_with_response(
        self,
        request: IndexDocumentRequest
    ) -> IndexDocumentResponse:
        try:
            document_id = self.index_document(
                file_path=request.file_path,
                chunk_size=request.chunk_size,
                chunk_overlap=request.chunk_overlap,
                extra_metadata=request.extra_metadata,
            )

            chunks = self.vector_store.get_document_chunks(document_id)
            total_chunks = len(chunks)

            return IndexDocumentResponse(
                document_id=document_id,
                filename=chunks[0].metadata.filename if chunks else "",
                total_chunks=total_chunks,
                status="success",
                message=f"Successfully indexed {total_chunks} chunks from document",
            )
        except Exception as e:
            return IndexDocumentResponse(
                document_id="",
                filename="",
                total_chunks=0,
                status="error",
                message=f"Failed to index document: {str(e)}",
            )

    def index_directory(
        self,
        directory_path: str,
        recursive: bool = False,
        exclude_patterns: Optional[List[str]] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ) -> List[str]:
        documents = self.document_loader.load_directory(
            directory_path=directory_path,
            recursive=recursive,
            exclude_patterns=exclude_patterns,
        )

        indexed_ids = []
        for content, metadata in documents:
            try:
                chunks = self.document_splitter.split(
                    content=content,
                    metadata=metadata,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                )

                chunks_with_embeddings = self.embedding_generator.embed_chunks(chunks)

                self.vector_store.add_chunks(chunks_with_embeddings)

                indexed_ids.append(metadata.source)
            except Exception as e:
                print(f"Warning: Failed to index {metadata.filename}: {e}")
                continue

        return indexed_ids

    def delete_document(self, document_id: str) -> bool:
        return self.vector_store.delete_document(document_id) > 0

    def get_document_chunks(self, document_id: str) -> List[DocumentChunk]:
        return self.vector_store.get_document_chunks(document_id)

    def get_statistics(self) -> IndexStatistics:
        return self.vector_store.get_statistics()

    def list_documents(self) -> List[str]:
        return self.vector_store.list_documents()

    def clear_index(self):
        self.vector_store.clear()

    def save_index(self):
        self.vector_store.save()

    async def asearch(
        self,
        query: str,
        top_k: int = settings.TOP_K_RESULTS,
        score_threshold: Optional[float] = None,
        include_metadata: bool = True,
        include_embeddings: bool = False
    ) -> List[DocumentChunk]:
        embedding_result = await self.embedding_generator.aembed(query)
        query_embedding = embedding_result.embedding

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
            score_threshold=score_threshold,
            include_metadata=include_metadata,
            include_embeddings=include_embeddings,
        )

        return results
