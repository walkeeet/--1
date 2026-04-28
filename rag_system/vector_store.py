import os
import json
import uuid
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from datetime import datetime
import numpy as np

from rag_system.config import settings
from rag_system.models import DocumentChunk, DocumentMetadata, IndexStatistics


class FAISSVectorStore:
    def __init__(
        self,
        index_path: Optional[str] = None,
        index_name: Optional[str] = None,
        embedding_dimensions: Optional[int] = None,
        use_ivf_index: bool = False,
        nlist: int = 100
    ):
        self.index_path = index_path or settings.FAISS_INDEX_PATH
        self.index_name = index_name or settings.FAISS_INDEX_NAME
        self.embedding_dimensions = embedding_dimensions or settings.EMBEDDING_DIMENSIONS
        self.use_ivf_index = use_ivf_index
        self.nlist = nlist

        self._index = None
        self._chunks: Dict[str, DocumentChunk] = {}
        self._index_to_id: Dict[int, str] = {}
        self._id_to_index: Dict[str, int] = {}
        self._next_index = 0
        self._last_indexed_at: Optional[datetime] = None

        self._index_file = Path(self.index_path) / f"{self.index_name}.index"
        self._metadata_file = Path(self.index_path) / f"{self.index_name}.meta"

        self._load_existing_index()

    def _ensure_index_dir(self) -> Path:
        index_dir = Path(self.index_path)
        index_dir.mkdir(parents=True, exist_ok=True)
        return index_dir

    def _create_index(self, embedding_dimensions: int):
        try:
            import faiss
        except ImportError:
            raise ImportError(
                "FAISS is required for vector store. "
                "Install with: pip install faiss-cpu (or faiss-gpu for GPU support)"
            )

        if self.use_ivf_index:
            quantizer = faiss.IndexFlatL2(embedding_dimensions)
            self._index = faiss.IndexIVFFlat(
                quantizer, embedding_dimensions, self.nlist, faiss.METRIC_L2
            )
            self._index.nprobe = min(5, self.nlist)
        else:
            self._index = faiss.IndexFlatL2(embedding_dimensions)

        self.embedding_dimensions = embedding_dimensions

    def _train_index_if_needed(self, embeddings: np.ndarray):
        try:
            import faiss
        except ImportError:
            raise ImportError("FAISS is required")

        if self.use_ivf_index and not self._index.is_trained:
            if len(embeddings) >= self.nlist:
                self._index.train(embeddings)
            else:
                print(f"Warning: Not enough vectors to train IVF index. "
                      f"Need at least {self.nlist} vectors, got {len(embeddings)}. "
                      f"Using FlatL2 index instead.")
                self._index = faiss.IndexFlatL2(self.embedding_dimensions)

    def _load_existing_index(self):
        if self._index_file.exists() and self._metadata_file.exists():
            try:
                import faiss

                self._index = faiss.read_index(str(self._index_file))

                with open(self._metadata_file, 'rb') as f:
                    metadata = pickle.load(f)
                    self._chunks = metadata.get('chunks', {})
                    self._index_to_id = metadata.get('index_to_id', {})
                    self._id_to_index = metadata.get('id_to_index', {})
                    self._next_index = metadata.get('next_index', 0)
                    self._last_indexed_at = metadata.get('last_indexed_at')
                    self.embedding_dimensions = metadata.get('embedding_dimensions', self.embedding_dimensions)

                print(f"Loaded existing FAISS index with {len(self._chunks)} chunks")
            except Exception as e:
                    print(f"Warning: Failed to load existing index: {e}. Creating new index.")
                    self._index = None
        else:
            print("No existing index found. Will create new index.")

    def _save_index(self):
        if self._index is None:
            return

        self._ensure_index_dir()

        import faiss
        faiss.write_index(self._index, str(self._index_file))

        metadata = {
            'chunks': self._chunks,
            'index_to_id': self._index_to_id,
            'id_to_index': self._id_to_index,
            'next_index': self._next_index,
            'last_indexed_at': self._last_indexed_at,
            'embedding_dimensions': self.embedding_dimensions,
        }

        with open(self._metadata_file, 'wb') as f:
            pickle.dump(metadata, f)

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        auto_save: bool = True
    ) -> List[str]:
        if not chunks:
            return []

        embeddings = []
        valid_chunks = []

        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError(
                    f"Chunk {chunk.id} has no embedding. "
                    f"Please generate embeddings first using EmbeddingGenerator."
                )
            embeddings.append(chunk.embedding)
            valid_chunks.append(chunk)

        if not valid_chunks:
            return []

        embeddings_np = np.array(embeddings, dtype=np.float32)

        if self._index is None:
            self._create_index(len(embeddings[0]))

        self._train_index_if_needed(embeddings_np)

        start_index = self._next_index
        added_ids = []

        for i, chunk in enumerate(valid_chunks):
            chunk_index = start_index + i

            if chunk.id in self._id_to_index:
                print(f"Warning: Chunk {chunk.id} already exists, replacing.")
                old_index = self._id_to_index[chunk.id]
                del self._index_to_id[old_index]

            self._chunks[chunk.id] = chunk
            self._index_to_id[chunk_index] = chunk.id
            self._id_to_index[chunk.id] = chunk_index
            added_ids.append(chunk.id)

        self._next_index += len(valid_chunks)
        self._index.add(embeddings_np)
        self._last_indexed_at = datetime.now()

        if auto_save:
            self._save_index()

        return added_ids

    def search(
        self,
        query_embedding: List[float],
        top_k: int = settings.TOP_K_RESULTS,
        score_threshold: Optional[float] = None,
        include_metadata: bool = True,
        include_embeddings: bool = False
    ) -> List[DocumentChunk]:
        if self._index is None or len(self._chunks) == 0:
            return []

        query_np = np.array([query_embedding], dtype=np.float32)

        actual_k = min(top_k, len(self._chunks))
        distances, indices = self._index.search(query_np, actual_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue

            chunk_id = self._index_to_id.get(idx)
            if chunk_id is None:
                continue

            chunk = self._chunks.get(chunk_id)
            if chunk is None:
                continue

            distance = float(distances[0][i])
            similarity = 1.0 / (1.0 + distance)

            if score_threshold is not None and similarity < score_threshold:
                continue

            result_chunk = DocumentChunk(
                    id=chunk.id,
                    content=chunk.content,
                    metadata=chunk.metadata if include_metadata else None,
                    embedding=chunk.embedding if include_embeddings else None,
                    score=similarity,
                )
            results.append(result_chunk)

        results.sort(key=lambda x: x.score, reverse=True)

        return results[:top_k]

    def get_chunk(self, chunk_id: str) -> Optional[DocumentChunk]:
        return self._chunks.get(chunk_id)

    def delete_chunk(self, chunk_id: str) -> bool:
        if chunk_id not in self._chunks:
            return False

        index = self._id_to_index.get(chunk_id)

        del self._chunks[chunk_id]
        del self._index_to_id[index]
        del self._id_to_index[chunk_id]

        print(f"Warning: FAISS doesn't support direct deletion. "
              f"Chunk {chunk_id} marked for deletion (soft delete). "
              f"Consider rebuilding the index for actual deletion.")

        self._save_index()
        return True

    def delete_document(self, document_source: str) -> int:
        chunks_to_delete = [
            chunk_id for chunk_id, chunk in self._chunks.items()
            if chunk.metadata.source == document_source
        ]

        deleted_count = 0
        for chunk_id in chunks_to_delete:
            if self.delete_chunk(chunk_id):
                deleted_count += 1

        return deleted_count

    def get_statistics(self) -> IndexStatistics:
        index_size = 0
        if self._index_file.exists():
            index_size += self._index_file.stat().st_size
        if self._metadata_file.exists():
            index_size += self._metadata_file.stat().st_size

        unique_documents = set()
        for chunk in self._chunks.values():
            unique_documents.add(chunk.metadata.source)

        return IndexStatistics(
            total_documents=len(unique_documents),
            total_chunks=len(self._chunks),
            index_size_bytes=index_size,
            last_indexed_at=self._last_indexed_at,
        )

    def clear(self):
        self._index = None
        self._chunks = {}
        self._index_to_id = {}
        self._id_to_index = {}
        self._next_index = 0
        self._last_indexed_at = None

        if self._index_file.exists():
            self._index_file.unlink()
        if self._metadata_file.exists():
            self._metadata_file.unlink()

    def save(self):
        self._save_index()

    def list_documents(self) -> List[str]:
        unique_documents = set()
        for chunk in self._chunks.values():
            unique_documents.add(chunk.metadata.source)
        return list(unique_documents)

    def get_document_chunks(self, document_source: str) -> List[DocumentChunk]:
        return [
            chunk for chunk in self._chunks.values()
            if chunk.metadata.source == document_source
        ]
