import re
import uuid
from typing import List, Optional
from abc import ABC, abstractmethod

from rag_system.config import settings
from rag_system.models import DocumentChunk, DocumentMetadata


class BaseDocumentSplitter(ABC):
    @abstractmethod
    def split(
        self,
        content: str,
        metadata: DocumentMetadata,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        pass


class CharacterTextSplitter(BaseDocumentSplitter):
    def __init__(
        self,
        separator: str = "\n\n",
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP
    ):
        self.separator = separator
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text(self, text: str, separator: str) -> List[str]:
        splits = text.split(separator)
        return [s for s in splits if s]

    def _merge_splits(
        self,
        splits: List[str],
        separator: str
    ) -> List[str]:
        docs = []
        current_doc: List[str] = []
        total = 0

        for split in splits:
            if total + len(split) + len(separator) > self.chunk_size:
                if total > self.chunk_size:
                    print(f"Warning: Created a chunk of size {total}, "
                          f"which is longer than the specified {self.chunk_size}")

                if current_doc:
                    docs.append(separator.join(current_doc))

                    while total > self.chunk_overlap or (
                        total + len(split) + len(separator) > self.chunk_size
                        and total > 0
                    ):
                        total -= len(current_doc[0]) + len(separator)
                        current_doc = current_doc[1:]

            current_doc.append(split)
            total += len(split) + len(separator)

        if current_doc:
            docs.append(separator.join(current_doc))

        return docs

    def split(
        self,
        content: str,
        metadata: DocumentMetadata,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        actual_chunk_size = chunk_size if chunk_size is not None else self.chunk_size
        actual_chunk_overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap

        original_chunk_size = self.chunk_size
        original_chunk_overlap = self.chunk_overlap
        self.chunk_size = actual_chunk_size
        self.chunk_overlap = actual_chunk_overlap

        try:
            splits = self._split_text(content, self.separator)
            merged_docs = self._merge_splits(splits, self.separator)

            total_chunks = len(merged_docs)
            chunks: List[DocumentChunk] = []

            for index, chunk_content in enumerate(merged_docs):
                chunk_id = str(uuid.uuid4())

                chunk_metadata = DocumentMetadata(
                    source=metadata.source,
                    filename=metadata.filename,
                    file_type=metadata.file_type,
                    file_size=metadata.file_size,
                    created_at=metadata.created_at,
                    chunk_index=index,
                    total_chunks=total_chunks,
                    extra_metadata=metadata.extra_metadata,
                )

                chunk = DocumentChunk(
                    id=chunk_id,
                    content=chunk_content.strip(),
                    metadata=chunk_metadata,
                )
                chunks.append(chunk)

            return chunks
        finally:
            self.chunk_size = original_chunk_size
            self.chunk_overlap = original_chunk_overlap


class RecursiveCharacterTextSplitter(BaseDocumentSplitter):
    def __init__(
        self,
        separators: Optional[List[str]] = None,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP
    ):
        self.separators = separators or ["\n\n", "\n", " ", ""]
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text(self, text: str, separators: List[str]) -> List[str]:
        final_chunks = []
        separator = separators[-1]
        new_separators = []

        for i, _sep in enumerate(separators):
            if _sep == "":
                separator = _sep
                break
            if _sep in text:
                separator = _sep
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator)
        good_splits = []
        for split in splits:
            if len(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged_text = separator.join(good_splits)
                    final_chunks.append(merged_text)
                    good_splits = []
                if new_separators:
                    recursive_chunks = self._split_text(split, new_separators)
                    final_chunks.extend(recursive_chunks)
                else:
                    final_chunks.append(split)

        if good_splits:
            merged_text = separator.join(good_splits)
            final_chunks.append(merged_text)

        return final_chunks

    def _merge_splits(
        self,
        splits: List[str],
        separator: str = ""
    ) -> List[str]:
        docs = []
        current_doc: List[str] = []
        total = 0

        for split in splits:
            if total + len(split) > self.chunk_size:
                if total > self.chunk_size:
                    print(f"Warning: Created a chunk of size {total}, "
                          f"which is longer than the specified {self.chunk_size}")

                if current_doc:
                    docs.append(separator.join(current_doc))

                    while total > self.chunk_overlap or (
                        total + len(split) > self.chunk_size
                        and total > 0
                    ):
                        total -= len(current_doc[0])
                        current_doc = current_doc[1:]

            current_doc.append(split)
            total += len(split)

        if current_doc:
            docs.append(separator.join(current_doc))

        return docs

    def split(
        self,
        content: str,
        metadata: DocumentMetadata,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        actual_chunk_size = chunk_size if chunk_size is not None else self.chunk_size
        actual_chunk_overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap

        original_chunk_size = self.chunk_size
        original_chunk_overlap = self.chunk_overlap
        self.chunk_size = actual_chunk_size
        self.chunk_overlap = actual_chunk_overlap

        try:
            splits = self._split_text(content, self.separators)
            merged_docs = self._merge_splits(splits)

            total_chunks = len(merged_docs)
            chunks: List[DocumentChunk] = []

            for index, chunk_content in enumerate(merged_docs):
                chunk_id = str(uuid.uuid4())

                chunk_metadata = DocumentMetadata(
                    source=metadata.source,
                    filename=metadata.filename,
                    file_type=metadata.file_type,
                    file_size=metadata.file_size,
                    created_at=metadata.created_at,
                    chunk_index=index,
                    total_chunks=total_chunks,
                    extra_metadata=metadata.extra_metadata,
                )

                chunk = DocumentChunk(
                    id=chunk_id,
                    content=chunk_content.strip(),
                    metadata=chunk_metadata,
                )
                chunks.append(chunk)

            return chunks
        finally:
            self.chunk_size = original_chunk_size
            self.chunk_overlap = original_chunk_overlap


class MarkdownTextSplitter(BaseDocumentSplitter):
    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._markdown_separators = [
            "\n# ",
            "\n## ",
            "\n### ",
            "\n#### ",
            "\n##### ",
            "\n###### ",
            "```\n\n",
            "\n\n***\n\n",
            "\n\n---\n\n",
            "\n\n___\n\n",
            "\n\n",
            "\n",
            " ",
            "",
        ]

    def split(
        self,
        content: str,
        metadata: DocumentMetadata,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        splitter = RecursiveCharacterTextSplitter(
            separators=self._markdown_separators,
            chunk_size=chunk_size if chunk_size is not None else self.chunk_size,
            chunk_overlap=chunk_overlap if chunk_overlap is not None else self.chunk_overlap,
        )
        return splitter.split(content, metadata, chunk_size, chunk_overlap)


class DocumentSplitter:
    def __init__(
        self,
        chunk_size: int = settings.CHUNK_SIZE,
        chunk_overlap: int = settings.CHUNK_OVERLAP,
        splitter_type: str = "recursive"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if splitter_type == "character":
            self.splitter = CharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        elif splitter_type == "recursive":
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        elif splitter_type == "markdown":
            self.splitter = MarkdownTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
        else:
            raise ValueError(f"Unknown splitter type: {splitter_type}")

    def split(
        self,
        content: str,
        metadata: DocumentMetadata,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ) -> List[DocumentChunk]:
        if metadata.file_type in ('.md', '.markdown') and not isinstance(self.splitter, MarkdownTextSplitter):
            markdown_splitter = MarkdownTextSplitter(
                chunk_size=chunk_size if chunk_size is not None else self.chunk_size,
                chunk_overlap=chunk_overlap if chunk_overlap is not None else self.chunk_overlap,
            )
            return markdown_splitter.split(content, metadata, chunk_size, chunk_overlap)

        return self.splitter.split(content, metadata, chunk_size, chunk_overlap)
