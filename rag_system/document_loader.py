import os
from pathlib import Path
from typing import List, Optional, Dict, Any
from abc import ABC, abstractmethod
from datetime import datetime
import uuid

from rag_system.config import settings
from rag_system.models import DocumentChunk, DocumentMetadata


class BaseDocumentLoader(ABC):
    @abstractmethod
    def load(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        pass

    @abstractmethod
    def can_load(self, file_path: str) -> bool:
        pass


class MarkdownLoader(BaseDocumentLoader):
    def can_load(self, file_path: str) -> bool:
        return file_path.endswith(('.md', '.markdown'))

    def load(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content, {}


class TextLoader(BaseDocumentLoader):
    def can_load(self, file_path: str) -> bool:
        return file_path.endswith('.txt')

    def load(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return content, {}


class PDFLoader(BaseDocumentLoader):
    def can_load(self, file_path: str) -> bool:
        return file_path.endswith('.pdf')

    def load(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        try:
            import PyPDF2
            content_parts = []
            metadata = {}

            with open(file_path, 'rb') as f:
                reader = PyPDF2.PdfReader(f)
                total_pages = len(reader.pages)

                if reader.metadata:
                    metadata['pdf_title'] = reader.metadata.get('/Title', '')
                    metadata['pdf_author'] = reader.metadata.get('/Author', '')
                    metadata['pdf_subject'] = reader.metadata.get('/Subject', '')
                    metadata['total_pages'] = total_pages

                for page_num in range(total_pages):
                    page = reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        content_parts.append(f"--- Page {page_num + 1} ---\n{page_text}")

            content = '\n\n'.join(content_parts)
            return content, metadata
        except ImportError:
            raise ImportError(
                "PyPDF2 is required for PDF loading. Install with: pip install PyPDF2"
            )


class WordLoader(BaseDocumentLoader):
    def can_load(self, file_path: str) -> bool:
        return file_path.endswith(('.doc', '.docx'))

    def load(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        try:
            from docx import Document
            doc = Document(file_path)

            content_parts = []
            metadata = {}

            core_properties = doc.core_properties
            if core_properties:
                metadata['word_title'] = core_properties.title or ''
                metadata['word_author'] = core_properties.author or ''
                metadata['word_subject'] = core_properties.subject or ''
                metadata['word_keywords'] = core_properties.keywords or ''
                if core_properties.created:
                    metadata['word_created'] = core_properties.created.isoformat()

            for para in doc.paragraphs:
                if para.text.strip():
                    content_parts.append(para.text)

            for table in doc.tables:
                table_content = []
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells]
                    table_content.append(' | '.join(row_cells))
                if table_content:
                    content_parts.append('\n'.join(table_content))

            content = '\n\n'.join(content_parts)
            return content, metadata
        except ImportError:
            raise ImportError(
                "python-docx is required for Word document loading. Install with: pip install python-docx"
            )


class DocumentLoader:
    def __init__(self):
        self.loaders: List[BaseDocumentLoader] = [
            MarkdownLoader(),
            TextLoader(),
            PDFLoader(),
            WordLoader(),
        ]

    def load(self, file_path: str) -> tuple[str, DocumentMetadata]:
        file_path = str(Path(file_path).absolute())

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        file_size = os.path.getsize(file_path)
        if file_size > settings.MAX_FILE_SIZE:
            raise ValueError(
                f"File size ({file_size} bytes) exceeds maximum allowed size ({settings.MAX_FILE_SIZE} bytes)"
            )

        path = Path(file_path)
        filename = path.name
        file_type = path.suffix.lower()

        loader = self._get_loader(file_path)
        if not loader:
            raise ValueError(
                f"Unsupported file type: {file_type}. "
                f"Supported types: {settings.SUPPORTED_DOCUMENT_TYPES}"
            )

        content, extra_metadata = loader.load(file_path)

        metadata = DocumentMetadata(
            source=file_path,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            extra_metadata=extra_metadata,
        )

        return content, metadata

    def _get_loader(self, file_path: str) -> Optional[BaseDocumentLoader]:
        for loader in self.loaders:
            if loader.can_load(file_path):
                return loader
        return None

    def is_supported(self, file_path: str) -> bool:
        return self._get_loader(file_path) is not None

    def load_directory(
        self,
        directory_path: str,
        recursive: bool = False,
        exclude_patterns: Optional[List[str]] = None
    ) -> List[tuple[str, DocumentMetadata]]:
        directory_path = Path(directory_path).absolute()

        if not directory_path.exists():
            raise FileNotFoundError(f"Directory not found: {directory_path}")

        if not directory_path.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory_path}")

        exclude_patterns = exclude_patterns or []
        loaded_documents = []

        glob_pattern = "**/*" if recursive else "*"

        for file_path in directory_path.glob(glob_pattern):
            if file_path.is_file():
                should_exclude = any(
                    file_path.match(pattern) for pattern in exclude_patterns
                )
                if should_exclude:
                    continue

                if self.is_supported(str(file_path)):
                    try:
                        content, metadata = self.load(str(file_path))
                        loaded_documents.append((content, metadata))
                    except Exception as e:
                        print(f"Warning: Failed to load {file_path}: {e}")
                        continue

        return loaded_documents
