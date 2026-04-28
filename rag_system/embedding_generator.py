import time
import asyncio
from typing import List, Optional, Union
from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np

from rag_system.config import settings


@dataclass
class EmbeddingResult:
    text: str
    embedding: List[float]
    token_count: Optional[int] = None


class BaseEmbeddingGenerator(ABC):
    @abstractmethod
    def embed(self, text: str) -> EmbeddingResult:
        pass

    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        pass

    @abstractmethod
    async def aembed(self, text: str) -> EmbeddingResult:
        pass

    @abstractmethod
    async def aembed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        pass


class OpenAIEmbeddingGenerator(BaseEmbeddingGenerator):
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        batch_size: int = 100,
        max_retries: int = 3,
        retry_delay: float = 1.0
    ):
        self.api_key = api_key or settings.OPENAI_API_KEY
        self.api_base = api_base or settings.OPENAI_API_BASE
        self.model = model or settings.EMBEDDING_MODEL
        self.dimensions = dimensions or settings.EMBEDDING_DIMENSIONS
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        if not self.api_key:
            raise ValueError("OpenAI API key is required. Set OPENAI_API_KEY environment variable.")

        self._client = None
        self._async_client = None

    def _get_client(self):
        if self._client is None:
            import openai
            self._client = openai.OpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
            )
        return self._client

    def _get_async_client(self):
        if self._async_client is None:
            import openai
            self._async_client = openai.AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.api_base,
            )
        return self._async_client

    def _embed_with_retry(
        self,
        texts: List[str],
        is_async: bool = False
    ) -> Union[List[EmbeddingResult], asyncio.Future]:
        import openai

        last_error = None
        for attempt in range(self.max_retries):
            try:
                if is_async:
                    return self._async_embed_batch_internal(texts)
                else:
                    return self._sync_embed_batch_internal(texts)
            except openai.RateLimitError as e:
                last_error = e
                wait_time = self.retry_delay * (2 ** attempt)
                print(f"Rate limit error, retrying in {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                time.sleep(wait_time)
            except openai.APIError as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = self.retry_delay * (2 ** attempt)
                    print(f"API error, retrying in {wait_time}s... (attempt {attempt + 1}/{self.max_retries})")
                    time.sleep(wait_time)
                else:
                    raise
            except Exception as e:
                last_error = e
                raise

        raise last_error

    def _sync_embed_batch_internal(self, texts: List[str]) -> List[EmbeddingResult]:
        client = self._get_client()
        response = client.embeddings.create(
            input=texts,
            model=self.model,
        )

        results = []
        for i, embedding in enumerate(response.data):
            results.append(EmbeddingResult(
                text=texts[i],
                embedding=embedding.embedding,
                token_count=response.usage.total_tokens if response.usage else None,
            ))
        return results

    async def _async_embed_batch_internal(self, texts: List[str]) -> List[EmbeddingResult]:
        client = self._get_async_client()
        response = await client.embeddings.create(
            input=texts,
            model=self.model,
        )

        results = []
        for i, embedding in enumerate(response.data):
            results.append(EmbeddingResult(
                text=texts[i],
                embedding=embedding.embedding,
                token_count=response.usage.total_tokens if response.usage else None,
            ))
        return results

    def embed(self, text: str) -> EmbeddingResult:
        results = self.embed_batch([text])
        return results[0]

    def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        if not texts:
            return []

        all_results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            results = self._embed_with_retry(batch, is_async=False)
            all_results.extend(results)

        return all_results

    async def aembed(self, text: str) -> EmbeddingResult:
        results = await self.aembed_batch([text])
        return results[0]

    async def aembed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        if not texts:
            return []

        all_results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            results = await self._async_embed_batch_internal(batch)
            all_results.extend(results)

        return all_results

    def get_embedding_dimensions(self) -> int:
        return self.dimensions


class EmbeddingGenerator:
    def __init__(
        self,
        provider: str = "openai",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        dimensions: Optional[int] = None,
        **kwargs
    ):
        self.provider = provider.lower()

        if self.provider == "openai":
            self._generator = OpenAIEmbeddingGenerator(
                api_key=api_key,
                api_base=api_base,
                model=model,
                dimensions=dimensions,
                **kwargs
            )
        else:
            raise ValueError(f"Unsupported embedding provider: {provider}")

    def embed(self, text: str) -> EmbeddingResult:
        return self._generator.embed(text)

    def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        return self._generator.embed_batch(texts)

    async def aembed(self, text: str) -> EmbeddingResult:
        return await self._generator.aembed(text)

    async def aembed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        return await self._generator.aembed_batch(texts)

    def get_embedding_dimensions(self) -> int:
        return self._generator.get_embedding_dimensions()

    def embed_chunks(self, chunks: List["DocumentChunk"]) -> List["DocumentChunk"]:
        from rag_system.models import DocumentChunk

        if not chunks:
            return chunks

        texts = [chunk.content for chunk in chunks]
        results = self.embed_batch(texts)

        for i, result in enumerate(results):
            chunks[i].embedding = result.embedding

        return chunks

    async def aembed_chunks(self, chunks: List["DocumentChunk"]) -> List["DocumentChunk"]:
        from rag_system.models import DocumentChunk

        if not chunks:
            return chunks

        texts = [chunk.content for chunk in chunks]
        results = await self.aembed_batch(texts)

        for i, result in enumerate(results):
            chunks[i].embedding = result.embedding

        return chunks
