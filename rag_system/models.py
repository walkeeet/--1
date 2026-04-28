from datetime import datetime
from typing import List, Optional, Any, Dict
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    source: str = Field(..., description="文档来源路径")
    filename: str = Field(..., description="文件名")
    file_type: str = Field(..., description="文件类型")
    file_size: int = Field(..., description="文件大小（字节）")
    created_at: datetime = Field(default_factory=datetime.now, description="创建时间")
    chunk_index: int = Field(0, description="文档块索引")
    total_chunks: int = Field(0, description="总文档块数")
    extra_metadata: Dict[str, Any] = Field(default_factory=dict, description="额外元数据")


class DocumentChunk(BaseModel):
    id: str = Field(..., description="文档块唯一ID")
    content: str = Field(..., description="文档块内容")
    metadata: DocumentMetadata = Field(..., description="元数据")
    embedding: Optional[List[float]] = Field(None, description="嵌入向量")
    score: Optional[float] = Field(None, description="相似度得分")


class SearchQuery(BaseModel):
    query: str = Field(..., description="查询文本")
    top_k: int = Field(5, ge=1, le=50, description="返回结果数量")
    score_threshold: Optional[float] = Field(None, ge=0, le=1, description="相似度阈值")
    include_metadata: bool = Field(True, description="是否包含元数据")
    include_embeddings: bool = Field(False, description="是否包含嵌入向量")


class SearchResult(BaseModel):
    id: str = Field(..., description="文档块ID")
    content: str = Field(..., description="文档块内容")
    score: float = Field(..., description="相似度得分")
    metadata: Optional[DocumentMetadata] = Field(None, description="元数据")
    embedding: Optional[List[float]] = Field(None, description="嵌入向量")


class SearchResponse(BaseModel):
    query: str = Field(..., description="原始查询")
    top_k: int = Field(..., description="请求的结果数量")
    actual_count: int = Field(..., description="实际返回结果数量")
    results: List[SearchResult] = Field(..., description="检索结果列表")
    search_time_ms: float = Field(..., description="搜索耗时（毫秒）")


class IndexDocumentRequest(BaseModel):
    file_path: str = Field(..., description="文档文件路径")
    chunk_size: Optional[int] = Field(None, description="文档块大小，默认使用配置值")
    chunk_overlap: Optional[int] = Field(None, description="文档块重叠，默认使用配置值")
    extra_metadata: Optional[Dict[str, Any]] = Field(None, description="额外元数据")


class IndexDocumentResponse(BaseModel):
    document_id: str = Field(..., description="文档唯一ID")
    filename: str = Field(..., description="文件名")
    total_chunks: int = Field(..., description="创建的文档块数量")
    status: str = Field(..., description="索引状态")
    message: str = Field(..., description="状态消息")


class DeleteDocumentRequest(BaseModel):
    document_id: str = Field(..., description="文档ID")


class DeleteDocumentResponse(BaseModel):
    success: bool = Field(..., description="是否成功")
    message: str = Field(..., description="状态消息")


class IndexStatistics(BaseModel):
    total_documents: int = Field(..., description="总文档数")
    total_chunks: int = Field(..., description="总文档块数")
    index_size_bytes: int = Field(..., description="索引大小（字节）")
    last_indexed_at: Optional[datetime] = Field(None, description="最后索引时间")
