# RAG Question Answering System

一个基于RAG（Retrieval-Augmented Generation）技术的智能问答系统，用于构建企业内部文档知识库。

## 功能特性

### 核心功能
- **文档加载**：支持 Markdown、PDF、Word、Text 等多种文档格式
- **文档切分**：智能文本切分，支持按语义边界分割
- **Embedding 生成**：集成 OpenAI Embedding API（支持兼容接口）
- **向量存储**：使用 FAISS 本地向量数据库进行高效存储和检索
- **语义检索**：支持 Top-K 语义相似度检索
- **LangGraph 集成**：可扩展的检索工作流编排

### 技术栈
- **Python**: 3.10+
- **Web Framework**: FastAPI
- **Embedding**: OpenAI API (兼容接口)
- **Vector Database**: FAISS
- **Workflow**: LangGraph
- **文档解析**: PyPDF2, python-docx

## 项目结构

```
rag_system/
├── __init__.py              # 包初始化
├── config.py                # 配置管理
├── models.py                # 数据模型定义
├── document_loader.py       # 文档加载器
├── document_splitter.py     # 文档切分器
├── embedding_generator.py   # Embedding 生成器
├── vector_store.py          # FAISS 向量存储
├── retriever.py             # 检索器接口
├── langgraph_integration.py # LangGraph 集成
└── main.py                  # FastAPI 应用入口

requirements.txt             # 依赖清单
.env.example                 # 环境变量示例
README.md                    # 本文档
```

## 快速开始

### 1. 环境准备

确保已安装 Python 3.10 或更高版本。

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

复制 `.env.example` 文件为 `.env` 并填写相关配置：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```env
# OpenAI 配置
OPENAI_API_KEY=your-openai-api-key-here
OPENAI_API_BASE=https://api.openai.com/v1

# Embedding 配置
EMBEDDING_MODEL=text-embedding-ada-002
EMBEDDING_DIMENSIONS=1536

# 文档切分配置
CHUNK_SIZE=1000
CHUNK_OVERLAP=200

# FAISS 配置
FAISS_INDEX_PATH=./data/faiss_index
FAISS_INDEX_NAME=knowledge_base

# 检索配置
TOP_K_RESULTS=5
SIMILARITY_THRESHOLD=0.7

# 文件大小限制（50MB）
MAX_FILE_SIZE=52428800
```

### 4. 启动服务

```bash
uvicorn rag_system.main:app --host 0.0.0.0 --port 8000 --reload
```

服务启动后，访问以下地址：
- API 文档: http://localhost:8000/docs
- 健康检查: http://localhost:8000/health

## 使用指南

### API 接口文档

#### 健康检查
```http
GET /health
```

检查系统健康状态和索引统计信息。

#### 语义检索
```http
POST /api/v1/search
```

基于语义相似度检索相关文档。

**请求体:**
```json
{
  "query": "如何配置用户权限？",
  "top_k": 5,
  "score_threshold": 0.7,
  "include_metadata": true,
  "include_embeddings": false
}
```

**响应:**
```json
{
  "query": "如何配置用户权限？",
  "top_k": 5,
  "actual_count": 3,
  "results": [
    {
      "id": "uuid-1",
      "content": "用户权限配置步骤...",
      "score": 0.923,
      "metadata": {
        "filename": "权限管理.md",
        "file_type": ".md",
        "chunk_index": 0
      }
    }
  ],
  "search_time_ms": 45.23
}
```

#### 使用 LangGraph 检索
```http
POST /api/v1/search/langgraph
```

使用 LangGraph 工作流进行检索，支持高级管道处理。

**查询参数:**
- `query`: 查询文本（请求体）
- `top_k`: 返回结果数量
- `score_threshold`: 相似度阈值
- `use_advanced`: 是否使用高级管道（包含重新排序）

#### 索引单个文档
```http
POST /api/v1/index
```

索引指定路径的文档文件。

**请求体:**
```json
{
  "file_path": "/path/to/document.md",
  "chunk_size": 1000,
  "chunk_overlap": 200,
  "extra_metadata": {
    "department": "技术部",
    "version": "1.0"
  }
}
```

#### 上传并索引文档
```http
POST /api/v1/index/upload
```

通过文件上传方式索引文档。

**查询参数:**
- `chunk_size`: 文档块大小（可选）
- `chunk_overlap`: 文档块重叠（可选）

**请求体:**
- `file`: 上传的文件

#### 索引整个目录
```http
POST /api/v1/index/directory
```

批量索引指定目录下的所有支持的文档。

**请求体:**
```json
{
  "directory_path": "/path/to/documents",
  "recursive": true,
  "chunk_size": 1000,
  "chunk_overlap": 200
}
```

#### 列出已索引文档
```http
GET /api/v1/documents
```

获取所有已索引的文档路径列表。

#### 删除文档
```http
DELETE /api/v1/documents
```

从索引中删除指定文档及其所有相关块。

**请求体:**
```json
{
  "document_id": "/path/to/document.md"
}
```

#### 获取统计信息
```http
GET /api/v1/statistics
```

获取索引的统计信息，包括文档数量、块数量、索引大小等。

#### 保存索引
```http
POST /api/v1/index/save
```

手动触发索引持久化到磁盘。

#### 清空索引
```http
DELETE /api/v1/index
```

**警告**: 此操作将清空所有索引数据！

## 模块说明

### 1. 文档加载器 (document_loader.py)

支持的文档类型：
- **Markdown** (`.md`, `.markdown`)
- **PDF** (`.pdf`) - 使用 PyPDF2 解析
- **Word** (`.doc`, `.docx`) - 使用 python-docx 解析
- **纯文本** (`.txt`)

使用示例：
```python
from rag_system.document_loader import DocumentLoader

loader = DocumentLoader()

# 加载单个文档
content, metadata = loader.load("/path/to/document.pdf")

# 加载整个目录
documents = loader.load_directory(
    "/path/to/docs",
    recursive=True,
    exclude_patterns=["*.tmp"]
)
```

### 2. 文档切分器 (document_splitter.py)

提供多种切分策略：

- **RecursiveCharacterTextSplitter**（默认）：按语义边界递归切分
- **CharacterTextSplitter**：按字符数切分
- **MarkdownTextSplitter**：Markdown 专用切分器

使用示例：
```python
from rag_system.document_splitter import DocumentSplitter

splitter = DocumentSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    splitter_type="recursive"  # character, recursive, markdown
)

chunks = splitter.split(content, metadata)
```

### 3. Embedding 生成器 (embedding_generator.py)

基于 OpenAI Embedding API，支持：
- 单文本和批量 Embedding 生成
- 同步和异步 API
- 自动重试和错误处理
- 兼容 OpenAI 接口的第三方服务

使用示例：
```python
from rag_system.embedding_generator import EmbeddingGenerator

generator = EmbeddingGenerator(
    provider="openai",
    api_key="your-key",
    model="text-embedding-ada-002"
)

# 单文本
result = generator.embed("文本内容")
embedding = result.embedding

# 批量
results = generator.embed_batch(["文本1", "文本2"])

# 异步
result = await generator.aembed("文本内容")
```

### 4. 向量存储 (vector_store.py)

使用 FAISS 进行向量存储和检索：
- 支持 FlatL2 和 IVFFlat 索引
- 索引持久化存储
- 相似度搜索
- 文档管理

使用示例：
```python
from rag_system.vector_store import FAISSVectorStore

store = FAISSVectorStore(
    index_path="./data/faiss_index",
    index_name="knowledge_base",
    use_ivf_index=False  # 小数据集使用 FlatL2
)

# 添加文档块
store.add_chunks(chunks_with_embeddings)

# 检索
results = store.search(
    query_embedding=embedding,
    top_k=5,
    score_threshold=0.7
)

# 获取统计
stats = store.get_statistics()
```

### 5. 检索器 (retriever.py)

整合所有模块的高级接口：

```python
from rag_system.retriever import RAGRetriever

retriever = RAGRetriever()

# 索引文档
document_id = retriever.index_document("/path/to/doc.md")

# 检索
results = retriever.search(
    query="用户问题",
    top_k=5
)

# 批量索引目录
retriever.index_directory("/path/to/docs", recursive=True)
```

### 6. LangGraph 集成 (langgraph_integration.py)

使用 LangGraph 编排检索工作流：

#### 基础 RAG Agent
```python
from rag_system.langgraph_integration import RAGAgent

agent = RAGAgent()

response = agent.search(
    query="如何配置系统？",
    top_k=5
)

print(response.formatted_context)  # 格式化的上下文
print(response.search_results)      # 原始结果列表
```

#### 高级 RAG Agent（带重排序）
```python
from rag_system.langgraph_integration import AdvancedRAGAgent

agent = AdvancedRAGAgent()

response = agent.search(
    query="如何配置系统？",
    top_k=5
)

# 获取工作流可视化
graph_mermaid = agent.get_workflow_graph()
```

## 高级用法

### 自定义 Embedding 端点

如果使用 OpenAI 兼容的第三方服务（如本地部署的模型）：

```env
OPENAI_API_KEY=your-key
OPENAI_API_BASE=http://localhost:8080/v1
EMBEDDING_MODEL=your-custom-model
```

### 使用 IVFFlat 索引

对于大规模数据集（超过 10000 个向量），建议使用 IVFFlat 索引：

```python
from rag_system.vector_store import FAISSVectorStore

store = FAISSVectorStore(
    use_ivf_index=True,
    nlist=100  # 聚类数量
)
```

### 批量索引优化

对于大量文档，建议使用批量处理：

```python
from rag_system.retriever import RAGRetriever

retriever = RAGRetriever()

# 一次性索引整个目录
indexed = retriever.index_directory(
    "/path/to/large_corpus",
    recursive=True,
    chunk_size=1000,
    chunk_overlap=200
)

print(f"已索引 {len(indexed)} 个文档")
```

## 性能优化建议

### 1. 文档切分优化
- 根据文档类型调整 `CHUNK_SIZE`
- 代码文档建议较小的块（500-800）
- 业务文档可以使用较大的块（1000-1500）

### 2. Embedding 批量处理
- 使用 `embed_batch` 方法批量生成 Embedding
- 调整 `batch_size` 以优化 API 调用效率

### 3. FAISS 索引优化
- 小规模数据 (< 10k)：使用 FlatL2
- 中等规模 (10k-1M)：使用 IVFFlat
- 大规模 (> 1M)：考虑使用 IVFPQ 或其他量化索引

### 4. 内存管理
- 定期调用 `save_index()` 持久化
- 大索引考虑分块存储

## 故障排除

### 常见问题

**Q: 启动时提示 "OpenAI API key is required"**
A: 确保已在 `.env` 文件中设置正确的 `OPENAI_API_KEY`

**Q: PDF 文档解析失败**
A: 确保 PDF 文件未加密，且 PyPDF2 已正确安装

**Q: FAISS 索引加载失败**
A: 检查索引文件是否存在，或尝试删除索引目录重新创建

**Q: 检索结果为空**
A: 
1. 确认文档已正确索引
2. 检查 `score_threshold` 设置是否过高
3. 验证 Embedding 模型是否一致

### 日志调试

查看 API 服务器的详细日志以调试问题：

```bash
uvicorn rag_system.main:app --host 0.0.0.0 --port 8000 --log-level debug
```

## 扩展开发

### 添加新的文档加载器

继承 `BaseDocumentLoader` 并实现 `load` 和 `can_load` 方法：

```python
from rag_system.document_loader import BaseDocumentLoader

class ExcelLoader(BaseDocumentLoader):
    def can_load(self, file_path: str) -> bool:
        return file_path.endswith(('.xlsx', '.xls'))
    
    def load(self, file_path: str) -> tuple[str, dict]:
        # 实现 Excel 解析逻辑
        content = "..."
        metadata = {}
        return content, metadata
```

然后在 `DocumentLoader` 中注册新的加载器。

### 自定义检索管道

使用 LangGraph 创建自定义工作流：

```python
from langgraph.graph import StateGraph
from rag_system.langgraph_integration import RAGAgentState

class CustomRAGAgent:
    def __init__(self, retriever):
        self.retriever = retriever
        self._build_workflow()
    
    def _build_workflow(self):
        workflow = StateGraph(RAGAgentState)
        
        # 添加自定义节点
        workflow.add_node("query_expansion", self._expand_query)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("rerank", self._rerank)
        
        # 编排工作流
        workflow.set_entry_point("query_expansion")
        workflow.add_edge("query_expansion", "retrieve")
        workflow.add_edge("retrieve", "rerank")
        workflow.add_edge("rerank", END)
        
        self._workflow = workflow.compile()
```

## 许可证

请参阅项目的 LICENSE 文件。

## 贡献

欢迎提交 Issue 和 Pull Request！

---

## 更新日志

### v1.0.0 (2026-04-28)
- 初始版本发布
- 支持 Markdown、PDF、Word 文档加载
- 集成 OpenAI Embedding API
- FAISS 向量数据库支持
- LangGraph 工作流集成
- FastAPI REST API 接口
