from typing import Annotated, Sequence, TypedDict, Optional, List, Any
from abc import ABC, abstractmethod
from dataclasses import dataclass
import json

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages

from rag_system.config import settings
from rag_system.models import DocumentChunk, SearchQuery
from rag_system.retriever import RAGRetriever


class RAGAgentState(TypedDict):
    query: str
    search_results: List[DocumentChunk]
    top_k: int
    score_threshold: Optional[float]
    formatted_context: str
    need_retrieval: bool
    messages: Annotated[Sequence[Any], add_messages]


@dataclass
class RAGAgentResponse:
    query: str
    search_results: List[DocumentChunk]
    formatted_context: str
    metadata: dict


class RAGAgent:
    def __init__(self, retriever: Optional[RAGRetriever] = None):
        self.retriever = retriever or RAGRetriever()
        self._workflow = None

    def _retrieve_node(self, state: RAGAgentState) -> RAGAgentState:
        query = state.get("query", "")
        top_k = state.get("top_k", settings.TOP_K_RESULTS)
        score_threshold = state.get("score_threshold", None)

        if not query:
            return {
                **state,
                "search_results": [],
                "formatted_context": "",
                "need_retrieval": False,
            }

        search_results = self.retriever.search(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            include_metadata=True,
            include_embeddings=False,
        )

        formatted_context = self._format_results(search_results)

        return {
            **state,
            "search_results": search_results,
            "formatted_context": formatted_context,
            "need_retrieval": False,
        }

    def _format_results(self, results: List[DocumentChunk]) -> str:
        if not results:
            return ""

        context_parts = []
        for i, result in enumerate(results):
            source_info = ""
            if result.metadata:
                source_info = f"\nSource: {result.metadata.filename}"
                if result.metadata.chunk_index is not None:
                    source_info += f" (Chunk {result.metadata.chunk_index + 1}/{result.metadata.total_chunks})"
                if result.score is not None:
                    source_info += f" | Relevance: {result.score:.4f}"

            context_part = f"--- Document {i + 1} ---{source_info}\nContent: {result.content}\n"
            context_parts.append(context_part)

        return "\n".join(context_parts)

    def _should_continue(self, state: RAGAgentState) -> str:
        need_retrieval = state.get("need_retrieval", False)
        if need_retrieval:
            return "retrieve"
        return END

    def _build_workflow(self):
        if self._workflow is not None:
            return

        workflow = StateGraph(RAGAgentState)

        workflow.add_node("retrieve", self._retrieve_node)

        workflow.set_entry_point("retrieve")

        workflow.add_edge("retrieve", END)

        self._workflow = workflow.compile()

    def search(self, query: str, top_k: int = settings.TOP_K_RESULTS, score_threshold: Optional[float] = None) -> RAGAgentResponse:
        self._build_workflow()

        initial_state: RAGAgentState = {
            "query": query,
            "search_results": [],
            "top_k": top_k,
            "score_threshold": score_threshold,
            "formatted_context": "",
            "need_retrieval": True,
            "messages": [],
        }

        result = self._workflow.invoke(initial_state)

        return RAGAgentResponse(
            query=result["query"],
            search_results=result.get("search_results", []),
            formatted_context=result.get("formatted_context", ""),
            metadata={
                "top_k": top_k,
                "score_threshold": score_threshold,
                "result_count": len(result.get("search_results", [])),
            },
        )

    def batch_search(self, queries: List[str], top_k: int = settings.TOP_K_RESULTS) -> List[RAGAgentResponse]:
        self._build_workflow()

        responses = []
        for query in queries:
            response = self.search(query=query, top_k=top_k)
            responses.append(response)

        return responses

    def get_formatted_context(self, query: str, top_k: int = settings.TOP_K_RESULTS) -> str:
        response = self.search(query=query, top_k=top_k)
        return response.formatted_context

    def get_statistics(self):
        return self.retriever.get_statistics()


class AdvancedRAGAgent:
    def __init__(self, retriever: Optional[RAGRetriever] = None):
        self.retriever = retriever or RAGRetriever()
        self._workflow = None

    def _query_analyzer_node(self, state: RAGAgentState) -> RAGAgentState:
        query = state.get("query", "")

        is_retrieval_needed = bool(query.strip())

        return {
            **state,
            "need_retrieval": is_retrieval_needed,
        }

    def _retrieve_node(self, state: RAGAgentState) -> RAGAgentState:
        query = state.get("query", "")
        top_k = state.get("top_k", settings.TOP_K_RESULTS)
        score_threshold = state.get("score_threshold", None)

        search_results = self.retriever.search(
            query=query,
            top_k=top_k,
            score_threshold=score_threshold,
            include_metadata=True,
            include_embeddings=False,
        )

        formatted_context = self._format_results(search_results)

        return {
            **state,
            "search_results": search_results,
            "formatted_context": formatted_context,
        }

    def _rerank_node(self, state: RAGAgentState) -> RAGAgentState:
        search_results = state.get("search_results", [])
        query = state.get("query", "")

        if not search_results:
            return state

        reranked_results = sorted(
            search_results,
            key=lambda x: x.score if x.score is not None else 0,
            reverse=True
        )

        formatted_context = self._format_results(reranked_results)

        return {
            **state,
            "search_results": reranked_results,
            "formatted_context": formatted_context,
        }

    def _format_results(self, results: List[DocumentChunk]) -> str:
        if not results:
            return ""

        context_parts = []
        for i, result in enumerate(results):
            source_info = ""
            if result.metadata:
                source_info = f"\nSource: {result.metadata.filename}"
                if result.metadata.chunk_index is not None:
                    source_info += f" (Chunk {result.metadata.chunk_index + 1}/{result.metadata.total_chunks})"
                if result.score is not None:
                    source_info += f" | Relevance: {result.score:.4f}"

            context_part = f"--- Document {i + 1} ---{source_info}\nContent: {result.content}\n"
            context_parts.append(context_part)

        return "\n".join(context_parts)

    def _route_after_retrieval(self, state: RAGAgentState) -> str:
        search_results = state.get("search_results", [])

        if search_results:
            return "rerank"
        return END

    def _build_workflow(self):
        if self._workflow is not None:
            return

        workflow = StateGraph(RAGAgentState)

        workflow.add_node("analyze_query", self._query_analyzer_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("rerank", self._rerank_node)

        workflow.set_entry_point("analyze_query")

        def should_retrieve(state: RAGAgentState) -> str:
            if state.get("need_retrieval", False):
                return "retrieve"
            return END

        workflow.add_conditional_edges(
            "analyze_query",
            should_retrieve,
            {
                "retrieve": "retrieve",
                END: END,
            },
        )

        workflow.add_conditional_edges(
            "retrieve",
            self._route_after_retrieval,
            {
                "rerank": "rerank",
                END: END,
            },
        )

        workflow.add_edge("rerank", END)

        self._workflow = workflow.compile()

    def search(self, query: str, top_k: int = settings.TOP_K_RESULTS, score_threshold: Optional[float] = None) -> RAGAgentResponse:
        self._build_workflow()

        initial_state: RAGAgentState = {
            "query": query,
            "search_results": [],
            "top_k": top_k,
            "score_threshold": score_threshold,
            "formatted_context": "",
            "need_retrieval": True,
            "messages": [],
        }

        result = self._workflow.invoke(initial_state)

        return RAGAgentResponse(
            query=result["query"],
            search_results=result.get("search_results", []),
            formatted_context=result.get("formatted_context", ""),
            metadata={
                "top_k": top_k,
                "score_threshold": score_threshold,
                "result_count": len(result.get("search_results", [])),
                "pipeline": "analyze -> retrieve -> rerank",
            },
        )

    def get_workflow_graph(self) -> str:
        self._build_workflow()
        try:
            return self._workflow.get_graph().draw_mermaid()
        except Exception:
            return "Graph visualization not available"
