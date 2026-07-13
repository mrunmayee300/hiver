"""RAG package exports."""

from rag.pipeline import EmailRAGPipeline, PipelineResult
from rag.retriever import EmailRetriever, construct_context

__all__ = [
    "EmailRetriever",
    "EmailRAGPipeline",
    "PipelineResult",
    "construct_context",
]
