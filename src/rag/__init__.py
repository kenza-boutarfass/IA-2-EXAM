"""Module RAG Historique & Prompt Engineering (F6 à F8, C6)."""

from src.rag.corpus import (
    CorpusDocumentMeta,
    DocumentChunk,
    chunk_corpus_documents,
    load_corpus_inventory,
    save_corpus_inventory,
    split_document_into_sections,
)
from src.rag.evaluation import (
    RetrievalEvalQuestion,
    evaluate_retrieval_recall_at_k,
    load_retrieval_eval_questions,
)
from src.rag.retriever import (
    DEFAULT_EMBEDDING_MODEL,
    EmbeddingBackend,
    HybridFAISSRetriever,
    RetrievedPassage,
    SentenceTransformerBackend,
)

__all__ = [
    "CorpusDocumentMeta",
    "DEFAULT_EMBEDDING_MODEL",
    "DocumentChunk",
    "EmbeddingBackend",
    "HybridFAISSRetriever",
    "RetrievalEvalQuestion",
    "RetrievedPassage",
    "SentenceTransformerBackend",
    "chunk_corpus_documents",
    "evaluate_retrieval_recall_at_k",
    "load_corpus_inventory",
    "load_retrieval_eval_questions",
    "save_corpus_inventory",
    "split_document_into_sections",
]
