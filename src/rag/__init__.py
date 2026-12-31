"""Module RAG Historique & Prompt Engineering (F6 à F8, C6, C11)."""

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
from src.rag.generator import (
    INFORMATION_NOT_FOUND_MSG,
    RAGAnswer,
    RAGGenerator,
    analyze_passages_prudence,
)
from src.rag.llm_client import LLMClient, LLMResponse, LLMUnavailableError, OllamaClient
from src.rag.prompts import (
    PROMPT_STRATEGIES,
    PromptStrategySpec,
    build_rag_prompts,
    detect_prompt_injection,
    sanitize_untrusted_text,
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
    "INFORMATION_NOT_FOUND_MSG",
    "LLMClient",
    "LLMResponse",
    "LLMUnavailableError",
    "OllamaClient",
    "PROMPT_STRATEGIES",
    "PromptStrategySpec",
    "RAGAnswer",
    "RAGGenerator",
    "RetrievalEvalQuestion",
    "RetrievedPassage",
    "SentenceTransformerBackend",
    "analyze_passages_prudence",
    "build_rag_prompts",
    "chunk_corpus_documents",
    "detect_prompt_injection",
    "evaluate_retrieval_recall_at_k",
    "load_corpus_inventory",
    "load_retrieval_eval_questions",
    "sanitize_untrusted_text",
    "save_corpus_inventory",
    "split_document_into_sections",
]
