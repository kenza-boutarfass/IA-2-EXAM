"""Moteur de recherche hybride Dense (FAISS + multilingual-e5-small) + Lexical (BM25) (F6, C1, C6).

Pourquoi un retrieval hybride Dense + BM25 avec fusion pondérée ?
- Les embeddings denses (`intfloat/multilingual-e5-small`, gratuit et léger) capturent la sémantique
  en français ("qui a construit la plus ancienne université ?").
- BM25 capture exactement les noms propres et graphies patrimoniales de Fès (*Al Quaraouiyine*,
  *Bou Inania*, *Chouara*, *Moulay Idriss II*, *Bab Boujloud*, *Dar al-Magana*, *Nejjarine*).
- La combinaison améliore nettement le Rappel@5 (objectif >= 0,80 sur 40 questions) tout en restant
  ultra-rapide (< 0,15 s par requête sur CPU local, conforme à `C8` < 30 s).
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import faiss
import numpy as np

from src.rag.corpus import DocumentChunk

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"

FRENCH_STOPWORDS = frozenset(
    {
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "a", "au", "aux",
        "en", "dans", "sur", "par", "pour", "avec", "sans", "est", "sont", "ete", "etre", "qui",
        "que", "quoi", "quel", "quelle", "quels", "quelles", "comment", "combien", "ou", "quand",
        "ce", "cet", "cette", "ces", "son", "sa", "ses", "leur", "leurs", "il", "elle", "on", "se",
        "plus", "tres", "fait", "faire", "peut", "faut", "entre", "vers", "sous", "chez",
    }
)


def normalize_tokens(text: str) -> List[str]:
    """Normalise en minuscules sans accents et extrait les tokens utiles pour BM25."""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()
    raw_tokens = re.findall(r"[a-z0-9]+", ascii_text)
    return [tok for tok in raw_tokens if len(tok) > 1 and tok not in FRENCH_STOPWORDS]


class EmbeddingBackend(Protocol):
    """Interface abstraite d'encodeur vectoriel (permet des tests rapides sans téléchargement réseau)."""

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        ...

    def encode_query(self, query: str) -> np.ndarray:
        ...


class SentenceTransformerBackend:
    """Encodeur dense gratuit Hugging Face (`intfloat/multilingual-e5-small` par défaut)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._is_e5 = "e5" in model_name.lower()
        self._model = SentenceTransformer(model_name, device="cpu")

    def encode_passages(self, texts: Sequence[str]) -> np.ndarray:
        formatted = [f"passage: {t}" for t in texts] if self._is_e5 else list(texts)
        emb = self._model.encode(formatted, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        formatted = f"query: {query}" if self._is_e5 else query
        emb = self._model.encode([formatted], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(emb, dtype=np.float32)


@dataclass(frozen=True)
class RetrievedPassage:
    """Passage historique retourné par le retriever avec score et référence complète (`F6`, `F7`)."""

    rank: int
    score: float
    dense_score: float
    lexical_score: float
    chunk: DocumentChunk


class _BM25Index:
    """Implémentation légère et déterministe de Okapi BM25 en Python/NumPy pur."""

    def __init__(self, corpus_texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[List[str]] = [normalize_tokens(t) for t in corpus_texts]
        self.doc_freqs: List[Counter[str]] = [Counter(toks) for toks in self.doc_tokens]
        self.doc_lens = np.asarray([len(toks) for toks in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(self.doc_lens.mean()) if len(self.doc_lens) > 0 else 1.0
        self.n_docs = len(corpus_texts)

        df: Counter[str] = Counter()
        for counts in self.doc_freqs:
            for term in counts:
                df[term] += 1
        self.idf: Dict[str, float] = {
            term: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = normalize_tokens(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_tokens or self.n_docs == 0:
            return scores

        for idx, counts in enumerate(self.doc_freqs):
            dl = float(self.doc_lens[idx])
            norm_denom = self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, self.avgdl)))
            s = 0.0
            for tok in q_tokens:
                tf = counts.get(tok, 0)
                if tf > 0:
                    idf = self.idf.get(tok, 0.0)
                    s += idf * (tf * (self.k1 + 1.0)) / (tf + norm_denom)
            scores[idx] = s
        return scores


class HybridFAISSRetriever:
    """Index vectoriel FAISS + BM25 pour le corpus historique de Fès (`F6`, `C6`)."""

    def __init__(
        self,
        chunks: Sequence[DocumentChunk],
        embeddings: np.ndarray,
        backend: Optional[EmbeddingBackend] = None,
        dense_weight: float = 0.65,
    ) -> None:
        if len(chunks) == 0:
            raise ValueError("Impossible de créer un index RAG vide.")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
            raise ValueError("Dimensions des embeddings incompatibles avec le nombre de chunks.")

        self.chunks: List[DocumentChunk] = list(chunks)
        self.backend = backend
        self.dense_weight = float(dense_weight)

        emb_f32 = np.ascontiguousarray(embeddings, dtype=np.float32)
        faiss.normalize_L2(emb_f32)
        self.dim = int(emb_f32.shape[1])
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(emb_f32)

        # On enrichit le texte BM25 avec le titre et la section pour booster le rappel sur les noms de monuments
        bm25_corpus = [f"{c.title} {c.section} {c.text}" for c in self.chunks]
        self._bm25 = _BM25Index(bm25_corpus)

    @classmethod
    def build_from_chunks(
        cls,
        chunks: Sequence[DocumentChunk],
        backend: Optional[EmbeddingBackend] = None,
        dense_weight: float = 0.65,
    ) -> "HybridFAISSRetriever":
        active_backend = backend or SentenceTransformerBackend()
        passage_texts = [f"{c.title} — {c.section} : {c.text}" for c in chunks]
        embeddings = active_backend.encode_passages(passage_texts)
        return cls(chunks=chunks, embeddings=embeddings, backend=active_backend, dense_weight=dense_weight)

    def save(self, store_dir: Path) -> None:
        """Persiste l'index FAISS binaire et les métadonnées des chunks (ignorés par Git)."""
        store_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(store_dir / "fes_corpus.faiss"))
        chunks_payload = [asdict(c) for c in self.chunks]
        (store_dir / "fes_chunks.json").write_text(
            json.dumps(chunks_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    @classmethod
    def load(
        cls,
        store_dir: Path,
        backend: Optional[EmbeddingBackend] = None,
        dense_weight: float = 0.65,
    ) -> "HybridFAISSRetriever":
        """Recharge un index FAISS sauvegardé en local."""
        faiss_path = store_dir / "fes_corpus.faiss"
        chunks_path = store_dir / "fes_chunks.json"
        if not faiss_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(f"Index RAG incomplet dans {store_dir}")

        index = faiss.read_index(str(faiss_path))
        raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk(**item) for item in raw_chunks]

        instance = cls.__new__(cls)
        instance.chunks = chunks
        instance.backend = backend or SentenceTransformerBackend()
        instance.dense_weight = float(dense_weight)
        instance.dim = int(index.d)
        instance.index = index
        instance._bm25 = _BM25Index([f"{c.title} {c.section} {c.text}" for c in chunks])
        return instance

    def search(self, query: str, top_k: int = 5) -> List[RetrievedPassage]:
        """Retourne les `top_k` passages les plus pertinents avec scores détaillés (`F6`)."""
        if not query or not query.strip():
            return []
        if self.backend is None:
            raise RuntimeError("Aucun `EmbeddingBackend` n'est attaché à ce retriever.")

        k_eff = min(max(1, top_k), len(self.chunks))
        q_emb = np.ascontiguousarray(self.backend.encode_query(query), dtype=np.float32)
        if q_emb.ndim == 1:
            q_emb = q_emb.reshape(1, -1)
        faiss.normalize_L2(q_emb)

        # Score dense sur l'ensemble des chunks (corpus patrimonial ~300-800 chunks -> instantané)
        n_total = len(self.chunks)
        dense_vals, dense_ids = self.index.search(q_emb, n_total)
        dense_scores = np.zeros(n_total, dtype=np.float32)
        for pos, idx in enumerate(dense_ids[0]):
            if 0 <= idx < n_total:
                dense_scores[idx] = float(dense_vals[0][pos])

        lex_raw = self._bm25.score_all(query)
        lex_max = float(lex_raw.max()) if n_total > 0 else 0.0
        lex_norm = (lex_raw / lex_max) if lex_max > 1e-8 else np.zeros_like(lex_raw)

        # Normalisation douce du score dense dans [0, 1] pour la fusion
        dense_clipped = np.clip((dense_scores + 1.0) / 2.0, 0.0, 1.0)
        combined = self.dense_weight * dense_clipped + (1.0 - self.dense_weight) * lex_norm

        top_indices = np.argsort(-combined)[:k_eff]
        results: List[RetrievedPassage] = []
        for rank_idx, chunk_idx in enumerate(top_indices, start=1):
            c_idx = int(chunk_idx)
            results.append(
                RetrievedPassage(
                    rank=rank_idx,
                    score=round(float(combined[c_idx]), 5),
                    dense_score=round(float(dense_scores[c_idx]), 5),
                    lexical_score=round(float(lex_norm[c_idx]), 5),
                    chunk=self.chunks[c_idx],
                )
            )
        return results
