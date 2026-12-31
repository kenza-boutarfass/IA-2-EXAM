"""Gestion du corpus RAG historique de Fès et découpage par sections sourcées (C6, F6, F7, PRUD-4).

Chaque document du corpus est enregistré dans `data/corpus/corpus_inventory.csv` avec :
- `doc_id`, `title`, `organization`, `date`, `url`, `license`, `local_file`, `language`, `topic`.
Le découpeur (`chunk_corpus_documents`) préserve strictement la section d'origine (`== Section ==`)
de chaque passage afin que le RAG puisse citer `[Titre, Date, Section]` (`F7`) et afficher
les extraits consultables (`F6`).
"""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

SECTION_HEADING_RE = re.compile(r"^\s*(={2,4}|#{2,4})\s*(.+?)\s*(?:={2,4})?\s*$")


@dataclass(frozen=True)
class CorpusDocumentMeta:
    """Métadonnées obligatoires d'un document du corpus historique (Contrainte C6 & PRUD-4)."""

    doc_id: str
    title: str
    organization: str
    date: str
    url: str
    license: str
    local_file: str
    language: str = "fr"
    topic: str = "patrimoine_fes"


@dataclass(frozen=True)
class DocumentChunk:
    """Passage indexable et citable avec métadonnées complètes (`F6`, `F7`)."""

    chunk_id: str
    doc_id: str
    title: str
    organization: str
    date: str
    section: str
    url: str
    license: str
    text: str

    def citation_label(self) -> str:
        """Formate la référence canonique exigée par F7 : `[Titre, Date, Section]`."""
        return f"[{self.title}, {self.date}, {self.section}]"


def load_corpus_inventory(inventory_csv: Path) -> List[CorpusDocumentMeta]:
    """Charge et valide `data/corpus/corpus_inventory.csv` (`C6` : titre, organisme, date, lien)."""
    if not inventory_csv.exists():
        raise FileNotFoundError(f"Inventaire du corpus introuvable : {inventory_csv}")

    docs: List[CorpusDocumentMeta] = []
    with inventory_csv.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            meta = CorpusDocumentMeta(
                doc_id=(row.get("doc_id") or "").strip(),
                title=(row.get("title") or "").strip(),
                organization=(row.get("organization") or "").strip(),
                date=(row.get("date") or "").strip(),
                url=(row.get("url") or "").strip(),
                license=(row.get("license") or "").strip(),
                local_file=(row.get("local_file") or "").strip(),
                language=(row.get("language") or "fr").strip(),
                topic=(row.get("topic") or "patrimoine_fes").strip(),
            )
            if not all([meta.doc_id, meta.title, meta.organization, meta.date, meta.url, meta.local_file]):
                raise ValueError(f"Métadonnées C6 incomplètes pour le document : {meta}")
            docs.append(meta)
    return docs


def save_corpus_inventory(docs: Sequence[CorpusDocumentMeta], inventory_csv: Path) -> None:
    """Enregistre l'inventaire vérifié du corpus RAG au format CSV (`C6`, `L4`)."""
    inventory_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "doc_id",
        "title",
        "organization",
        "date",
        "url",
        "license",
        "local_file",
        "language",
        "topic",
    ]
    with inventory_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for doc in docs:
            writer.writerow(asdict(doc))


def split_document_into_sections(raw_text: str) -> List[tuple[str, str]]:
    """Découpe un texte structuré (`== Titre ==` ou `## Titre`) en paires `(section, contenu)`."""
    sections: List[tuple[str, str]] = []
    current_section = "Introduction"
    current_lines: List[str] = []

    for line in raw_text.splitlines():
        match = SECTION_HEADING_RE.match(line)
        if match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_section, body))
            heading = match.group(2).strip()
            # Ignore les sections de fin purement bibliographiques/liens externes sans contenu narratif
            current_section = heading
            current_lines = []
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_section, tail))
    return sections


def _split_long_section(text: str, max_chars: int = 750, overlap_chars: int = 120) -> List[str]:
    """Découpe une section longue en segments cohérents avec recouvrement sur frontières de phrases."""
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    chunks: List[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > max_chars:
            # Découpe par phrases si un seul paragraphe dépasse `max_chars`
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                if not sent:
                    continue
                if len(buffer) + len(sent) + 1 <= max_chars:
                    buffer = f"{buffer} {sent}".strip()
                else:
                    if buffer:
                        chunks.append(buffer)
                        tail = buffer[-overlap_chars:].strip()
                        buffer = f"{tail} {sent}".strip()
                    else:
                        chunks.append(sent[:max_chars])
                        buffer = sent[max(0, max_chars - overlap_chars):]
        else:
            if len(buffer) + len(para) + 2 <= max_chars:
                buffer = f"{buffer}\n\n{para}".strip() if buffer else para
            else:
                if buffer:
                    chunks.append(buffer)
                    tail = buffer[-overlap_chars:].strip()
                    buffer = f"{tail}\n\n{para}".strip()
                else:
                    buffer = para

    if buffer:
        chunks.append(buffer)
    return chunks


EXCLUDED_SECTION_TITLES = {
    "voir aussi",
    "notes et références",
    "références",
    "bibliographie",
    "liens externes",
    "articles connexes",
    "annexes",
    "galerie",
}


def chunk_corpus_documents(
    inventory_csv: Path,
    corpus_dir: Path,
    max_chars: int = 750,
    overlap_chars: int = 120,
    min_chunk_chars: int = 80,
) -> List[DocumentChunk]:
    """Découpe l'ensemble du corpus inventorié en passages indexables et sourcés (`F6`, `F7`)."""
    docs = load_corpus_inventory(inventory_csv)
    all_chunks: List[DocumentChunk] = []

    for meta in docs:
        doc_path = corpus_dir / meta.local_file
        if not doc_path.exists():
            raise FileNotFoundError(f"Fichier texte du corpus manquant : {doc_path}")

        raw_text = doc_path.read_text(encoding="utf-8")
        sections = split_document_into_sections(raw_text)
        chunk_counter = 0

        for sec_name, sec_body in sections:
            if sec_name.strip().lower() in EXCLUDED_SECTION_TITLES:
                continue
            pieces = _split_long_section(sec_body, max_chars=max_chars, overlap_chars=overlap_chars)
            for piece in pieces:
                if len(piece) < min_chunk_chars:
                    continue
                chunk_counter += 1
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{meta.doc_id}_c{chunk_counter:03d}",
                        doc_id=meta.doc_id,
                        title=meta.title,
                        organization=meta.organization,
                        date=meta.date,
                        section=sec_name,
                        url=meta.url,
                        license=meta.license,
                        text=piece,
                    )
                )

    return all_chunks
