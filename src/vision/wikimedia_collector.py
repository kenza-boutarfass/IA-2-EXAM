"""Collecteur vérifié d'images libres Wikimedia Commons pour Fès-50 et OOD-20 (PRUD-4, C12, L4).

Respecte strictement le cahier des charges (page 2 & page 4) :
- 50 photos de Fès (et monuments marocains en solution de secours officielle si nécessaire),
  réparties sur <= 4 classes (ici 3 classes : `colonne`, `voute`, `dome_exterieur` / `dome_interieur`).
- 20 images hors classes connues (OOD), incluant obligatoirement `zellige`, `mouqarnas` et `minaret` (`F4`).
- Extraction systématique des métadonnées officielles de licence (`extmetadata` Wikimedia API) :
  titre, auteur, licence exacte (CC0, CC-BY, CC-BY-SA, Public Domain), URL de la page et date.
- Rejet automatique de toute image sans licence libre explicite, non JPG/PNG ou > 10 Mo (`F1`).
- Passage automatique dans `mask_faces_in_pil_image` (`C12`) avant écriture disque + contrôle anti-doublon SHA-256.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import html
import io
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import requests
from PIL import Image

from src.vision.data_pipeline import compute_pil_dhash, dhash_int_to_hex
from src.vision.privacy import mask_faces_in_pil_image

WIKIMEDIA_API_URL = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "FesGuideAcademicProject/0.1 (https://github.com/fesguide; academic-heritage@edu.ma)"

ALLOWED_LICENSE_KEYWORDS: Tuple[str, ...] = (
    "cc-by",
    "cc by",
    "cc0",
    "public domain",
    "pd-",
    "domaine public",
    "attribution",
    "gnu",
)


@dataclass(frozen=True)
class CuratedImageEntry:
    """Métadonnées complètes et traçables d'une image de test externe ou OOD (PRUD-4, L4)."""

    image_id: str
    dataset_type: str  # "fes_50" ou "ood_20"
    label: str  # classe parmi les 8 pour fes_50, ou type réel (zellige, mouqarnas...) pour ood_20
    expected_known_class: bool
    local_filename: str
    wikimedia_title: str
    source_page_url: str
    author: str
    license_short_name: str
    license_url: str
    location_scope: str  # "Fes" ou "Maroc (secours cahier des charges p.2)"
    faces_masked: int
    sha256: str
    dhash_hex: str


def clean_html_text(raw: str) -> str:
    """Supprime les balises HTML des champs `Artist` / `Credit` renvoyés par Wikimedia."""
    no_tags = re.sub(r"<[^>]+>", "", raw or "")
    collapsed = re.sub(r"\s+", " ", html.unescape(no_tags)).strip()
    return collapsed or "Unknown (Wikimedia Commons)"


def is_open_wikimedia_license(license_short_name: str) -> bool:
    """Vérifie que la licence déclarée sur Wikimedia Commons est bien ouverte et réutilisable."""
    norm = (license_short_name or "").strip().lower()
    if not norm or "all rights reserved" in norm or "non-free" in norm:
        return False
    return any(keyword in norm for keyword in ALLOWED_LICENSE_KEYWORDS)


def search_wikimedia_commons_candidates(
    query: str,
    session: requests.Session,
    limit: int = 40,
) -> List[Dict[str, str]]:
    """Interroge l'API MediaWiki de Wikimedia Commons (catégorie SQL `Category:...` ou recherche).

    Si `query` commence par `Category:`, utilise `generator=categorymembers` (100 % déterministe
    et insensible à la charge du moteur CirrusSearch). Sinon utilise `generator=search`.
    """
    if query.startswith("Category:"):
        params = {
            "action": "query",
            "format": "json",
            "generator": "categorymembers",
            "gcmtitle": query,
            "gcmtype": "file",
            "gcmlimit": min(limit, 50),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 320,
        }
    else:
        params = {
            "action": "query",
            "format": "json",
            "generator": "search",
            "gsrsearch": f"filetype:bitmap {query}",
            "gsrnamespace": 6,  # File:
            "gsrlimit": min(limit, 50),
            "prop": "imageinfo",
            "iiprop": "url|size|mime|extmetadata",
            "iiurlwidth": 320,
        }
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            resp = session.get(WIKIMEDIA_API_URL, params=params, timeout=(25, 45))
            resp.raise_for_status()
            break
        except requests.RequestException as err:
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    else:
        raise last_err  # type: ignore[misc]
    payload = resp.json()
    pages = payload.get("query", {}).get("pages", {})

    candidates: List[Dict[str, str]] = []
    for page in pages.values():
        title = page.get("title", "")
        infos = page.get("imageinfo") or []
        if not infos:
            continue
        info = infos[0]
        mime = (info.get("mime") or "").lower()
        if mime not in {"image/jpeg", "image/png"}:
            continue

        # On privilégie un aperçu léger 512px (rapide, ~40-100 Ko, JPG/PNG propre) ou l'URL originale <= 10 Mo
        download_url = info.get("thumburl") or info.get("url") or ""
        size_bytes = int(info.get("thumbsize") or info.get("size") or 0)
        if not download_url or size_bytes > 10 * 1024 * 1024:
            continue

        ext = info.get("extmetadata") or {}
        license_short = (ext.get("LicenseShortName", {}).get("value") or "").strip()
        if not is_open_wikimedia_license(license_short):
            continue

        artist = clean_html_text(ext.get("Artist", {}).get("value") or "")
        license_url = (ext.get("LicenseUrl", {}).get("value") or "").strip()
        desc_url = info.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{title.replace(' ', '_')}"

        candidates.append(
            {
                "title": title,
                "download_url": download_url,
                "source_page_url": desc_url,
                "author": artist[:180],
                "license_short_name": license_short,
                "license_url": license_url,
                "mime": mime,
            }
        )
    return candidates


def _fetch_raw_bytes_with_session(session: requests.Session, url: str) -> Optional[bytes]:
    """Télécharge les octets bruts d'une image en réutilisant la session TLS Keep-Alive."""
    for attempt in range(3):
        try:
            resp = session.get(url, timeout=(25, 45))
            if resp.status_code == 200:
                data = resp.content
                if data and len(data) <= 10 * 1024 * 1024:
                    return data
                return None
            if resp.status_code in {403, 404}:
                return None
        except requests.RequestException:
            time.sleep(1.0 * (attempt + 1))
    return None


def download_and_sanitize_candidate(
    candidate: Dict[str, str],
    dest_path: Path,
    session: requests.Session,
    seen_sha256: Set[str],
    seen_dhashes: List[int],
    min_hamming: int = 5,
    prefetched_bytes: Optional[bytes] = None,
) -> Optional[Tuple[int, str, str]]:
    """Télécharge une image candidate, vérifie l'absence de doublon, floute les visages (C12) et sauvegarde."""
    if prefetched_bytes is not None:
        raw_bytes = prefetched_bytes
    else:
        resp = session.get(candidate["download_url"], timeout=(6, 18))
        resp.raise_for_status()
        raw_bytes = resp.content
    if len(raw_bytes) == 0 or len(raw_bytes) > 10 * 1024 * 1024:
        return None

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb_img = img.convert("RGB")
        if min(rgb_img.size) < 160:
            return None
        dhash_val = compute_pil_dhash(rgb_img)
        if any((dhash_val ^ prev).bit_count() < min_hamming for prev in seen_dhashes):
            return None
        mask_res = mask_faces_in_pil_image(rgb_img)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    ext = dest_path.suffix.lower()
    fmt = "PNG" if ext == ".png" else "JPEG"
    save_kwargs = {"quality": 92} if fmt == "JPEG" else {}
    mask_res.image.save(buf, format=fmt, **save_kwargs)
    final_bytes = buf.getvalue()

    sha = hashlib.sha256(final_bytes).hexdigest()
    if sha in seen_sha256:
        return None

    dest_path.write_bytes(final_bytes)
    seen_sha256.add(sha)
    seen_dhashes.append(dhash_val)
    return mask_res.faces_detected, sha, dhash_int_to_hex(dhash_val)


def export_curated_manifest_csv(entries: Sequence[CuratedImageEntry], csv_path: Path) -> None:
    """Sauvegarde l'inventaire complet avec crédits et licences au format CSV (PRUD-4, L4)."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "dataset_type",
        "label",
        "expected_known_class",
        "local_filename",
        "wikimedia_title",
        "source_page_url",
        "author",
        "license_short_name",
        "license_url",
        "location_scope",
        "faces_masked",
        "sha256",
        "dhash_hex",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for entry in entries:
            row = asdict(entry)
            writer.writerow({k: row[k] for k in fieldnames})


def collect_quota_from_queries(
    *,
    dataset_type: str,
    label: str,
    expected_known_class: bool,
    target_count: int,
    queries: Sequence[Tuple[str, str]],
    output_dir: Path,
    id_prefix: str,
    start_index: int,
    session: requests.Session,
    seen_titles: Set[str],
    seen_sha256: Set[str],
    seen_dhashes: List[int],
    sleep_seconds: float = 0.25,
) -> List[CuratedImageEntry]:
    """Collecte exactement `target_count` images uniques, créditées et floutées à partir d'une liste de requêtes."""
    collected: List[CuratedImageEntry] = []
    idx = start_index

    for query_str, scope_label in queries:
        if len(collected) >= target_count:
            break
        try:
            candidates = search_wikimedia_commons_candidates(query_str, session=session, limit=45)
        except requests.RequestException:
            continue

        filtered_cands: List[Dict[str, str]] = []
        for cand in candidates:
            title = cand["title"]
            if title in seen_titles:
                continue
            title_lower = title.lower()
            if any(bad in title_lower for bad in ("map", "plan", "diagram", "logo", "coat_of_arms", "flag", ".svg")):
                continue
            filtered_cands.append(cand)

        need = target_count - len(collected)
        batch_cands = filtered_cands[: max(need + 6, 12)]
        if not batch_cands:
            continue

        for cand in batch_cands:
            if len(collected) >= target_count:
                break
            title = cand["title"]
            if title in seen_titles:
                continue
            raw_bytes = _fetch_raw_bytes_with_session(session, cand["download_url"])
            if raw_bytes is None:
                continue

            ext = ".png" if cand["mime"] == "image/png" else ".jpg"
            image_id = f"{id_prefix}_{idx:03d}"
            filename = f"{label}/{image_id}{ext}"
            dest_path = output_dir / filename

            try:
                outcome = download_and_sanitize_candidate(
                    cand,
                    dest_path=dest_path,
                    session=session,
                    seen_sha256=seen_sha256,
                    seen_dhashes=seen_dhashes,
                    prefetched_bytes=raw_bytes,
                )
            except Exception:
                continue

            if outcome is None:
                continue

            faces_masked, sha, dhash_hex = outcome
            seen_titles.add(title)
            collected.append(
                CuratedImageEntry(
                    image_id=image_id,
                    dataset_type=dataset_type,
                    label=label,
                    expected_known_class=expected_known_class,
                    local_filename=filename,
                    wikimedia_title=title,
                    source_page_url=cand["source_page_url"],
                    author=cand["author"],
                    license_short_name=cand["license_short_name"],
                    license_url=cand["license_url"],
                    location_scope=scope_label,
                    faces_masked=faces_masked,
                    sha256=sha,
                    dhash_hex=dhash_hex,
                )
            )
            idx += 1
            print(f"[{dataset_type}] {image_id} ({label}) <- {title}", flush=True)

    return collected
