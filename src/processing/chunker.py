"""Document Chunking and Section Tagging using fast lxml / BeautifulSoup HTML extraction."""

from __future__ import annotations

import re
import warnings
from typing import Any, Dict, List

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.utils.provenance import ChunkProvenance, DocumentProvenance, compute_sha256

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

SECTION_PATTERNS = [
    (re.compile(r"item\s+1a[\.\:\s\-–—]+risk\s+factors", re.IGNORECASE), "Item 1A. Risk Factors"),
    (re.compile(r"item\s+1b[\.\:\s\-–—]+unresolved\s+staff\s+comments", re.IGNORECASE), "Item 1B. Unresolved Staff Comments"),
    (re.compile(r"item\s+1c[\.\:\s\-–—]+cybersecurity", re.IGNORECASE), "Item 1C. Cybersecurity"),
    (re.compile(r"item\s+1[\.\:\s\-–—]+business", re.IGNORECASE), "Item 1. Business"),
    (re.compile(r"item\s+7a[\.\:\s\-–—]+quantitative\s+and\s+qualitative", re.IGNORECASE), "Item 7A. Market Risk"),
    (re.compile(r"item\s+7[\.\:\s\-–—]+management(?:'s|’s)?\s+discussion\s+and\s+analysis", re.IGNORECASE), "Item 7. MD&A"),
    (re.compile(r"item\s+8[\.\:\s\-–—]+financial\s+statements", re.IGNORECASE), "Item 8. Financial Statements"),
    (re.compile(r"item\s+2[\.\:\s\-–—]+management(?:'s|’s)?\s+discussion", re.IGNORECASE), "Item 2. MD&A (10-Q)"),
    (re.compile(r"item\s+3[\.\:\s\-–—]+quantitative\s+and\s+qualitative", re.IGNORECASE), "Item 3. Market Risk (10-Q)"),
    (re.compile(r"item\s+4[\.\:\s\-–—]+controls\s+and\s+procedures", re.IGNORECASE), "Item 4. Controls and Procedures"),
]

# Precompiled stripping for SEC iXBRL hidden blocks before DOM parse for speed
_IX_HEADER_RE = re.compile(r"<ix:header\b.*?</ix:header>", re.IGNORECASE | re.DOTALL)
_HIDDEN_STYLE_RE = re.compile(r"<(?:div|span)[^>]*display\s*:\s*none[^>]*>.*?</(?:div|span)>", re.IGNORECASE | re.DOTALL)


def extract_text_from_html(html_content: str) -> str:
    """
    Fast, section-preserving HTML text extractor for SEC EDGAR filings.
    Uses C-accelerated lxml.html to strip Inline XBRL headers, scripts, styles, and hidden blocks.
    """
    cleaned_html = _IX_HEADER_RE.sub(" ", html_content)
    try:
        import lxml.html as lxml_html
        doc = lxml_html.fromstring(cleaned_html.encode("utf-8", errors="ignore"))
        for el in doc.xpath(
            "//script|//style|//*[local-name()='header' or local-name()='hidden']"
            "|//*[@style[contains(., 'display:none') or contains(., 'display: none')]]"
        ):
            el.drop_tree()
        lines = [re.sub(r"\s+", " ", t).strip() for t in doc.itertext()]
        lines = [line for line in lines if line and len(line) > 1]
        if lines:
            return "\n".join(lines)
    except Exception:
        pass

    try:
        soup = BeautifulSoup(cleaned_html, "lxml")
    except Exception:
        soup = BeautifulSoup(cleaned_html, "html.parser")

    for tag in soup(["script", "style", "ix:header", "ix:hidden", "header", "footer", "nav"]):
        tag.decompose()

    text = soup.get_text(separator="\n")
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line and len(line) > 1]
    return "\n".join(lines)


def detect_section(text_window: str) -> str:
    """Identify SEC filing section from header patterns within chunk context."""
    head = text_window[:450]
    for pattern, section_name in SECTION_PATTERNS:
        if pattern.search(head):
            return section_name
    return "General Corporate Disclosures"


def chunk_document(
    doc_text: str,
    doc_prov: DocumentProvenance,
    chunk_size_tokens: int = 400,
    chunk_overlap_tokens: int = 50,
    max_chunks: int = 160,
) -> List[Dict[str, Any]]:
    """
    Split document text into overlapping chunks with full provenance, section tags,
    and point-in-time acceptance_datetime / period_of_report metadata.
    """
    words = doc_text.split()
    if not words:
        return []

    word_chunk_size = int(chunk_size_tokens * 0.75)
    word_overlap = int(chunk_overlap_tokens * 0.75)
    step = max(1, word_chunk_size - word_overlap)

    chunks: List[Dict[str, Any]] = []
    current_section = "Item 1. Business" if "10-K" in doc_prov.form else "Item 1. Financial Information (10-Q)"
    doc_id = f"{doc_prov.cik}_{doc_prov.form.replace('/', '-')}_{doc_prov.filing_date}"

    for i in range(0, len(words), step):
        if max_chunks and max_chunks > 0 and len(chunks) >= max_chunks:
            break
        chunk_words = words[i : i + word_chunk_size]
        if len(chunk_words) < 25 and chunks:
            continue
        chunk_text = " ".join(chunk_words)

        detected = detect_section(chunk_text)
        if detected != "General Corporate Disclosures":
            current_section = detected

        chunk_idx = len(chunks)
        chunk_id = f"{doc_id}_{chunk_idx:04d}"

        prov = ChunkProvenance(
            chunk_id=chunk_id,
            doc_id=doc_id,
            source_url=doc_prov.source_url,
            filing_date=doc_prov.filing_date,
            period_of_report=doc_prov.period_of_report,
            acceptance_datetime=doc_prov.acceptance_datetime,
            cik=doc_prov.cik,
            ticker=doc_prov.ticker,
            form=doc_prov.form,
            section=current_section,
            sha256=compute_sha256(chunk_text),
            retrieved_at=doc_prov.retrieved_at,
        )

        chunks.append({
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "chunk_index": chunk_idx,
            "text": chunk_text,
            "section": current_section,
            "ticker": doc_prov.ticker,
            "cik": doc_prov.cik,
            "form": doc_prov.form,
            "filing_date": doc_prov.filing_date,
            "period_of_report": doc_prov.period_of_report,
            "acceptance_datetime": doc_prov.acceptance_datetime,
            "source_url": doc_prov.source_url,
            "sha256": prov.sha256,
            "entities": [],
            "sentiment": None,
        })

    return chunks
