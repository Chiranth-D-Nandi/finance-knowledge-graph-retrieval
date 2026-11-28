"""Point-in-Time SEC EDGAR Ingestion Pipeline into PostgreSQL (pgvector + tsvector + Bi-Temporal KG)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from backend.db.models import Base, Entity, Filing, FilingChunk, KGEdge, KGNode, XBRLFact
from backend.db.session import check_db_connection, get_engine, session_scope
from src.config import settings
from src.ingest.entity_registry_builder import load_entity_registry
from src.ingest.sec_fetcher import SECFetcher
from src.processing.chunker import chunk_document, extract_text_from_html
from src.processing.ner import FinancialNER
from src.processing.sentiment import FinancialSentimentAnalyzer
from src.processing.xbrl_parser import XBRLParser
from src.utils.provenance import DocumentProvenance, compute_sha256
from src.utils.temporal import parse_timestamp_utc

logger = logging.getLogger("fin_nexus.edgar_pit")

# Canonical universe covering:
# 1) All 20 TEMPORAL_FIXTURES tickers
# 2) All 32 PatronusAI FinanceBench companies
TARGET_UNIVERSE: List[Tuple[str, Optional[str], str]] = [
    # (ticker, explicit_cik_if_acquired_or_special, company_label)
    ("JPM", None, "JPMorgan Chase & Co."),
    ("AAPL", None, "Apple Inc."),
    ("MSFT", None, "Microsoft Corporation"),
    ("NVDA", None, "NVIDIA Corporation"),
    ("BAC", None, "Bank of America Corporation"),
    ("TSLA", None, "Tesla, Inc."),
    ("AMZN", None, "Amazon.com, Inc."),
    ("GOOGL", None, "Alphabet Inc."),
    ("META", None, "Meta Platforms, Inc."),
    ("XOM", "0000034088", "Exxon Mobil Corporation"),
    ("JNJ", None, "Johnson & Johnson"),
    ("V", None, "Visa Inc."),
    ("WMT", None, "Walmart Inc."),
    ("PG", None, "Procter & Gamble Company"),
    ("CVX", None, "Chevron Corporation"),
    ("UNH", None, "UnitedHealth Group Incorporated"),
    ("HD", None, "The Home Depot, Inc."),
    ("LLY", None, "Eli Lilly and Company"),
    ("COST", None, "Costco Wholesale Corporation"),
    ("AVGO", None, "Broadcom Inc."),
    # Remaining FinanceBench companies
    ("MMM", None, "3M Company"),
    ("AES", None, "The AES Corporation"),
    ("AMD", None, "Advanced Micro Devices, Inc."),
    ("ATVI", "0000718877", "Activision Blizzard, Inc."),
    ("ADBE", None, "Adobe Inc."),
    ("AMCR", None, "Amcor plc"),
    ("AXP", None, "American Express Company"),
    ("AWK", None, "American Water Works Company, Inc."),
    ("BBY", None, "Best Buy Co., Inc."),
    ("XYZ", "0001512673", "Block, Inc."),
    ("BA", None, "The Boeing Company"),
    ("CVS", None, "CVS Health Corporation"),
    ("KO", None, "The Coca-Cola Company"),
    ("GLW", None, "Corning Incorporated"),
    ("FL", "0000850209", "Foot Locker, Inc."),
    ("GIS", None, "General Mills, Inc."),
    ("KHC", None, "The Kraft Heinz Company"),
    ("LMT", None, "Lockheed Martin Corporation"),
    ("MGM", None, "MGM Resorts International"),
    ("NFLX", None, "Netflix, Inc."),
    ("NKE", None, "NIKE, Inc."),
    ("PYPL", None, "PayPal Holdings, Inc."),
    ("PEP", None, "PepsiCo, Inc."),
    ("PFE", None, "Pfizer Inc."),
    ("ULTA", None, "Ulta Beauty, Inc."),
    ("VZ", None, "Verizon Communications Inc."),
    ("GS", None, "The Goldman Sachs Group, Inc."),
]

# Risk theme matchers extracted from Item 1A Risk Factors for real KG edges
RISK_THEMES: Dict[str, re.Pattern] = {
    "SupplyChainRisk": re.compile(r"\b(supply chain|semiconductor shortage|outsourced manufacturing|foundry)\b", re.I),
    "CreditAndLoanLossRisk": re.compile(r"\b(allowance for credit losses|charge-offs|loan portfolio|credit risk)\b", re.I),
    "InterestRateAndMonetaryRisk": re.compile(r"\b(federal reserve|interest rate|net interest yield|monetary policy)\b", re.I),
    "CybersecurityRisk": re.compile(r"\b(cybersecurity|ransomware|data breach|unauthorized access)\b", re.I),
    "RegulatoryAndAntitrustRisk": re.compile(r"\b(antitrust|regulatory scrutiny|sec investigation|compliance)\b", re.I),
    "GeopoliticalAndTariffRisk": re.compile(r"\b(geopolitical|tariff|export control|trade restriction)\b", re.I),
    "AIComputeDemandDriver": re.compile(r"\b(generative ai|accelerated computing|copilot|data center gpu|openai)\b", re.I),
}


def _parse_iso_date(val: Optional[str]) -> Optional[date]:
    if not val:
        return None
    clean = val.split("T")[0].strip()
    if not clean:
        return None
    try:
        return datetime.strptime(clean, "%Y-%m-%d").date()
    except ValueError:
        return None


def _parse_acceptance_dt(acc_str: Optional[str], fallback_filing_date: str) -> datetime:
    if acc_str:
        try:
            return parse_timestamp_utc(acc_str)
        except Exception:
            pass
    # If archived SEC entry lacks timestamp, conservatively assign 22:00 UTC on filing_date
    d = datetime.strptime(fallback_filing_date, "%Y-%m-%d").date()
    return datetime(d.year, d.month, d.day, 22, 0, 0, tzinfo=timezone.utc)


def _extract_filing_candidates(
    fetcher: SECFetcher,
    cik: str,
    max_tenk: int = 4,
    max_tenq: int = 5,
    min_year: int = 2018,
    max_year: int = 2025,
) -> List[Dict[str, Any]]:
    """
    Collect 10-K and 10-Q metadata from SEC submissions JSON (handling paginated
    archived submissions files for high-volume filers like JPM/BAC/GS).
    """
    sub = fetcher.fetch_submissions(cik)
    blocks = [sub.get("filings", {}).get("recent", {})]
    archived_files = sub.get("filings", {}).get("files", [])

    selected: List[Dict[str, Any]] = []
    seen_acc: set[str] = set()
    tenk_years: set[int] = set()
    tenq_count = 0

    def scan_block(block: Dict[str, Any]) -> None:
        nonlocal tenq_count
        forms = block.get("form", [])
        filing_dates = block.get("filingDate", [])
        report_dates = block.get("reportDate", [])
        acc_dts = block.get("acceptanceDateTime", [])
        accessions = block.get("accessionNumber", [])
        primary_docs = block.get("primaryDocument", [])

        for idx, form in enumerate(forms):
            if form not in ("10-K", "10-Q"):
                continue
            acc = accessions[idx] if idx < len(accessions) else ""
            f_date = filing_dates[idx] if idx < len(filing_dates) else ""
            doc_name = primary_docs[idx] if idx < len(primary_docs) else ""
            if not acc or not f_date or not doc_name or acc in seen_acc:
                continue
            if doc_name.lower().endswith(".xml"):
                continue

            f_dt = _parse_iso_date(f_date)
            if not f_dt or f_dt.year < min_year or f_dt.year > max_year:
                continue

            r_date = report_dates[idx] if idx < len(report_dates) else ""
            acc_dt = acc_dts[idx] if idx < len(acc_dts) else ""

            if form == "10-K":
                # Keep one 10-K per year across diverse years (incl. FinanceBench 2018-2023 and 2024)
                if len(tenk_years) >= max_tenk or f_dt.year in tenk_years:
                    continue
                tenk_years.add(f_dt.year)
            else:
                if tenq_count >= max_tenq:
                    continue
                # Prioritize 2022-2025 10-Qs for temporal leakage coverage
                if f_dt.year < 2022:
                    continue
                tenq_count += 1

            seen_acc.add(acc)
            selected.append({
                "form_type": form,
                "filing_date": f_date,
                "period_of_report": r_date or None,
                "acceptance_datetime": _parse_acceptance_dt(acc_dt, f_date),
                "accession_number": acc,
                "primary_document": doc_name,
            })

    scan_block(blocks[0])

    # Paginate archived submission JSONs if we haven't filled quota yet (e.g., JPM/BAC)
    page_idx = 0
    while (len(tenk_years) < max_tenk or tenq_count < max_tenq) and page_idx < len(archived_files) and page_idx < 25:
        meta = archived_files[page_idx]
        page_idx += 1
        filing_to = str(meta.get("filingTo", "9999"))
        if int(filing_to[:4]) < min_year:
            break
        try:
            page_data = fetcher.fetch_submissions_page(meta["name"])
            scan_block(page_data)
        except Exception as exc:
            logger.warning("Failed to fetch submissions page %s: %s", meta.get("name"), exc)

    return selected


class EdgarPITIngestor:
    """Ingests real SEC EDGAR 10-K/10-Q filings into PostgreSQL + pgvector + Bi-Temporal KG."""

    def __init__(
        self,
        database_url: Optional[str] = None,
        user_agent_email: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.database_url = database_url or settings.DATABASE_URL
        self.email = user_agent_email or settings.SEC_USER_AGENT_EMAIL
        self.device = device or ("cuda" if torch.cuda.is_available() and settings.DEVICE == "cuda" else "cpu")
        self.fetcher = SECFetcher(user_agent_email=self.email, requests_per_second=8.0)
        self.sentiment = FinancialSentimentAnalyzer(device=self.device)
        self._embed_model: Any = None
        self._ner: Optional[FinancialNER] = None

    def _get_embed_model(self):
        if self._embed_model is None:
            from sentence_transformers import SentenceTransformer
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            logger.info("Loading embedding model %s on %s...", settings.EMBEDDING_MODEL, self.device)
            try:
                self._embed_model = SentenceTransformer(
                    settings.EMBEDDING_MODEL, device=self.device, local_files_only=True
                )
            except Exception:
                self._embed_model = SentenceTransformer(settings.EMBEDDING_MODEL, device=self.device)
        return self._embed_model

    def ensure_schema(self) -> None:
        eng = get_engine(self.database_url)
        with eng.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(eng)
        eng.dispose()

    def _sync_entities(self, registry: List[Dict[str, Any]], target_tickers: set[str]) -> Dict[str, str]:
        """Upsert target entities and curated entities into PostgreSQL entities + kg_nodes."""
        ticker_to_cik: Dict[str, str] = {}
        target_rows = []
        kg_company_nodes = []

        for ent in registry:
            t = ent["ticker"].upper()
            ticker_to_cik[t] = ent["cik"]
            if t in target_tickers or ent.get("qid"):
                target_rows.append({
                    "ticker": t,
                    "cik": ent["cik"],
                    "name": ent["name"],
                    "sector": ent["sector"],
                    "qid": ent.get("qid"),
                    "aliases": ent.get("aliases", []),
                    "description": ent.get("description", ""),
                })
                kg_company_nodes.append({
                    "node_id": f"company:{t}",
                    "node_type": "Company",
                    "ticker": t,
                    "name": ent["name"],
                    "properties": {"cik": ent["cik"], "sector": ent["sector"], "qid": ent.get("qid")},
                })

        # Also add historical / acquired companies from TARGET_UNIVERSE missing in active company_tickers
        for t, explicit_cik, name in TARGET_UNIVERSE:
            if t not in ticker_to_cik and explicit_cik:
                cik_10 = explicit_cik.zfill(10)
                ticker_to_cik[t] = cik_10
                target_rows.append({
                    "ticker": t,
                    "cik": cik_10,
                    "name": name,
                    "sector": "Information Technology",
                    "qid": None,
                    "aliases": [name, t],
                    "description": f"{name} (historical SEC registrant CIK {cik_10}).",
                })
                kg_company_nodes.append({
                    "node_id": f"company:{t}",
                    "node_type": "Company",
                    "ticker": t,
                    "name": name,
                    "properties": {"cik": cik_10, "sector": "Historical Registrant"},
                })

        # Add static RiskTheme KG nodes
        for theme in RISK_THEMES:
            kg_company_nodes.append({
                "node_id": f"theme:{theme}",
                "node_type": "RiskTheme",
                "ticker": None,
                "name": theme,
                "properties": {"category": "SEC Disclosure Theme"},
            })

        with session_scope(self.database_url) as sess:
            if target_rows:
                stmt = pg_insert(Entity).values(target_rows).on_conflict_do_nothing(index_elements=["ticker"])
                sess.execute(stmt)
            if kg_company_nodes:
                stmt_n = pg_insert(KGNode).values(kg_company_nodes).on_conflict_do_nothing(index_elements=["node_id"])
                sess.execute(stmt_n)

        return ticker_to_cik

    def _embed_texts(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        model = self._get_embed_model()
        with torch.inference_mode():
            if self.device == "cuda" and torch.cuda.is_available():
                with torch.autocast("cuda", dtype=torch.float16):
                    embs = model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
            else:
                embs = model.encode(texts, batch_size=batch_size, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(embs, dtype=np.float32)

    def ingest_universe(
        self,
        max_companies: Optional[int] = None,
        max_tenk_per_company: int = 4,
        max_tenq_per_company: int = 5,
        max_chunks_per_filing: int = 140,
    ) -> Dict[str, Any]:
        """Download, chunk, embed, and persist real SEC filings + bi-temporal KG into PostgreSQL."""
        self.ensure_schema()
        registry = load_entity_registry()
        self._ner = FinancialNER(registry=registry)

        universe = TARGET_UNIVERSE[:max_companies] if max_companies else TARGET_UNIVERSE
        target_tickers = {t for t, _, _ in universe}
        ticker_to_cik = self._sync_entities(registry, target_tickers)

        ingested_filings_count = 0
        total_chunks_count = 0
        total_edges_count = 0
        xbrl_parser = XBRLParser()

        with session_scope(self.database_url) as sess:
            rows = sess.execute(text("SELECT ticker, COUNT(*) FROM filings GROUP BY ticker")).all()
            existing_counts: Dict[str, int] = {str(r[0]): int(r[1]) for r in rows}

        for comp_idx, (ticker, explicit_cik, comp_name) in enumerate(universe, start=1):
            if existing_counts.get(ticker, 0) >= (max_tenk_per_company + max_tenq_per_company - 2):
                logger.info("[%d/%d %s] Already has %d filings in DB; skipping.", comp_idx, len(universe), ticker, existing_counts[ticker])
                ingested_filings_count += existing_counts[ticker]
                continue

            cik = explicit_cik.zfill(10) if explicit_cik else ticker_to_cik.get(ticker)
            if not cik:
                logger.warning("Skipping %s: no CIK resolved in SEC company_tickers.json", ticker)
                continue

            try:
                candidates = _extract_filing_candidates(
                    self.fetcher,
                    cik=cik,
                    max_tenk=max_tenk_per_company,
                    max_tenq=max_tenq_per_company,
                )
            except Exception as exc:
                logger.warning("[%s] Submissions fetch failed: %s", ticker, exc)
                continue

            # Fetch real XBRL companyfacts once per company
            xbrl_rows: List[Dict[str, Any]] = []
            try:
                xbrl_path = self.fetcher.xbrl_dir / f"CIK{cik}.json"
                if not xbrl_path.exists():
                    self.fetcher.fetch_xbrl_companyfacts(cik)
                xbrl_rows = xbrl_parser.parse_companyfacts_file(xbrl_path, ticker=ticker, cik=cik)
            except Exception as exc:
                logger.debug("[%s] XBRL fetch skipped: %s", ticker, exc)

            company_chunks: List[Dict[str, Any]] = []
            company_filings: List[Dict[str, Any]] = []
            company_nodes: List[Dict[str, Any]] = []
            company_edges: List[Dict[str, Any]] = []

            for cand in candidates:
                form = cand["form_type"]
                f_date = cand["filing_date"]
                acc = cand["accession_number"]
                doc_name = cand["primary_document"]
                acc_dt: datetime = cand["acceptance_datetime"]
                p_report = cand["period_of_report"]

                try:
                    local_path = self.fetcher.fetch_filing_document(
                        cik=cik,
                        ticker=ticker,
                        form=form,
                        filing_date=f_date,
                        accession_number=acc,
                        primary_doc_name=doc_name,
                    )
                    html_raw = local_path.read_text(encoding="utf-8", errors="replace")
                except Exception as exc:
                    logger.warning("[%s %s %s] Download failed: %s", ticker, form, f_date, exc)
                    continue

                if len(html_raw) < 500:
                    continue

                raw_sha = compute_sha256(html_raw)
                source_url = (
                    f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{doc_name}"
                )
                doc_id = f"{cik}_{form.replace('/', '-')}_{f_date}"

                # Fast lxml section-aware extraction & chunking
                extracted_text = extract_text_from_html(html_raw)
                if len(extracted_text) < 200:
                    continue

                doc_prov = DocumentProvenance(
                    source_url=source_url,
                    filing_date=f_date,
                    period_of_report=p_report,
                    acceptance_datetime=acc_dt.isoformat(),
                    cik=cik,
                    ticker=ticker,
                    form=form,
                    sha256=raw_sha,
                )
                chunks = chunk_document(
                    extracted_text,
                    doc_prov=doc_prov,
                    chunk_size_tokens=360,
                    chunk_overlap_tokens=45,
                    max_chunks=max_chunks_per_filing,
                )
                if not chunks:
                    continue

                company_filings.append({
                    "filing_id": doc_id,
                    "cik": cik,
                    "ticker": ticker,
                    "form_type": form,
                    "filing_date": _parse_iso_date(f_date),
                    "period_of_report": _parse_iso_date(p_report),
                    "acceptance_datetime": acc_dt,
                    "source_url": source_url,
                    "sha256": raw_sha,
                    "raw_path": str(local_path),
                })

                filing_node_id = f"filing:{ticker}:{form}:{f_date}"
                company_nodes.append({
                    "node_id": filing_node_id,
                    "node_type": "Filing",
                    "ticker": ticker,
                    "name": f"{ticker} {form} ({f_date})",
                    "properties": {
                        "filing_id": doc_id,
                        "form": form,
                        "filing_date": f_date,
                        "acceptance_datetime": acc_dt.isoformat(),
                        "source_url": source_url,
                    },
                })
                company_edges.append({
                    "source_id": f"company:{ticker}",
                    "target_id": filing_node_id,
                    "relation": "issues",
                    "weight": 1.0,
                    "confidence": 1.0,
                    "filing_id": doc_id,
                    "evidence_excerpt": f"{ticker} filed Form {form} on {f_date}.",
                    "valid_from": acc_dt,
                    "valid_to": None,
                })

                # Tag entities, sentiment (lexicon fast pass for 30k chunks), and extract KG edges
                mentioned_peers: Dict[str, str] = {}
                matched_themes: Dict[str, str] = {}

                for c in chunks:
                    spans = self._ner.extract_mentions(c["text"])
                    ent_tickers = {ticker}
                    for sp in spans:
                        if sp.label == "TICKER":
                            tok = sp.text.upper()
                            if tok in target_tickers:
                                ent_tickers.add(tok)
                                if tok != ticker and tok not in mentioned_peers:
                                    mentioned_peers[tok] = c["text"][:220]
                        elif sp.label == "ORG":
                            canon = self._ner.alias_to_ticker.get(sp.text.lower())
                            if canon and canon in target_tickers:
                                ent_tickers.add(canon)
                                if canon != ticker and canon not in mentioned_peers:
                                    mentioned_peers[canon] = c["text"][:220]

                    c["entities"] = sorted(list(ent_tickers))
                    c["sentiment"] = self.sentiment._lexicon_predict(c["text"])
                    c["filing_id"] = doc_id
                    c["filing_date_obj"] = _parse_iso_date(f_date)
                    c["period_of_report_obj"] = _parse_iso_date(p_report)
                    c["acceptance_dt_obj"] = acc_dt

                    for theme_name, pat in RISK_THEMES.items():
                        if theme_name not in matched_themes and pat.search(c["text"]):
                            matched_themes[theme_name] = c["text"][:220]

                for peer_t, excerpt in mentioned_peers.items():
                    company_edges.append({
                        "source_id": filing_node_id,
                        "target_id": f"company:{peer_t}",
                        "relation": "mentions",
                        "weight": 1.0,
                        "confidence": 0.9,
                        "filing_id": doc_id,
                        "evidence_excerpt": excerpt,
                        "valid_from": acc_dt,
                        "valid_to": None,
                    })

                for theme_name, excerpt in matched_themes.items():
                    company_edges.append({
                        "source_id": filing_node_id,
                        "target_id": f"theme:{theme_name}",
                        "relation": "discloses_theme",
                        "weight": 1.0,
                        "confidence": 0.85,
                        "filing_id": doc_id,
                        "evidence_excerpt": excerpt,
                        "valid_from": acc_dt,
                        "valid_to": None,
                    })

                company_chunks.extend(chunks)

            if not company_chunks:
                logger.warning("[%d/%d %s] No chunks produced.", comp_idx, len(universe), ticker)
                continue

            # Encode embeddings for all chunks of this company on GPU fp16
            embs = self._embed_texts([c["text"] for c in company_chunks], batch_size=128)

            chunk_rows = []
            for c, emb in zip(company_chunks, embs):
                chunk_rows.append({
                    "chunk_id": c["chunk_id"],
                    "filing_id": c["filing_id"],
                    "cik": c["cik"],
                    "ticker": c["ticker"],
                    "form_type": c["form"],
                    "filing_date": c["filing_date_obj"],
                    "period_of_report": c["period_of_report_obj"],
                    "acceptance_datetime": c["acceptance_dt_obj"],
                    "section": c["section"][:128],
                    "chunk_index": c["chunk_index"],
                    "text": c["text"],
                    "embedding": emb.tolist(),
                    "source_url": c["source_url"],
                    "sha256": c["sha256"],
                    "entities": c["entities"],
                    "sentiment": c["sentiment"],
                })

            # Prepare recent XBRL facts (last ~40 per company)
            xbrl_db_rows = []
            for xr in xbrl_rows[-60:]:
                fd = _parse_iso_date(xr["filing_date"])
                pe = _parse_iso_date(xr["period_end"])
                if not fd or not pe or fd.year < 2018:
                    continue
                xbrl_db_rows.append({
                    "cik": xr["cik"],
                    "ticker": xr["ticker"],
                    "fact": xr["fact"],
                    "value": xr["value"],
                    "unit": xr["unit"][:32],
                    "form": xr["form"][:16],
                    "fiscal_year": int(xr["fiscal_year"]) if xr.get("fiscal_year") else None,
                    "fiscal_period": str(xr["fiscal_period"])[:16] if xr.get("fiscal_period") else None,
                    "period_end": pe,
                    "filing_date": fd,
                    "acceptance_datetime": _parse_acceptance_dt(None, xr["filing_date"]),
                    "accession": str(xr["accession"])[:32],
                })

            # Persist company batch atomically into PostgreSQL
            with session_scope(self.database_url) as sess:
                if company_filings:
                    sess.execute(
                        pg_insert(Filing).values(company_filings).on_conflict_do_nothing(index_elements=["filing_id"])
                    )
                if company_nodes:
                    # Deduplicate node_ids in batch
                    dedup_nodes = {n["node_id"]: n for n in company_nodes}.values()
                    sess.execute(
                        pg_insert(KGNode).values(list(dedup_nodes)).on_conflict_do_nothing(index_elements=["node_id"])
                    )
                for start in range(0, len(chunk_rows), 400):
                    batch = chunk_rows[start : start + 400]
                    sess.execute(
                        pg_insert(FilingChunk).values(batch).on_conflict_do_nothing(index_elements=["chunk_id"])
                    )
                if company_edges:
                    sess.execute(pg_insert(KGEdge), company_edges)
                if xbrl_db_rows:
                    sess.execute(pg_insert(XBRLFact), xbrl_db_rows)

            ingested_filings_count += len(company_filings)
            total_chunks_count += len(chunk_rows)
            total_edges_count += len(company_edges)
            logger.info(
                "[%d/%d %s] Committed %d filings, %d chunks, %d KG edges (running totals: %d filings, %d chunks)",
                comp_idx,
                len(universe),
                ticker,
                len(company_filings),
                len(chunk_rows),
                len(company_edges),
                ingested_filings_count,
                total_chunks_count,
            )

        return {
            "companies_processed": len(universe),
            "filings_ingested": ingested_filings_count,
            "chunks_ingested": total_chunks_count,
            "kg_edges_created": total_edges_count,
            "db_ready": check_db_connection(self.database_url),
        }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Point-in-Time SEC EDGAR Ingestion into PostgreSQL")
    parser.add_argument("--max-companies", type=int, default=None)
    parser.add_argument("--max-tenk", type=int, default=5)
    parser.add_argument("--max-tenq", type=int, default=6)
    parser.add_argument("--max-chunks-per-filing", type=int, default=160)
    args = parser.parse_args()

    ingestor = EdgarPITIngestor()
    summary = ingestor.ingest_universe(
        max_companies=args.max_companies,
        max_tenk_per_company=args.max_tenk,
        max_tenq_per_company=args.max_tenq,
        max_chunks_per_filing=args.max_chunks_per_filing,
    )
    print("INGESTION SUMMARY:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
