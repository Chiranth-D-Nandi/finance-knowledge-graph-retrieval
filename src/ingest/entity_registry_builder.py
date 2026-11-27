"""Entity Registry Builder: creates canonical entity mastering table with aliases and metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from pydantic import BaseModel, Field

from src.config import settings

logger = logging.getLogger("fin_nexus.entity_registry")


class EntityRecord(BaseModel):
    ticker: str = Field(..., description="Canonical stock ticker symbol")
    cik: str = Field(..., description="10-digit zero-padded SEC Central Index Key")
    name: str = Field(..., description="Canonical legal corporate name")
    aliases: List[str] = Field(default_factory=list, description="Common corporate aliases and colloquial names")
    sector: str = Field(..., description="GICS Sector")
    isin: Optional[str] = Field(default=None, description="International Securities Identification Number")
    qid: Optional[str] = Field(default=None, description="Wikidata item ID")
    description: str = Field(default="", description="Business profile description")


# Curated high-precision alias map for S&P 50 universe
CURATED_ENTITY_METADATA: Dict[str, Dict[str, Any]] = {
    "AAPL": {
        "aliases": ["Apple", "Apple Inc.", "Apple Computer", "Cupertino"],
        "qid": "Q312",
        "description": "Designs, manufactures, and markets smartphones, personal computers, tablets, wearables, and services.",
    },
    "MSFT": {
        "aliases": ["Microsoft", "Microsoft Corporation", "Microsoft Corp", "Redmond"],
        "qid": "Q2283",
        "description": "Develops software, services, devices and solutions, including Windows, Azure cloud, Office 365, and AI.",
    },
    "GOOGL": {
        "aliases": ["Google", "Alphabet", "Alphabet Inc.", "Google LLC", "Mountain View"],
        "qid": "Q95",
        "description": "Global technology company specializing in online search, cloud computing, software, and hardware.",
    },
    "AMZN": {
        "aliases": ["Amazon", "Amazon.com", "Amazon.com Inc.", "AWS", "Seattle"],
        "qid": "Q3884",
        "description": "E-commerce retailer, cloud computing provider through AWS, digital streaming, and artificial intelligence.",
    },
    "NVDA": {
        "aliases": ["Nvidia", "NVIDIA Corporation", "Nvidia Corp", "Santa Clara"],
        "qid": "Q182477",
        "description": "Pioneered accelerated computing, designing GPUs for gaming, datacenter AI acceleration, and autonomous vehicles.",
    },
    "BRK.B": {
        "aliases": ["Berkshire", "Berkshire Hathaway", "Berkshire Hathaway Inc.", "Omaha"],
        "qid": "Q217583",
        "sector": "Financials",
        "description": "Conglomerate holding company engaged in insurance, freight rail transportation, utility and energy, manufacturing.",
    },
    "META": {
        "aliases": ["Meta", "Meta Platforms", "Facebook", "Facebook Inc.", "Menlo Park"],
        "qid": "Q380",
        "sector": "Communication Services",
        "description": "Builds technologies that help people connect, find communities, and grow businesses across Instagram, WhatsApp, VR.",
    },
    "TSLA": {
        "aliases": ["Tesla", "Tesla Inc.", "Tesla Motors", "Austin"],
        "qid": "Q478214",
        "sector": "Consumer Discretionary",
        "description": "Designs, develops, manufactures, sells, and leases fully electric vehicles, energy generation and storage systems.",
    },
    "JPM": {
        "aliases": ["JPMorgan", "JP Morgan", "JPMorgan Chase", "JPMorgan Chase & Co.", "Chase", "Morgan Guaranty"],
        "qid": "Q334303",
        "description": "Global financial services firm and banking institution offering investment banking, commercial banking, and asset management.",
    },
    "JNJ": {
        "aliases": ["Johnson & Johnson", "J&J", "Johnson and Johnson"],
        "qid": "Q333215",
        "description": "Healthcare products company researching, developing, and manufacturing pharmaceuticals and medical technologies.",
    },
    "V": {
        "aliases": ["Visa", "Visa Inc."],
        "qid": "Q185871",
        "description": "Digital payments network facilitating transactions between consumers, merchants, financial institutions, and government entities.",
    },
    "UNH": {
        "aliases": ["UnitedHealth", "UnitedHealth Group", "UnitedHealthcare", "Optum"],
        "qid": "Q2092505",
        "description": "Diversified healthcare company providing medical benefits through UnitedHealthcare and information/technology-enabled services through Optum.",
    },
    "XOM": {
        "aliases": ["Exxon", "ExxonMobil", "Exxon Mobil", "Exxon Mobil Corp", "Standard Oil"],
        "qid": "Q156238",
        "description": "International energy company exploring and producing crude oil and natural gas, manufacturing petroleum products and petrochemicals.",
    },
    "WMT": {
        "aliases": ["Walmart", "Wal-Mart", "Walmart Inc.", "Wal-Mart Stores"],
        "qid": "Q483551",
        "description": "Operates retail and wholesale stores, discount departmental stores, supercenters, and eCommerce platforms worldwide.",
    },
    "MA": {
        "aliases": ["Mastercard", "Mastercard Inc.", "MasterCard Incorporated"],
        "qid": "Q144799",
        "description": "Global payments technology company connecting consumers, financial institutions, merchants, and governments.",
    },
    "PG": {
        "aliases": ["Procter & Gamble", "P&G", "Procter and Gamble"],
        "qid": "Q157790",
        "description": "Manufactures and markets branded consumer packaged goods across beauty, grooming, health care, fabric and home care.",
    },
    "HD": {
        "aliases": ["Home Depot", "The Home Depot", "Home Depot Inc."],
        "qid": "Q864407",
        "description": "Home improvement retailer selling building materials, home improvement products, lawn and garden products, and decor.",
    },
    "CVX": {
        "aliases": ["Chevron", "Chevron Corporation", "Chevron Corp", "Texaco"],
        "qid": "Q319642",
        "description": "Integrated energy operations managing exploration and production, refining, marketing, and chemical manufacturing.",
    },
    "BAC": {
        "aliases": ["Bank of America", "BofA", "BofA Securities", "Merrill Lynch", "Countrywide"],
        "qid": "Q487907",
        "description": "Financial institution providing banking, investing, asset management and other financial and risk-management products.",
    },
    "ABBV": {
        "aliases": ["AbbVie", "AbbVie Inc."],
        "qid": "Q2820982",
        "description": "Research-based biopharmaceutical company developing immunology, oncology, neuroscience, and eye care therapies.",
    },
    "PFE": {
        "aliases": ["Pfizer", "Pfizer Inc."],
        "qid": "Q206921",
        "description": "Discovers, develops, manufactures, marketing, sales and distributes biopharmaceutical products and vaccines.",
    },
    "AVGO": {
        "aliases": ["Broadcom", "Broadcom Inc.", "Avago Technologies"],
        "qid": "Q2925586",
        "description": "Designs, develops, and supplies semiconductor devices and enterprise software infrastructure solutions.",
    },
    "KO": {
        "aliases": ["Coca-Cola", "Coca Cola", "The Coca-Cola Company", "Coke"],
        "qid": "Q3295867",
        "description": "Non-alcoholic beverage company manufacturing, marketing, and selling sparkling soft drinks, water, juices, and coffee.",
    },
    "COST": {
        "aliases": ["Costco", "Costco Wholesale", "Costco Wholesale Corp"],
        "qid": "Q715583",
        "description": "Operates membership warehouses offering low prices on a limited selection of branded and private-label products.",
    },
    "MRK": {
        "aliases": ["Merck", "Merck & Co.", "Merck Sharp & Dohme", "MSD"],
        "qid": "Q1417318",
        "description": "Global healthcare company delivering innovative health solutions through prescription medicines, vaccines, and animal health products.",
    },
    "PEP": {
        "aliases": ["PepsiCo", "Pepsi", "PepsiCo Inc.", "Frito-Lay"],
        "qid": "Q334800",
        "description": "Food and beverage company manufacturing and marketing snacks, carbonated beverages, grain-based foods, and juices.",
    },
    "ADBE": {
        "aliases": ["Adobe", "Adobe Systems", "Adobe Inc."],
        "qid": "Q11463",
        "description": "Diversified software company offering creative cloud tools, digital marketing, and document management solutions.",
    },
    "DHR": {
        "aliases": ["Danaher", "Danaher Corporation", "Danaher Corp"],
        "qid": "Q1159239",
        "description": "Global science and technology innovator designing medical diagnostics, life sciences, and biotechnology equipment.",
    },
    "CRM": {
        "aliases": ["Salesforce", "Salesforce.com", "Salesforce Inc."],
        "qid": "Q34484",
        "description": "Customer relationship management technology provider offering cloud applications for sales, service, marketing, and analytics.",
    },
    "NFLX": {
        "aliases": ["Netflix", "Netflix Inc."],
        "qid": "Q907311",
        "description": "Entertainment service with paid memberships in over 190 countries streaming TV series, documentaries, feature films, and games.",
    },
    "WFC": {
        "aliases": ["Wells Fargo", "Wells Fargo & Company", "Wells Fargo Bank"],
        "qid": "Q744149",
        "description": "Diversified financial services company providing banking, investment and mortgage products and services.",
    },
    "AMD": {
        "aliases": ["Advanced Micro Devices", "AMD", "AMD Inc."],
        "qid": "Q128896",
        "description": "Semiconductor company developing computer processors and related technologies for business and consumer markets.",
    },
}


# Curated sector overrides for primary large-cap companies resolved from SEC company_tickers.json
SECTOR_OVERRIDES: Dict[str, str] = {
    "AAPL": "Information Technology",
    "MSFT": "Information Technology",
    "GOOGL": "Communication Services",
    "AMZN": "Consumer Discretionary",
    "NVDA": "Information Technology",
    "BRK.B": "Financials",
    "META": "Communication Services",
    "TSLA": "Consumer Discretionary",
    "JPM": "Financials",
    "JNJ": "Health Care",
    "V": "Financials",
    "UNH": "Health Care",
    "XOM": "Energy",
    "WMT": "Consumer Staples",
    "MA": "Financials",
    "PG": "Consumer Staples",
    "HD": "Consumer Discretionary",
    "CVX": "Energy",
    "BAC": "Financials",
    "ABBV": "Health Care",
    "PFE": "Health Care",
    "AVGO": "Information Technology",
    "KO": "Consumer Staples",
    "COST": "Consumer Staples",
    "MRK": "Health Care",
    "PEP": "Consumer Staples",
    "ADBE": "Information Technology",
    "DHR": "Health Care",
    "CRM": "Information Technology",
    "NFLX": "Communication Services",
    "WFC": "Financials",
    "AMD": "Information Technology",
    "GS": "Financials",
    "MS": "Financials",
    "BLK": "Financials",
    "C": "Financials",
    "INTC": "Information Technology",
    "ORCL": "Information Technology",
    "CSCO": "Information Technology",
    "IBM": "Information Technology",
    "BA": "Industrials",
    "CAT": "Industrials",
    "DIS": "Communication Services",
    "NKE": "Consumer Discretionary",
    "MCD": "Consumer Discretionary",
    "LOW": "Consumer Discretionary",
    "TGT": "Consumer Discretionary",
    "MMM": "Industrials",
    "GE": "Industrials",
    "HON": "Industrials",
}


class EntityRegistryBuilder:
    def __init__(
        self,
        sec_company_tickers_path: Optional[Path] = None,
        output_json_path: Optional[Path] = None,
        max_entities: Optional[int] = None,
    ):
        self.sec_tickers_path = sec_company_tickers_path or (settings.EDGAR_RAW_DIR / "company_tickers.json")
        self.output_path = output_json_path or (settings.ENTITIES_RAW_DIR / "entity_registry.json")
        self.max_entities = max_entities

    @staticmethod
    def _validate_unique_qids() -> None:
        seen_qids: Dict[str, str] = {}
        for ticker, meta in CURATED_ENTITY_METADATA.items():
            qid = meta.get("qid")
            if qid:
                if qid in seen_qids:
                    raise ValueError(f"Duplicate Wikidata QID {qid} assigned to {seen_qids[qid]} and {ticker}")
                seen_qids[qid] = ticker

    @staticmethod
    def _normalize_ticker(raw_ticker: str) -> str:
        """Canonicalize SEC tickers (e.g. BRK-B -> BRK.B) consistently."""
        t = raw_ticker.strip().upper()
        if t == "BRK-B":
            return "BRK.B"
        return t

    def _load_sec_company_tickers(self) -> Dict[str, Any]:
        if self.sec_tickers_path.exists():
            with open(self.sec_tickers_path, "r", encoding="utf-8") as f:
                return json.load(f)

        from src.ingest.sec_fetcher import SECFetcher
        fetcher = SECFetcher()
        data = fetcher.fetch_company_tickers()
        if self.sec_tickers_path != (settings.EDGAR_RAW_DIR / "company_tickers.json"):
            self.sec_tickers_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.sec_tickers_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        return data

    def build(self) -> List[Dict[str, Any]]:
        """Construct the canonical entity registry programmatically from official SEC company_tickers.json."""
        self._validate_unique_qids()
        sec_data = self._load_sec_company_tickers()

        records: List[Dict[str, Any]] = []
        seen_tickers: set[str] = set()

        # Optional GICS sector lookup from existing constituents CSV if present
        csv_sector_map: Dict[str, str] = dict(SECTOR_OVERRIDES)
        constituents_csv = settings.ENTITIES_RAW_DIR / "sp500_constituents_20230101.csv"
        if constituents_csv.exists():
            df_csv = pd.read_csv(constituents_csv)
            for _, row in df_csv.iterrows():
                csv_sector_map[str(row["ticker"]).strip().upper()] = str(row["sector"]).strip()

        for _, entry in sec_data.items():
            raw_ticker = str(entry.get("ticker", "")).strip()
            if not raw_ticker:
                continue
            ticker = self._normalize_ticker(raw_ticker)
            if ticker in seen_tickers:
                continue
            seen_tickers.add(ticker)

            cik = str(entry.get("cik_str", "")).strip().zfill(10)
            name = str(entry.get("title", ticker)).strip().title()
            # Keep standard corporate suffixes clean if all caps
            curated = CURATED_ENTITY_METADATA.get(ticker, {})
            if "aliases" in curated and curated["aliases"]:
                canonical_candidates = [a for a in curated["aliases"] if "Inc" in a or "Corp" in a or "Co" in a or "Group" in a]
                if canonical_candidates:
                    name = canonical_candidates[0]

            sector = curated.get("sector") or csv_sector_map.get(ticker, "Public Equity (SEC EDGAR)")
            aliases = set(curated.get("aliases", []))
            aliases.add(str(entry.get("title", ticker)).strip())
            aliases.add(name)
            aliases.add(ticker)
            aliases.add(raw_ticker.upper())
            aliases.add(ticker.replace(".", " "))

            qid = curated.get("qid")
            desc = curated.get("description", f"{name} (CIK {cik}) is an SEC-registered issuer listed under {ticker}.")

            record = EntityRecord(
                ticker=ticker,
                cik=cik,
                name=name,
                aliases=sorted(list(aliases)),
                sector=sector,
                isin=None,
                qid=qid,
                description=desc,
            )
            records.append(record.model_dump())
            if self.max_entities and len(records) >= self.max_entities:
                break

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)

        logger.info("Constructed SEC EDGAR entity registry with %d entities at %s", len(records), self.output_path)
        return records


def load_entity_registry(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Load canonical entity registry records from disk."""
    p = path or (settings.ENTITIES_RAW_DIR / "entity_registry.json")
    if not p.exists():
        builder = EntityRegistryBuilder(output_json_path=p)
        return builder.build()
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)
