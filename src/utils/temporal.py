"""Temporal validation, point-in-time (PIT) filtering, and leakage controls."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional

from src.config import settings


def parse_timestamp_utc(val: str | date | datetime) -> datetime:
    """Parse date or ISO datetime into timezone-aware UTC datetime for PIT filtering."""
    if isinstance(val, datetime):
        return val.replace(tzinfo=timezone.utc) if val.tzinfo is None else val.astimezone(timezone.utc)
    if isinstance(val, date):
        return datetime(val.year, val.month, val.day, 23, 59, 59, tzinfo=timezone.utc)
    if isinstance(val, str):
        s = val.strip()
        if "T" in s or " " in s:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
        d = datetime.strptime(s, "%Y-%m-%d").date()
        # End-of-day UTC for date-only query boundaries
        return datetime(d.year, d.month, d.day, 23, 59, 59, tzinfo=timezone.utc)
    raise ValueError(f"Cannot parse timestamp from {type(val)}: {val}")


def parse_date(date_val: str | date | datetime) -> date:
    """Parse various date representations to datetime.date object."""
    if isinstance(date_val, datetime):
        return date_val.date()
    if isinstance(date_val, date):
        return date_val
    if isinstance(date_val, str):
        clean_str = date_val.split("T")[0].strip()
        return datetime.strptime(clean_str, "%Y-%m-%d").date()
    raise ValueError(f"Cannot parse date from type {type(date_val)}: {date_val}")


def is_point_in_time(doc_filing_date: str | date | datetime, query_timestamp: str | date | datetime) -> bool:
    """
    Enforce Point-in-Time (PIT) invariant:
    A document is visible if and only if doc timestamp <= query_timestamp.
    """
    if isinstance(doc_filing_date, datetime) or (isinstance(doc_filing_date, str) and "T" in doc_filing_date):
        return parse_timestamp_utc(doc_filing_date) <= parse_timestamp_utc(query_timestamp)
    filing_d = parse_date(doc_filing_date)
    query_d = parse_date(query_timestamp)
    return filing_d <= query_d


def filter_pit_candidates(
    candidates: List[Dict[str, Any]],
    before_date: Optional[str | date | datetime] = None,
    date_key: str = "filing_date",
) -> List[Dict[str, Any]]:
    """
    Filter candidate records to strictly respect point-in-time boundary.
    Prefers `acceptance_datetime` when available and `before_date` has timestamp precision,
    and checks `filing_date <= before_date` as well.
    """
    if before_date is None:
        return candidates

    cutoff_ts = parse_timestamp_utc(before_date)
    cutoff_d = parse_date(before_date)
    filtered = []
    for item in candidates:
        acc_ts = item.get("acceptance_datetime")
        if acc_ts:
            if parse_timestamp_utc(acc_ts) <= cutoff_ts:
                filtered.append(item)
        else:
            item_date = parse_date(item[date_key])
            if item_date <= cutoff_d:
                filtered.append(item)
    return filtered


def get_temporal_split_config() -> Dict[str, Any]:
    """Load canonical temporal split boundaries from split_config.json."""
    split_file = settings.SPLITS_DIR / "split_config.json"
    if not split_file.exists():
        return {
            "train_end": "2023-12-31",
            "val_start": "2024-01-01",
            "val_end": "2024-12-31",
            "test_start": "2025-01-01",
            "test_end": "2025-11-01",
        }
    with open(split_file, "r", encoding="utf-8") as f:
        return json.load(f)


def assign_temporal_split(doc_date: str | date) -> str:
    """Assign document to 'train', 'val', or 'test' partition based on filing_date."""
    d = parse_date(doc_date)
    cfg = get_temporal_split_config()
    train_end = parse_date(cfg["train_end"])
    val_end = parse_date(cfg["val_end"])

    if d <= train_end:
        return "train"
    elif d <= val_end:
        return "val"
    else:
        return "test"
