"""SQLite WAL Positive Control for BitVecDB Crash-Consistency Harness.

Executes a seeded WAL truncation / simulated un-checkpointed crash sweep against
Python's sqlite3 (PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;) and merges
the positive-control summary into eval/bitvecdb_crash_report.json.
"""

from __future__ import annotations

import json
import random
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict


def run_sqlite_wal_control(num_seeds: int = 100) -> Dict[str, Any]:
    passed = 0
    acked_losses = 0
    corruptions = 0
    torn_wal_truncations = 0

    with tempfile.TemporaryDirectory(prefix="sqlite_wal_ctrl_") as tmpdir:
        base = Path(tmpdir)
        for seed in range(1, num_seeds + 1):
            rng = random.Random(seed)
            db_path = base / f"ctrl_{seed}.db"
            wal_path = base / f"ctrl_{seed}.db-wal"

            conn = sqlite3.connect(str(db_path))
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=FULL;")
            conn.execute("PRAGMA wal_autocheckpoint=0;")
            conn.execute("CREATE TABLE docs (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")

            acked_rows: Dict[int, str] = {}
            num_ops = rng.randint(5, 25)
            for i in range(1, num_ops + 1):
                val = f"seed={seed}_doc={i}_tok={rng.randint(1000, 9999)}"
                conn.execute("INSERT OR REPLACE INTO docs (id, payload) VALUES (?, ?)", (i, val))
                conn.commit()
                acked_rows[i] = val

            # Hold a second reader connection open so closing conn does not auto-checkpoint/unlink -wal.
            conn_hold = sqlite3.connect(str(db_path))
            conn_hold.execute("SELECT COUNT(*) FROM docs").fetchone()
            conn.close()

            if wal_path.exists() and wal_path.stat().st_size > 32:
                raw = wal_path.read_bytes()
                torn_tail = bytes([rng.randint(0, 255) for _ in range(rng.randint(7, 63))])
                wal_path.write_bytes(raw + torn_tail)
                torn_wal_truncations += 1

            conn_hold.close()

            # Recover by reopening and running integrity_check + reading committed rows
            rec = sqlite3.connect(str(db_path))
            integrity = rec.execute("PRAGMA integrity_check;").fetchone()[0]
            rows = dict(rec.execute("SELECT id, payload FROM docs").fetchall())
            rec.close()

            if integrity != "ok":
                corruptions += 1
            elif any(rows.get(k) != v for k, v in acked_rows.items()):
                acked_losses += 1
            else:
                passed += 1

    return {
        "engine": "sqlite3_wal_positive_control",
        "synchronous": "FULL",
        "journal_mode": "WAL",
        "total_seeded_crashes": num_seeds,
        "passed": passed,
        "acked_write_losses": acked_losses,
        "state_corruptions": corruptions,
        "torn_wal_tails_injected": torn_wal_truncations,
    }


def main() -> None:
    report_path = Path("eval/bitvecdb_crash_report.json")
    existing: Dict[str, Any] = {}
    if report_path.exists():
        existing = json.loads(report_path.read_text(encoding="utf-8"))

    ctrl = run_sqlite_wal_control(num_seeds=100)
    existing["sqlite_wal_control"] = ctrl
    report_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(existing, indent=2))


if __name__ == "__main__":
    main()
