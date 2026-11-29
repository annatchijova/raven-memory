"""Reproduce the 2026-11-29 SQLite custody-boundary audit.

Run from the repository root: python3 tests/redteam_audit_boundary.py
Only temporary SQLite databases are modified.
"""

import hashlib
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from raven.memory_engine import AdaptiveMemoryEngine, MemoryIntegrityError, verify_audit_chain


def verified(engine):
    return verify_audit_chain(engine.get_audit_trail(limit=1000))


with tempfile.TemporaryDirectory(prefix="raven-redteam-") as tmp:
    path = Path(tmp) / "field.db"
    vector = np.array([1.0, 0.0, 0.0])
    engine = AdaptiveMemoryEngine(db_path=path, embedding_dim=3)
    memory = engine.store("legitimate fact", vector)
    for query in ("first", "second", "third"):
        engine.recall(vector, query_text=query)

    baseline = verified(engine)
    assert baseline["chain_intact"] and baseline["hash_integrity"]
    print("baseline: 3 audit rows, chain and hash integrity true")

    # Negative control: a covered audit field is detected.
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE audit_log SET query_text='changed' WHERE id=2")
    covered = verified(engine)
    assert not covered["hash_integrity"]
    print("control: query_text edit detected")
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE audit_log SET query_text='second' WHERE id=2")
    assert verified(engine)["hash_integrity"]

    # RT-01: a served value can disagree with its stored content hash.
    with sqlite3.connect(path) as conn:
        conn.execute(
            "UPDATE memories SET content='attacker text' WHERE memory_id=?",
            (memory.memory_id,),
        )
    try:
        AdaptiveMemoryEngine(db_path=path, embedding_dim=3)
    except MemoryIntegrityError:
        print("RT-01 fixed: altered content refused at load boundary")
    else:
        raise AssertionError("altered content must not be served")
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE memories SET content=? WHERE memory_id=?", ("legitimate fact", memory.memory_id))
    fresh = AdaptiveMemoryEngine(db_path=path, embedding_dim=3)

    # RT-02: an uncovered audit counter can change while verification stays green.
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE audit_log SET returned_to_agent=999 WHERE id=2")
    assert not verified(fresh)["hash_integrity"]
    print("RT-02 fixed: returned_to_agent edit detected")

    # RT-03: deleting the oldest rows leaves a valid-looking suffix.
    with sqlite3.connect(path) as conn:
        conn.execute("DELETE FROM audit_log WHERE id IN (1, 2)")
    rows = fresh.get_audit_trail(limit=1000)
    assert [row["id"] for row in rows] == [3]
    assert not verify_audit_chain(rows, complete=True)["chain_intact"]
    print("RT-03 fixed: deleted history reported as incomplete")
