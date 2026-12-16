"""Schema v4 exporter rows: cursor and overlap lock."""

from __future__ import annotations

import contextlib
import sqlite3
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest

from logpose.store import manager
from logpose.store.sqlite import SQLiteStore
from logpose.tracing.spans import SpanRecord


@pytest.fixture(autouse=True)
def _clean() -> Iterator[None]:
    manager.reset_stores_for_tests()
    yield
    manager.reset_stores_for_tests()


@pytest.fixture
async def store(tmp_path: Path) -> AsyncIterator[SQLiteStore]:
    async with SQLiteStore(tmp_path / "s.db") as s:
        yield s


def _cursor(path: Path, name: str) -> int | None:
    with contextlib.closing(sqlite3.connect(path)) as conn:
        row = conn.execute(
            "SELECT cursor FROM logpose_exporters WHERE name = ?", (name,)
        ).fetchone()
    return row[0]


async def test_new_db_is_v4_with_exporters_table(tmp_path: Path) -> None:
    p = tmp_path / "t.db"
    async with SQLiteStore(p):
        pass
    with sqlite3.connect(p) as conn:
        assert conn.execute("SELECT version FROM logpose_schema").fetchone() == (4,)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(logpose_exporters)")]
    assert cols == ["name", "cursor", "lock_token", "lock_expires_at", "updated_at"]


async def test_migrates_v3_db_to_v4(tmp_path: Path) -> None:
    p = tmp_path / "t.db"
    span = SpanRecord(
        trace_id="a" * 32,
        span_id="b" * 16,
        parent_span_id=None,
        run_id="r1",
        session_id=None,
        name="root",
        kind=1,
        start_ns=1_000,
        end_ns=2_000,
        status_code=1,
        status_message=None,
        attributes={},
        events=[],
    )
    async with SQLiteStore(p) as s:
        await s.write_spans([span])
    with sqlite3.connect(p) as conn:
        conn.execute("DROP TABLE logpose_exporters")
        conn.execute("UPDATE logpose_schema SET version = 3")
    async with SQLiteStore(p) as s:
        assert [x.span_id async for x in s.read_spans()] == ["b" * 16]
        assert await s.exporter_claim("lf", "t1", 2000, 1000) == (True, None)
    with sqlite3.connect(p) as conn:
        assert conn.execute("SELECT version FROM logpose_schema").fetchone() == (4,)


async def test_claim_new_name_returns_none_cursor(store: SQLiteStore) -> None:
    assert await store.exporter_claim("lf", "t1", 2000, 1000) == (True, None)


async def test_second_claim_while_live_is_refused(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    assert await store.exporter_claim("lf", "t2", 3000, 1500) == (False, None)


async def test_claim_takes_over_expired_lock(tmp_path: Path, store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    assert await store.exporter_advance("lf", "t1", 7, 2500)
    assert await store.exporter_claim("lf", "t2", 5000, 2501) == (True, 7)
    assert await store.exporter_advance("lf", "t1", 9, 6000) is False
    assert await store.exporter_renew("lf", "t1", 6000) is False
    assert _cursor(tmp_path / "s.db", "lf") == 7


async def test_advance_and_renew_extend_the_lock(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    assert await store.exporter_advance("lf", "t1", 7, 5000)
    assert (await store.exporter_claim("lf", "t2", 9000, 3000))[0] is False
    assert await store.exporter_renew("lf", "t1", 8000)
    assert (await store.exporter_claim("lf", "t2", 9000, 6000))[0] is False
    assert (await store.exporter_claim("lf", "t2", 9000, 8001))[0] is True


async def test_lock_expiring_exactly_now_is_not_claimable(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    assert (await store.exporter_claim("lf", "t2", 5000, 2000))[0] is False
    assert (await store.exporter_claim("lf", "t2", 5000, 2001))[0] is True


async def test_not_claimed_returns_stored_cursor(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    await store.exporter_advance("lf", "t1", 7, 2000)
    assert await store.exporter_claim("lf", "t2", 3000, 1500) == (False, 7)


async def test_renew_extends_lock(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    assert await store.exporter_renew("lf", "t1", 9_000_000_000_000) is True
    assert (await store.exporter_claim("lf", "t2", 3000, 2500))[0] is False


async def test_release_only_with_token(store: SQLiteStore) -> None:
    await store.exporter_claim("lf", "t1", 2000, 1000)
    await store.exporter_release("lf", "wrong")
    assert (await store.exporter_claim("lf", "t2", 3000, 1500))[0] is False
    await store.exporter_release("lf", "t1")
    assert (await store.exporter_claim("lf", "t2", 3000, 1500))[0] is True


async def test_names_are_independent(store: SQLiteStore) -> None:
    assert (await store.exporter_claim("a", "t1", 2000, 1000))[0] is True
    assert (await store.exporter_claim("b", "t2", 2000, 1000))[0] is True


async def test_rollback_to_v3_keeping_table_then_reupgrade(tmp_path: Path) -> None:
    p = tmp_path / "t.db"
    async with SQLiteStore(p) as s:
        await s.exporter_claim("lf", "t1", 2000, 1000)
        await s.exporter_advance("lf", "t1", 7, 2000)
    with sqlite3.connect(p) as conn:
        conn.execute("UPDATE logpose_schema SET version = 3")
    async with SQLiteStore(p) as s:
        assert await s.exporter_claim("lf", "t2", 9000, 5000) == (True, 7)
    with sqlite3.connect(p) as conn:
        assert conn.execute("SELECT version FROM logpose_schema").fetchone() == (4,)
