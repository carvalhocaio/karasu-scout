import json
import sqlite3
from datetime import UTC, datetime
from typing import Any

from karasu_scout.domain.models import (
    SprayWorkOrder,
    TraceEvent,
    TraceEventKind,
    WorkOrderStatus,
)


class SQLiteAuditStore:
    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS work_orders (
                    work_order_id TEXT PRIMARY KEY,
                    plot_id TEXT NOT NULL,
                    target_pest TEXT NOT NULL,
                    product_name TEXT NOT NULL,
                    dosage_l_ha REAL NOT NULL,
                    scheduled_window TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def record_trace(self, session_id: str, event: TraceEvent) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO trace_events (
                    session_id, step, kind, summary, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    event.step,
                    event.kind.value,
                    event.summary,
                    json.dumps(event.payload, default=str),
                    datetime.now(UTC).isoformat(),
                ),
            )

    def list_traces(self, session_id: str | None = None) -> list[TraceEvent]:
        if session_id is not None:
            rows = self._conn.execute(
                "SELECT step, kind, summary, payload_json FROM trace_events "
                "WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT step, kind, summary, payload_json FROM trace_events "
                "ORDER BY id ASC"
            ).fetchall()

        events: list[TraceEvent] = []
        for row in rows:
            payload: dict[str, Any] = json.loads(str(row["payload_json"]))
            events.append(
                TraceEvent(
                    step=int(row["step"]),
                    kind=TraceEventKind(str(row["kind"])),
                    summary=str(row["summary"]),
                    payload=payload,
                )
            )
        return events

    def save_work_order(self, order: SprayWorkOrder) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO work_orders (
                    work_order_id,
                    plot_id,
                    target_pest,
                    product_name,
                    dosage_l_ha,
                    scheduled_window,
                    status,
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.work_order_id,
                    order.plot_id,
                    order.target_pest,
                    order.product_name,
                    order.dosage_l_ha,
                    order.scheduled_window,
                    order.status.value,
                    order.created_at.isoformat(),
                ),
            )

    def list_work_orders(self) -> list[SprayWorkOrder]:
        rows = self._conn.execute(
            """
            SELECT work_order_id, plot_id, target_pest, product_name,
                   dosage_l_ha, scheduled_window, status, created_at
            FROM work_orders
            ORDER BY created_at ASC
            """
        ).fetchall()
        return [
            SprayWorkOrder(
                work_order_id=str(row["work_order_id"]),
                plot_id=str(row["plot_id"]),
                target_pest=str(row["target_pest"]),
                product_name=str(row["product_name"]),
                dosage_l_ha=float(row["dosage_l_ha"]),
                scheduled_window=str(row["scheduled_window"]),
                status=WorkOrderStatus(str(row["status"])),
                created_at=datetime.fromisoformat(str(row["created_at"])),
            )
            for row in rows
        ]

    def close(self) -> None:
        self._conn.close()
