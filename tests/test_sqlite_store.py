from datetime import UTC, datetime

from karasu_scout.adapters.sqlite_store import SQLiteAuditStore
from karasu_scout.domain.models import (
    SprayWorkOrder,
    TraceEvent,
    TraceEventKind,
    WorkOrderStatus,
)


def test_sqlite_store_records_and_filters_traces() -> None:
    store = SQLiteAuditStore(":memory:")
    try:
        store.record_trace(
            "sess-1",
            TraceEvent(
                step=1,
                kind=TraceEventKind.LLM_REQUEST,
                summary="Step 1",
                payload={"count": 2},
            ),
        )
        store.record_trace(
            "sess-2",
            TraceEvent(
                step=1,
                kind=TraceEventKind.LLM_TEXT_REPLY,
                summary="Done",
            ),
        )

        sess1_traces = store.list_traces("sess-1")
        assert len(sess1_traces) == 1
        assert sess1_traces[0].kind is TraceEventKind.LLM_REQUEST
        assert sess1_traces[0].payload == {"count": 2}
        assert len(store.list_traces()) == 2
    finally:
        store.close()


def test_sqlite_store_saves_and_lists_work_orders() -> None:
    store = SQLiteAuditStore(":memory:")
    try:
        order = SprayWorkOrder(
            work_order_id="WO-1234ABCD",
            plot_id="T-01",
            target_pest="Boll Weevil",
            product_name="Malathion 1000 EC",
            dosage_l_ha=1.2,
            scheduled_window="TODAY_18H",
            status=WorkOrderStatus.APPROVED,
            created_at=datetime(2026, 11, 27, 16, 0, tzinfo=UTC),
        )
        store.save_work_order(order)

        orders = store.list_work_orders()
        assert len(orders) == 1
        assert orders[0].work_order_id == "WO-1234ABCD"
        assert orders[0].plot_id == "T-01"
        assert orders[0].status is WorkOrderStatus.APPROVED
    finally:
        store.close()
