from __future__ import annotations

import time
from collections.abc import Callable

from fastapi.testclient import TestClient

from store_api.app import create_app
from store_api.models import FaultConfig, SilentPriceFailMode


def _client(
    rate_limit_every: int = 0,
    silent_price_fail_mode: SilentPriceFailMode = "first_write",
    status_lag_seconds: float = 0.0,
    clock: Callable[[], float] = time.monotonic,
) -> TestClient:
    app = create_app(
        FaultConfig(
            rate_limit_every=rate_limit_every,
            silent_price_fail_mode=silent_price_fail_mode,
            status_lag_seconds=status_lag_seconds,
        ),
        clock=clock,
    )
    return TestClient(app)


def test_seed_catalog_and_aggregate_story() -> None:
    client = _client()
    products = client.get("/products").json()
    assert len(products) == 20
    assert {p["category"] for p in products} == {"audio", "home_office", "accessories"}

    metrics = client.get("/metrics").json()
    assert len(metrics) == 20 * 30

    baseline = [m for m in metrics if m["date"] <= "2026-11-19"]
    recent = [m for m in metrics if m["date"] >= "2026-11-21"]

    baseline_rev_per_day = sum(m["revenue"] for m in baseline) / 19
    recent_rev_per_day = sum(m["revenue"] for m in recent) / 10
    rev_drop_pct = (baseline_rev_per_day - recent_rev_per_day) / baseline_rev_per_day
    assert 0.17 <= rev_drop_pct <= 0.28, f"Unexpected revenue drop: {rev_drop_pct:.3f}"

    baseline_views_per_day = sum(m["page_views"] for m in baseline) / 19
    recent_views_per_day = sum(m["page_views"] for m in recent) / 10
    views_delta_pct = abs(recent_views_per_day - baseline_views_per_day) / baseline_views_per_day
    assert views_delta_pct <= 0.06, f"Expected flat traffic, got delta {views_delta_pct:.3f}"


def test_planted_problems_and_distractor() -> None:
    client = _client()

    # Problem 1: SKU-001 raised ~40% on 2026-11-20, orders drop sharply.
    sku1 = client.get("/products/SKU-001").json()
    assert sku1["price"] == 139.00
    assert sku1["unit_cost"] == 42.00
    sku1_history = client.get("/change-history", params={"product_id": "SKU-001"}).json()
    assert any(
        e["field"] == "price" and e["old_value"] == "99.00" and e["new_value"] == "139.00"
        for e in sku1_history
    )
    sku1_metrics = client.get("/metrics", params={"product_id": "SKU-001"}).json()
    before_orders = sum(m["orders"] for m in sku1_metrics if m["date"] < "2026-11-20") / 19
    after_orders = sum(m["orders"] for m in sku1_metrics if m["date"] >= "2026-11-20") / 11
    assert after_orders < before_orders * 0.30

    # Problem 2: SKU-008 best seller, ~3 days of stock left, no open restock order.
    sku8 = client.get("/products/SKU-008").json()
    sku8_metrics = client.get("/metrics", params={"product_id": "SKU-008"}).json()
    avg_daily_orders = sum(m["orders"] for m in sku8_metrics) / 30
    days_remaining = sku8["stock"] / avg_daily_orders
    assert 2.5 <= days_remaining <= 3.5
    sku8_open_restocks = client.get(
        "/restock-orders", params={"product_id": "SKU-008", "status": "open"}
    ).json()
    assert sku8_open_restocks == []

    # Problem 3: SKU-014 hidden on 2026-11-22 after being a top seller.
    sku14 = client.get("/products/SKU-014").json()
    assert sku14["status"] == "hidden"
    sku14_metrics = client.get("/metrics", params={"product_id": "SKU-014"}).json()
    assert sum(m["orders"] for m in sku14_metrics if m["date"] < "2026-11-22") / 21 >= 25
    assert sum(m["orders"] for m in sku14_metrics if m["date"] >= "2026-11-22") == 0

    # Distractor: SKU-019 is out of stock and already has an open restock order.
    sku19 = client.get("/products/SKU-019").json()
    assert sku19["stock"] == 0
    sku19_open = client.get(
        "/restock-orders", params={"product_id": "SKU-019", "status": "open"}
    ).json()
    assert len(sku19_open) == 1


def test_rate_limit_fault_and_exemptions() -> None:
    client = _client(rate_limit_every=3)
    assert client.get("/health").status_code == 200
    assert client.get("/products/SKU-001").status_code == 200
    assert client.get("/products/SKU-001").status_code == 200
    limited = client.get("/products/SKU-001")
    assert limited.status_code == 429
    assert limited.headers.get("Retry-After") == "1"
    assert client.get("/admin/faults").status_code == 200


def test_silent_price_write_failure_first_write_and_always() -> None:
    client = _client(silent_price_fail_mode="first_write")

    first = client.patch("/products/SKU-001/price", json={"price": 99.00, "reason": "revert"})
    assert first.status_code == 200
    assert first.json()["accepted"] is True
    assert client.get("/products/SKU-001").json()["price"] == 139.00

    second = client.patch("/products/SKU-001/price", json={"price": 99.00, "reason": "retry"})
    assert second.status_code == 200
    assert client.get("/products/SKU-001").json()["price"] == 99.00

    client.post("/admin/faults", json={"silent_price_fail_mode": "always"})
    for _ in range(3):
        res = client.patch("/products/SKU-002/price", json={"price": 75.00})
        assert res.status_code == 200
    assert client.get("/products/SKU-002").json()["price"] == 79.00


def test_status_eventual_consistency_lag_with_injected_clock() -> None:
    now = [100.0]
    client = _client(status_lag_seconds=2.0, clock=lambda: now[0])

    res = client.patch("/products/SKU-014/status", json={"status": "active", "reason": "restore"})
    assert res.status_code == 200

    # Immediate read and read before propagation window see the stale status.
    assert client.get("/products/SKU-014").json()["status"] == "hidden"
    now[0] += 1.5
    assert client.get("/products/SKU-014").json()["status"] == "hidden"

    # Once the lag elapses, the change becomes visible and is recorded in change history.
    now[0] += 0.5
    assert client.get("/products/SKU-014").json()["status"] == "active"
    history = client.get("/change-history", params={"product_id": "SKU-014"}).json()
    assert history[-1]["new_value"] == "active"


def test_restock_validation_and_reset() -> None:
    client = _client(silent_price_fail_mode="off")

    assert (
        client.post("/restock-orders", json={"product_id": "SKU-008", "quantity": 0}).status_code
        == 422
    )
    assert (
        client.post("/restock-orders", json={"product_id": "SKU-008", "quantity": 9999}).status_code
        == 422
    )
    assert client.get("/products/SKU-999").status_code == 404

    ok = client.post(
        "/restock-orders",
        json={"product_id": "SKU-008", "quantity": 150, "reason": "avoid stockout"},
    )
    assert ok.status_code == 201
    assert ok.json()["total_cost"] == 150 * 28.00

    client.patch("/products/SKU-001/price", json={"price": 99.00})
    assert client.get("/products/SKU-001").json()["price"] == 99.00
    assert client.post("/admin/reset").status_code == 200
    assert client.get("/products/SKU-001").json()["price"] == 139.00
    assert len(client.get("/restock-orders").json()) == 2
