from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta

from store_api.models import ChangeEvent, DailyMetric, Product, ProductStatus, RestockOrder

WINDOW_START = date(2026, 11, 1)
WINDOW_DAYS = 30
PRICE_HIKE_DATE = date(2026, 11, 20)
HIDDEN_DATE = date(2026, 11, 22)
OOS_DATE = date(2026, 11, 26)


@dataclass(frozen=True)
class _ProductSpec:
    id: str
    name: str
    category: str
    price: float
    unit_cost: float
    stock: int
    status: ProductStatus
    supplier_max_restock: int
    base_views: int
    base_atc_rate: float
    base_conv_rate: float


_SPECS: tuple[_ProductSpec, ...] = (
    # Audio (7 products). SKU-001 had a 40% price hike on 2026-11-20.
    _ProductSpec(
        id="SKU-001",
        name="AeroPod Pro Wireless Earbuds",
        category="audio",
        price=139.00,
        unit_cost=42.00,
        stock=310,
        status="active",
        supplier_max_restock=500,
        base_views=420,
        base_atc_rate=0.17,
        base_conv_rate=0.076,
    ),
    _ProductSpec(
        id="SKU-002",
        name="AeroPod Pro Wireless Earbuds (Mini)",
        category="audio",
        price=79.00,
        unit_cost=31.00,
        stock=215,
        status="active",
        supplier_max_restock=500,
        base_views=190,
        base_atc_rate=0.14,
        base_conv_rate=0.052,
    ),
    _ProductSpec(
        id="SKU-003",
        name="StudioWave ANC Headphones",
        category="audio",
        price=189.00,
        unit_cost=78.00,
        stock=140,
        status="active",
        supplier_max_restock=300,
        base_views=210,
        base_atc_rate=0.11,
        base_conv_rate=0.033,
    ),
    _ProductSpec(
        id="SKU-004",
        name="PulseGo Portable Bluetooth Speaker",
        category="audio",
        price=64.00,
        unit_cost=24.00,
        stock=190,
        status="active",
        supplier_max_restock=400,
        base_views=175,
        base_atc_rate=0.13,
        base_conv_rate=0.048,
    ),
    _ProductSpec(
        id="SKU-005",
        name="ClearCast USB-C Podcast Mic",
        category="audio",
        price=119.00,
        unit_cost=46.00,
        stock=125,
        status="active",
        supplier_max_restock=300,
        base_views=145,
        base_atc_rate=0.12,
        base_conv_rate=0.041,
    ),
    _ProductSpec(
        id="SKU-006",
        name="Acoustic Foam Desk Panels (6-Pack)",
        category="audio",
        price=38.00,
        unit_cost=12.00,
        stock=260,
        status="active",
        supplier_max_restock=500,
        base_views=115,
        base_atc_rate=0.15,
        base_conv_rate=0.055,
    ),
    _ProductSpec(
        id="SKU-007",
        name="Braided Aux Audio Cable 1.5m",
        category="audio",
        price=16.00,
        unit_cost=4.50,
        stock=420,
        status="active",
        supplier_max_restock=800,
        base_views=95,
        base_atc_rate=0.18,
        base_conv_rate=0.075,
    ),
    # Home Office (7 products). SKU-008 is ~3 days from stockout; SKU-014 was hidden on 2026-11-22.
    _ProductSpec(
        id="SKU-008",
        name="Luma Desk Lamp Pro",
        category="home_office",
        price=74.00,
        unit_cost=28.00,
        stock=105,
        status="active",
        supplier_max_restock=400,
        base_views=435,
        base_atc_rate=0.18,
        base_conv_rate=0.0805,
    ),
    _ProductSpec(
        id="SKU-009",
        name="Luma Desk Lamp",
        category="home_office",
        price=49.00,
        unit_cost=19.00,
        stock=280,
        status="active",
        supplier_max_restock=400,
        base_views=165,
        base_atc_rate=0.14,
        base_conv_rate=0.054,
    ),
    _ProductSpec(
        id="SKU-010",
        name="KeyFlow Compact Mechanical Keyboard",
        category="home_office",
        price=129.00,
        unit_cost=52.00,
        stock=160,
        status="active",
        supplier_max_restock=300,
        base_views=205,
        base_atc_rate=0.12,
        base_conv_rate=0.039,
    ),
    _ProductSpec(
        id="SKU-011",
        name="GlideErgo Wireless Vertical Mouse",
        category="home_office",
        price=54.00,
        unit_cost=20.00,
        stock=230,
        status="active",
        supplier_max_restock=400,
        base_views=180,
        base_atc_rate=0.15,
        base_conv_rate=0.056,
    ),
    _ProductSpec(
        id="SKU-012",
        name="MonitorBar LED Screen Light",
        category="home_office",
        price=62.00,
        unit_cost=23.00,
        stock=175,
        status="active",
        supplier_max_restock=350,
        base_views=155,
        base_atc_rate=0.13,
        base_conv_rate=0.049,
    ),
    _ProductSpec(
        id="SKU-013",
        name="FeltDesk Wool Desk Mat (Large)",
        category="home_office",
        price=44.00,
        unit_cost=15.00,
        stock=310,
        status="active",
        supplier_max_restock=500,
        base_views=140,
        base_atc_rate=0.16,
        base_conv_rate=0.062,
    ),
    _ProductSpec(
        id="SKU-014",
        name="ErgoStand Aluminum Laptop Riser",
        category="home_office",
        price=58.00,
        unit_cost=18.00,
        stock=240,
        status="hidden",
        supplier_max_restock=500,
        base_views=365,
        base_atc_rate=0.17,
        base_conv_rate=0.082,
    ),
    # Accessories (6 products). SKU-019 is out of stock with an open restock order (RO-002).
    _ProductSpec(
        id="SKU-015",
        name="VoltHub 7-in-1 USB-C Dock",
        category="accessories",
        price=68.00,
        unit_cost=26.00,
        stock=195,
        status="active",
        supplier_max_restock=400,
        base_views=195,
        base_atc_rate=0.14,
        base_conv_rate=0.052,
    ),
    _ProductSpec(
        id="SKU-016",
        name="GaN 65W Dual-Port Wall Charger",
        category="accessories",
        price=42.00,
        unit_cost=15.00,
        stock=290,
        status="active",
        supplier_max_restock=500,
        base_views=185,
        base_atc_rate=0.16,
        base_conv_rate=0.063,
    ),
    _ProductSpec(
        id="SKU-017",
        name="MagSnap Aluminum Phone Stand",
        category="accessories",
        price=29.00,
        unit_cost=9.50,
        stock=340,
        status="active",
        supplier_max_restock=600,
        base_views=150,
        base_atc_rate=0.16,
        base_conv_rate=0.065,
    ),
    _ProductSpec(
        id="SKU-018",
        name="CableTray Under-Desk Organizer",
        category="accessories",
        price=34.00,
        unit_cost=11.00,
        stock=220,
        status="active",
        supplier_max_restock=500,
        base_views=125,
        base_atc_rate=0.14,
        base_conv_rate=0.055,
    ),
    _ProductSpec(
        id="SKU-019",
        name="Braided USB-C Cable 2m",
        category="accessories",
        price=18.00,
        unit_cost=6.00,
        stock=0,
        status="active",
        supplier_max_restock=600,
        base_views=140,
        base_atc_rate=0.17,
        base_conv_rate=0.085,
    ),
    _ProductSpec(
        id="SKU-020",
        name="TechPouch Travel Organizer",
        category="accessories",
        price=36.00,
        unit_cost=13.00,
        stock=250,
        status="active",
        supplier_max_restock=500,
        base_views=135,
        base_atc_rate=0.14,
        base_conv_rate=0.052,
    ),
)


def _jitter(sku: str, day_idx: int, spread: float = 0.05) -> float:
    """Return a deterministic multiplier in [1 - spread, 1 + spread]."""
    digest = hashlib.sha256(f"{sku}:{day_idx}".encode()).digest()
    unit = int.from_bytes(digest[:4], "big") / 0xFFFFFFFF
    return 1.0 + (unit * 2.0 - 1.0) * spread


def _daily_metric_for_spec(spec: _ProductSpec, current_day: date, day_idx: int) -> DailyMetric:
    """Generate one deterministic daily metric row for a product."""
    day_str = current_day.isoformat()
    # Mild traffic lift across remaining active items after SKU-014 is hidden keeps
    # store-wide traffic roughly flat while aggregate revenue drops ~20%.
    traffic_shift = 1.11 if current_day >= HIDDEN_DATE else 1.0
    j_views = _jitter(spec.id, day_idx)
    j_conv = _jitter(f"{spec.id}:conv", day_idx)

    if spec.id == "SKU-014" and current_day >= HIDDEN_DATE:
        return DailyMetric(
            date=day_str, product_id=spec.id, page_views=0, add_to_carts=0, orders=0, revenue=0.0
        )

    if spec.id == "SKU-001":
        views = round(spec.base_views * j_views)
        if current_day >= PRICE_HIKE_DATE:
            atc = round(views * 0.048 * j_conv)
            orders = max(1, round(views * 0.0165 * j_conv))
            unit_price = 139.00
        else:
            atc = round(views * spec.base_atc_rate * j_conv)
            orders = round(views * spec.base_conv_rate * j_conv)
            unit_price = 99.00
        return DailyMetric(
            date=day_str,
            product_id=spec.id,
            page_views=views,
            add_to_carts=atc,
            orders=orders,
            revenue=round(orders * unit_price, 2),
        )

    if spec.id == "SKU-019" and current_day >= OOS_DATE:
        views = round(spec.base_views * traffic_shift * j_views)
        return DailyMetric(
            date=day_str,
            product_id=spec.id,
            page_views=views,
            add_to_carts=0,
            orders=0,
            revenue=0.0,
        )

    # Keep SKU-008 steady around ~35 orders/day so 105 stock equals ~3.0 days remaining.
    scale = 1.0 if spec.id == "SKU-008" else traffic_shift
    views = round(spec.base_views * scale * j_views)
    atc = round(views * spec.base_atc_rate * j_conv)
    orders = round(views * spec.base_conv_rate * j_conv)
    return DailyMetric(
        date=day_str,
        product_id=spec.id,
        page_views=views,
        add_to_carts=atc,
        orders=orders,
        revenue=round(orders * spec.price, 2),
    )


def build_seed_products() -> dict[str, Product]:
    """Return the initial 20-product catalog keyed by product ID."""
    return {
        spec.id: Product(
            id=spec.id,
            name=spec.name,
            category=spec.category,
            price=spec.price,
            unit_cost=spec.unit_cost,
            stock=spec.stock,
            status=spec.status,
            supplier_max_restock=spec.supplier_max_restock,
        )
        for spec in _SPECS
    }


def build_seed_change_history() -> list[ChangeEvent]:
    """Return the initial price and status audit log."""
    return [
        ChangeEvent(
            id="CHG-001",
            timestamp="2026-11-04T09:15:00Z",
            product_id="SKU-010",
            actor="maya.lin",
            field="price",
            old_value="134.00",
            new_value="129.00",
            note="Seasonal price adjustment",
        ),
        ChangeEvent(
            id="CHG-002",
            timestamp="2026-11-11T14:30:00Z",
            product_id="SKU-016",
            actor="maya.lin",
            field="price",
            old_value="45.00",
            new_value="42.00",
            note="Matched competitor pricing",
        ),
        ChangeEvent(
            id="CHG-003",
            timestamp="2026-11-20T06:00:00Z",
            product_id="SKU-001",
            actor="pricing_sync_bot",
            field="price",
            old_value="99.00",
            new_value="139.00",
            note="Automated margin rule sync",
        ),
        ChangeEvent(
            id="CHG-004",
            timestamp="2026-11-22T02:10:00Z",
            product_id="SKU-014",
            actor="catalog_import_v2",
            field="status",
            old_value="active",
            new_value="hidden",
            note="Bulk catalog import",
        ),
    ]


def build_seed_restock_orders() -> list[RestockOrder]:
    """Return the initial restock orders."""
    return [
        RestockOrder(
            id="RO-001",
            product_id="SKU-008",
            quantity=300,
            unit_cost=28.00,
            total_cost=8400.00,
            status="received",
            created_at="2026-11-05T11:00:00Z",
            reason="Early November replenishment",
        ),
        RestockOrder(
            id="RO-002",
            product_id="SKU-019",
            quantity=300,
            unit_cost=6.00,
            total_cost=1800.00,
            status="open",
            created_at="2026-11-26T10:00:00Z",
            reason="Out-of-stock replenishment already in transit",
        ),
    ]


def build_seed_metrics() -> list[DailyMetric]:
    """Return 30 days of deterministic daily metrics for all 20 products."""
    return [
        _daily_metric_for_spec(spec, WINDOW_START + timedelta(days=day_idx), day_idx)
        for day_idx in range(WINDOW_DAYS)
        for spec in _SPECS
    ]
