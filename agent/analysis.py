from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field

from store_api.models import ChangeEvent, DailyMetric, Product, ProductStatus, RestockOrder

DEFAULT_RECENT_DAYS = 10
DEFAULT_STOCKOUT_THRESHOLD_DAYS = 7.0
DEFAULT_RESTOCK_TARGET_DAYS = 14

InventoryRiskLevel = Literal[
    "out_of_stock_unmitigated",
    "urgent_stockout_risk",
    "out_of_stock_insufficient_restock",
    "low_stock_restock_open",
    "out_of_stock_restock_open",
    "healthy",
]

_RISK_RANK: dict[InventoryRiskLevel, int] = {
    "out_of_stock_unmitigated": 0,
    "urgent_stockout_risk": 1,
    "out_of_stock_insufficient_restock": 2,
    "low_stock_restock_open": 3,
    "out_of_stock_restock_open": 4,
    "healthy": 5,
}


class PeriodMetricsSummary(BaseModel):
    """Aggregated performance metrics normalized by calendar days in a period."""

    start_date: str
    end_date: str
    days: int
    observed_dates: int
    total_revenue: float
    total_page_views: int
    total_add_to_carts: int
    total_orders: int
    avg_daily_revenue: float
    avg_daily_page_views: float
    avg_daily_orders: float
    weighted_conversion_rate: float | None
    average_order_value: float | None


class ProductPerformanceDelta(BaseModel):
    """Period-over-period performance comparison for a single SKU."""

    product_id: str
    name: str
    category: str
    status: ProductStatus
    current_price: float
    unit_cost: float
    stock: int
    baseline_avg_daily_revenue: float
    recent_avg_daily_revenue: float
    avg_daily_revenue_delta: float
    revenue_pct_change: float | None
    baseline_avg_daily_orders: float
    recent_avg_daily_orders: float
    orders_pct_change: float | None
    baseline_avg_daily_views: float
    recent_avg_daily_views: float
    views_pct_change: float | None
    baseline_conversion_rate: float | None
    recent_conversion_rate: float | None
    conversion_pct_change: float | None
    full_window_revenue: float
    revenue_share_pct: float | None
    baseline_revenue_share_pct: float | None
    recent_revenue_share_pct: float | None
    share_of_store_decline_pct: float | None


class StorePerformanceReport(BaseModel):
    """Store-wide period comparison and ranked product-level drivers."""

    dataset_start_date: str | None
    dataset_end_date: str | None
    total_days: int
    category_filter: str | None = None
    baseline_period: PeriodMetricsSummary | None
    recent_period: PeriodMetricsSummary | None
    avg_daily_revenue_delta: float | None
    revenue_pct_change: float | None
    traffic_pct_change: float | None
    orders_pct_change: float | None
    conversion_pct_change: float | None
    aov_pct_change: float | None
    product_performances: list[ProductPerformanceDelta] = Field(default_factory=list)


class ChangeImpactReport(BaseModel):
    """Before-and-after metrics around a single catalog change event."""

    change_id: str
    timestamp: str
    event_date: str
    product_id: str
    product_name: str
    actor: str
    change_field: Literal["price", "status"]
    old_value: str
    new_value: str
    note: str
    before: PeriodMetricsSummary | None
    after: PeriodMetricsSummary | None
    avg_daily_revenue_delta: float | None
    revenue_pct_change: float | None
    orders_pct_change: float | None
    views_pct_change: float | None
    conversion_pct_change: float | None
    impact_classification: str


class InventoryRiskReport(BaseModel):
    """Inventory runway and replenishment assessment for a single SKU."""

    product_id: str
    product_name: str
    category: str
    status: ProductStatus
    stock: int
    unit_cost: float
    supplier_max_restock: int
    avg_daily_orders: float
    active_avg_daily_orders: float
    estimated_coverage_days: float | None
    open_restock_order_ids: list[str] = Field(default_factory=list)
    open_restock_quantity: int
    effective_stock: int
    effective_coverage_days: float | None
    risk_level: InventoryRiskLevel
    target_coverage_days: int
    recommended_restock_quantity: int
    estimated_restock_cost: float
    justification: str


def _safe_div(numerator: float, denominator: float, digits: int = 4) -> float | None:
    if denominator == 0:
        return None
    return round(numerator / denominator, digits)


def _safe_pct_change(before: float | None, after: float | None) -> float | None:
    if before is None or after is None or before == 0:
        return None
    return round(((after - before) / before) * 100.0, 2)


def _calendar_days(start_iso: str, end_iso: str) -> int:
    start = date.fromisoformat(start_iso)
    end = date.fromisoformat(end_iso)
    return max(0, (end - start).days + 1)


def compute_period_summary(
    metrics: list[DailyMetric],
    start_date: str,
    end_date: str,
) -> PeriodMetricsSummary:
    """Compute normalized daily averages and ratios for metrics within [start_date, end_date]."""
    days = _calendar_days(start_date, end_date)
    scoped = [m for m in metrics if start_date <= m.date <= end_date]
    total_rev = round(sum(m.revenue for m in scoped), 2)
    total_views = sum(m.page_views for m in scoped)
    total_atc = sum(m.add_to_carts for m in scoped)
    total_orders = sum(m.orders for m in scoped)
    observed = len({m.date for m in scoped})

    avg_rev = round(total_rev / days, 2) if days > 0 else 0.0
    avg_views = round(total_views / days, 2) if days > 0 else 0.0
    avg_orders = round(total_orders / days, 2) if days > 0 else 0.0

    return PeriodMetricsSummary(
        start_date=start_date,
        end_date=end_date,
        days=days,
        observed_dates=observed,
        total_revenue=total_rev,
        total_page_views=total_views,
        total_add_to_carts=total_atc,
        total_orders=total_orders,
        avg_daily_revenue=avg_rev,
        avg_daily_page_views=avg_views,
        avg_daily_orders=avg_orders,
        weighted_conversion_rate=_safe_div(total_orders, total_views, digits=6),
        average_order_value=_safe_div(total_rev, total_orders, digits=2),
    )


def select_comparison_periods(
    dates: list[str],
    recent_days: int = DEFAULT_RECENT_DAYS,
) -> tuple[tuple[str, str] | None, tuple[str, str]]:
    """Select baseline and recent ISO date spans anchored at the dataset's latest date."""
    earliest = date.fromisoformat(min(dates))
    latest = date.fromisoformat(max(dates))
    total_span = (latest - earliest).days + 1
    if total_span <= 1:
        iso = latest.isoformat()
        return None, (iso, iso)

    effective_recent = min(max(1, recent_days), total_span - 1)
    if total_span <= recent_days:
        effective_recent = max(1, total_span // 2)

    recent_start = latest - timedelta(days=effective_recent - 1)
    baseline_end = recent_start - timedelta(days=1)
    return (earliest.isoformat(), baseline_end.isoformat()), (
        recent_start.isoformat(),
        latest.isoformat(),
    )


def _build_product_delta(
    product: Product,
    prod_metrics: list[DailyMetric],
    baseline_span: tuple[str, str] | None,
    recent_span: tuple[str, str],
    store_totals: tuple[float, float, float, float | None],
) -> ProductPerformanceDelta:
    full_store_rev, base_store_rev, rec_store_rev, store_rev_delta = store_totals
    recent = compute_period_summary(prod_metrics, recent_span[0], recent_span[1])
    if baseline_span is not None:
        baseline = compute_period_summary(prod_metrics, baseline_span[0], baseline_span[1])
    else:
        baseline = PeriodMetricsSummary(
            start_date=recent_span[0],
            end_date=recent_span[1],
            days=0,
            observed_dates=0,
            total_revenue=0.0,
            total_page_views=0,
            total_add_to_carts=0,
            total_orders=0,
            avg_daily_revenue=0.0,
            avg_daily_page_views=0.0,
            avg_daily_orders=0.0,
            weighted_conversion_rate=None,
            average_order_value=None,
        )

    rev_delta = round(recent.avg_daily_revenue - baseline.avg_daily_revenue, 2)
    full_prod_rev = round(sum(m.revenue for m in prod_metrics), 2)
    decline_share: float | None = None
    if store_rev_delta is not None and store_rev_delta < 0 and rev_delta < 0:
        decline_share = round((rev_delta / store_rev_delta) * 100.0, 2)

    return ProductPerformanceDelta(
        product_id=product.id,
        name=product.name,
        category=product.category,
        status=product.status,
        current_price=product.price,
        unit_cost=product.unit_cost,
        stock=product.stock,
        baseline_avg_daily_revenue=baseline.avg_daily_revenue,
        recent_avg_daily_revenue=recent.avg_daily_revenue,
        avg_daily_revenue_delta=rev_delta,
        revenue_pct_change=_safe_pct_change(
            baseline.avg_daily_revenue if baseline.days > 0 else None, recent.avg_daily_revenue
        ),
        baseline_avg_daily_orders=baseline.avg_daily_orders,
        recent_avg_daily_orders=recent.avg_daily_orders,
        orders_pct_change=_safe_pct_change(
            baseline.avg_daily_orders if baseline.days > 0 else None, recent.avg_daily_orders
        ),
        baseline_avg_daily_views=baseline.avg_daily_page_views,
        recent_avg_daily_views=recent.avg_daily_page_views,
        views_pct_change=_safe_pct_change(
            baseline.avg_daily_page_views if baseline.days > 0 else None,
            recent.avg_daily_page_views,
        ),
        baseline_conversion_rate=baseline.weighted_conversion_rate,
        recent_conversion_rate=recent.weighted_conversion_rate,
        conversion_pct_change=_safe_pct_change(
            baseline.weighted_conversion_rate, recent.weighted_conversion_rate
        ),
        full_window_revenue=full_prod_rev,
        revenue_share_pct=_safe_div(full_prod_rev * 100.0, full_store_rev, digits=2),
        baseline_revenue_share_pct=_safe_div(
            baseline.total_revenue * 100.0, base_store_rev, digits=2
        ),
        recent_revenue_share_pct=_safe_div(recent.total_revenue * 100.0, rec_store_rev, digits=2),
        share_of_store_decline_pct=decline_share,
    )


def analyze_store_performance(
    products: list[Product],
    metrics: list[DailyMetric],
    recent_days: int = DEFAULT_RECENT_DAYS,
    category: str | None = None,
) -> StorePerformanceReport:
    """Analyze store-wide and product-level performance between baseline and recent periods."""
    scoped_products = [p for p in products if category is None or p.category == category]
    product_ids = {p.id for p in scoped_products}
    scoped_metrics = [m for m in metrics if not products or m.product_id in product_ids]

    if not scoped_metrics:
        return StorePerformanceReport(
            dataset_start_date=None,
            dataset_end_date=None,
            total_days=0,
            category_filter=category,
            baseline_period=None,
            recent_period=None,
            avg_daily_revenue_delta=None,
            revenue_pct_change=None,
            traffic_pct_change=None,
            orders_pct_change=None,
            conversion_pct_change=None,
            aov_pct_change=None,
            product_performances=[],
        )

    dates = sorted({m.date for m in scoped_metrics})
    dataset_start, dataset_end = dates[0], dates[-1]
    total_days = _calendar_days(dataset_start, dataset_end)
    baseline_span, recent_span = select_comparison_periods(dates, recent_days=recent_days)

    recent_summary = compute_period_summary(scoped_metrics, recent_span[0], recent_span[1])
    baseline_summary = (
        compute_period_summary(scoped_metrics, baseline_span[0], baseline_span[1])
        if baseline_span is not None
        else None
    )

    rev_delta = (
        round(recent_summary.avg_daily_revenue - baseline_summary.avg_daily_revenue, 2)
        if baseline_summary is not None
        else None
    )

    metrics_by_sku: dict[str, list[DailyMetric]] = defaultdict(list)
    for row in scoped_metrics:
        metrics_by_sku[row.product_id].append(row)

    full_store_rev = round(sum(m.revenue for m in scoped_metrics), 2)
    base_store_rev = baseline_summary.total_revenue if baseline_summary else 0.0
    store_totals = (full_store_rev, base_store_rev, recent_summary.total_revenue, rev_delta)

    deltas = [
        _build_product_delta(
            product,
            metrics_by_sku.get(product.id, []),
            baseline_span,
            recent_span,
            store_totals,
        )
        for product in scoped_products
    ]
    deltas.sort(key=lambda item: (item.avg_daily_revenue_delta, -item.full_window_revenue))

    return StorePerformanceReport(
        dataset_start_date=dataset_start,
        dataset_end_date=dataset_end,
        total_days=total_days,
        category_filter=category,
        baseline_period=baseline_summary,
        recent_period=recent_summary,
        avg_daily_revenue_delta=rev_delta,
        revenue_pct_change=(
            _safe_pct_change(baseline_summary.avg_daily_revenue, recent_summary.avg_daily_revenue)
            if baseline_summary
            else None
        ),
        traffic_pct_change=(
            _safe_pct_change(
                baseline_summary.avg_daily_page_views, recent_summary.avg_daily_page_views
            )
            if baseline_summary
            else None
        ),
        orders_pct_change=(
            _safe_pct_change(baseline_summary.avg_daily_orders, recent_summary.avg_daily_orders)
            if baseline_summary
            else None
        ),
        conversion_pct_change=(
            _safe_pct_change(
                baseline_summary.weighted_conversion_rate,
                recent_summary.weighted_conversion_rate,
            )
            if baseline_summary
            else None
        ),
        aov_pct_change=(
            _safe_pct_change(
                baseline_summary.average_order_value, recent_summary.average_order_value
            )
            if baseline_summary
            else None
        ),
        product_performances=deltas,
    )


def _classify_change_impact(
    before: PeriodMetricsSummary | None,
    after: PeriodMetricsSummary | None,
    rev_pct: float | None,
    orders_pct: float | None,
) -> str:
    if before is None or after is None or before.days == 0 or after.days == 0:
        return "insufficient_data"
    if before.avg_daily_orders > 0 and after.avg_daily_orders == 0:
        return "total_stoppage"
    if (rev_pct is not None and rev_pct <= -25.0) or (
        orders_pct is not None and orders_pct <= -25.0
    ):
        return "severe_decline"
    return "stable_or_positive"


def analyze_change_impacts(
    products: list[Product],
    metrics: list[DailyMetric],
    change_history: list[ChangeEvent],
    product_id: str | None = None,
) -> list[ChangeImpactReport]:
    """Evaluate before-and-after product performance around each recorded historical change."""
    if not metrics or not change_history:
        return []

    dates = sorted({m.date for m in metrics})
    window_start = date.fromisoformat(dates[0])
    window_end = date.fromisoformat(dates[-1])
    product_map = {p.id: p for p in products}

    metrics_by_sku: dict[str, list[DailyMetric]] = defaultdict(list)
    for row in metrics:
        metrics_by_sku[row.product_id].append(row)

    events = [e for e in change_history if product_id is None or e.product_id == product_id]
    reports: list[ChangeImpactReport] = []

    for event in events:
        ev_date_str = event.timestamp[:10]
        ev_date = date.fromisoformat(ev_date_str)
        sku_metrics = metrics_by_sku.get(event.product_id, [])

        before_end = min(window_end, ev_date - timedelta(days=1))
        before = (
            compute_period_summary(sku_metrics, window_start.isoformat(), before_end.isoformat())
            if before_end >= window_start
            else None
        )

        after_start = max(window_start, ev_date)
        after = (
            compute_period_summary(sku_metrics, after_start.isoformat(), window_end.isoformat())
            if after_start <= window_end
            else None
        )

        rev_delta = (
            round(after.avg_daily_revenue - before.avg_daily_revenue, 2)
            if before and after
            else None
        )
        rev_pct = (
            _safe_pct_change(before.avg_daily_revenue, after.avg_daily_revenue)
            if before and after
            else None
        )
        orders_pct = (
            _safe_pct_change(before.avg_daily_orders, after.avg_daily_orders)
            if before and after
            else None
        )
        views_pct = (
            _safe_pct_change(before.avg_daily_page_views, after.avg_daily_page_views)
            if before and after
            else None
        )
        conv_pct = (
            _safe_pct_change(before.weighted_conversion_rate, after.weighted_conversion_rate)
            if before and after
            else None
        )
        product = product_map.get(event.product_id)

        reports.append(
            ChangeImpactReport(
                change_id=event.id,
                timestamp=event.timestamp,
                event_date=ev_date_str,
                product_id=event.product_id,
                product_name=product.name if product else event.product_id,
                actor=event.actor,
                change_field=event.field,
                old_value=event.old_value,
                new_value=event.new_value,
                note=event.note,
                before=before,
                after=after,
                avg_daily_revenue_delta=rev_delta,
                revenue_pct_change=rev_pct,
                orders_pct_change=orders_pct,
                views_pct_change=views_pct,
                conversion_pct_change=conv_pct,
                impact_classification=_classify_change_impact(before, after, rev_pct, orders_pct),
            )
        )

    reports.sort(
        key=lambda r: r.avg_daily_revenue_delta if r.avg_daily_revenue_delta is not None else 0.0
    )
    return reports


def _classify_inventory_risk(
    stock: int,
    open_qty: int,
    coverage_days: float | None,
    effective_coverage_days: float | None,
    threshold_days: float,
) -> InventoryRiskLevel:
    if stock == 0:
        if open_qty == 0:
            return "out_of_stock_unmitigated"
        if effective_coverage_days is not None and effective_coverage_days < threshold_days:
            return "out_of_stock_insufficient_restock"
        return "out_of_stock_restock_open"

    if coverage_days is not None and coverage_days <= threshold_days:
        if effective_coverage_days is not None and effective_coverage_days > threshold_days:
            return "low_stock_restock_open"
        return "urgent_stockout_risk"

    return "healthy"


def _compute_restock_recommendation(
    product: Product,
    avg_daily_orders: float,
    effective_stock: int,
    risk_level: InventoryRiskLevel,
    target_days: int,
) -> tuple[int, str]:
    if avg_daily_orders <= 0:
        return 0, "No recent unit demand observed."

    target_units = math.ceil(avg_daily_orders * target_days)
    if risk_level in ("healthy", "out_of_stock_restock_open", "low_stock_restock_open"):
        if effective_stock >= target_units:
            return 0, (
                f"Effective stock ({effective_stock} units) already meets or exceeds the "
                f"{target_days}-day target ({target_units} units)."
            )
        return 0, f"Inventory coverage is above the urgent threshold ({risk_level})."

    if product.status == "hidden":
        return 0, "Product is currently hidden; evaluate visibility before placing restock."

    needed = max(0, target_units - effective_stock)
    qty = min(needed, product.supplier_max_restock)
    if qty <= 0:
        return 0, "No additional units required."

    cap_note = (
        f" (capped at supplier max {product.supplier_max_restock})"
        if needed > product.supplier_max_restock
        else ""
    )
    return qty, (
        f"Target {target_days}-day supply is {target_units} units "
        f"({avg_daily_orders:.2f} orders/day * {target_days}d). "
        f"Effective stock is {effective_stock}; order {qty} units{cap_note}."
    )


def analyze_inventory_risks(
    products: list[Product],
    metrics: list[DailyMetric],
    restock_orders: list[RestockOrder],
    stockout_threshold_days: float = DEFAULT_STOCKOUT_THRESHOLD_DAYS,
    target_coverage_days: int = DEFAULT_RESTOCK_TARGET_DAYS,
) -> list[InventoryRiskReport]:
    """Calculate SKU sales velocity, inventory coverage in days, open orders, and restock needs."""
    dates = sorted({m.date for m in metrics})
    total_days = _calendar_days(dates[0], dates[-1]) if dates else 0

    metrics_by_sku: dict[str, list[DailyMetric]] = defaultdict(list)
    for row in metrics:
        metrics_by_sku[row.product_id].append(row)

    open_orders_by_sku: dict[str, list[RestockOrder]] = defaultdict(list)
    for order in restock_orders:
        if order.status == "open":
            open_orders_by_sku[order.product_id].append(order)

    reports: list[InventoryRiskReport] = []
    for product in products:
        sku_metrics = metrics_by_sku.get(product.id, [])
        total_orders = sum(m.orders for m in sku_metrics)
        avg_daily = round(total_orders / total_days, 2) if total_days > 0 else 0.0
        active_days = sum(1 for m in sku_metrics if m.page_views > 0 or m.orders > 0)
        active_avg = round(total_orders / active_days, 2) if active_days > 0 else 0.0

        coverage = round(product.stock / avg_daily, 2) if avg_daily > 0 else None
        open_orders = open_orders_by_sku.get(product.id, [])
        open_qty = sum(o.quantity for o in open_orders)
        effective_stock = product.stock + open_qty
        effective_cov = round(effective_stock / avg_daily, 2) if avg_daily > 0 else None

        risk_level = _classify_inventory_risk(
            product.stock, open_qty, coverage, effective_cov, stockout_threshold_days
        )
        rec_qty, justification = _compute_restock_recommendation(
            product, avg_daily, effective_stock, risk_level, target_coverage_days
        )

        reports.append(
            InventoryRiskReport(
                product_id=product.id,
                product_name=product.name,
                category=product.category,
                status=product.status,
                stock=product.stock,
                unit_cost=product.unit_cost,
                supplier_max_restock=product.supplier_max_restock,
                avg_daily_orders=avg_daily,
                active_avg_daily_orders=active_avg,
                estimated_coverage_days=coverage,
                open_restock_order_ids=[o.id for o in open_orders],
                open_restock_quantity=open_qty,
                effective_stock=effective_stock,
                effective_coverage_days=effective_cov,
                risk_level=risk_level,
                target_coverage_days=target_coverage_days,
                recommended_restock_quantity=rec_qty,
                estimated_restock_cost=round(rec_qty * product.unit_cost, 2),
                justification=justification,
            )
        )

    reports.sort(
        key=lambda r: (
            _RISK_RANK[r.risk_level],
            r.estimated_coverage_days if r.estimated_coverage_days is not None else float("inf"),
        )
    )
    return reports
