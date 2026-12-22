from __future__ import annotations

from agent.analysis import (
    analyze_change_impacts,
    analyze_inventory_risks,
    analyze_store_performance,
    compute_period_summary,
)
from store_api.models import DailyMetric, Product
from store_api.seed import (
    build_seed_change_history,
    build_seed_metrics,
    build_seed_products,
    build_seed_restock_orders,
)


def test_analysis_matches_seed_aggregate_and_decline_drivers() -> None:
    products = list(build_seed_products().values())
    metrics = build_seed_metrics()

    perf = analyze_store_performance(products, metrics, recent_days=10)
    assert perf.dataset_start_date == "2026-11-01"
    assert perf.dataset_end_date == "2026-11-30"
    assert perf.total_days == 30
    assert perf.baseline_period is not None
    assert perf.recent_period is not None
    assert perf.baseline_period.days == 20
    assert perf.recent_period.days == 10

    expected_base_rev = round(sum(m.revenue for m in metrics if m.date <= "2026-11-20") / 20, 2)
    expected_recent_rev = round(sum(m.revenue for m in metrics if m.date >= "2026-11-21") / 10, 2)
    assert perf.baseline_period.avg_daily_revenue == expected_base_rev
    assert perf.recent_period.avg_daily_revenue == expected_recent_rev
    assert perf.revenue_pct_change is not None
    assert -22.0 <= perf.revenue_pct_change <= -17.0
    assert perf.traffic_pct_change is not None
    assert abs(perf.traffic_pct_change) <= 5.0
    assert perf.orders_pct_change is not None
    assert perf.orders_pct_change < -15.0

    # Top 2 revenue decline drivers should be SKU-001 (price hike) and SKU-014 (hidden).
    top_drops = [p.product_id for p in perf.product_performances[:2]]
    assert top_drops == ["SKU-001", "SKU-014"]
    sku1_perf = perf.product_performances[0]
    assert sku1_perf.avg_daily_revenue_delta < -2000.0
    assert sku1_perf.conversion_pct_change is not None
    assert sku1_perf.conversion_pct_change < -65.0


def test_analysis_change_impacts_and_inventory_risks() -> None:
    products = list(build_seed_products().values())
    metrics = build_seed_metrics()
    history = build_seed_change_history()
    restocks = build_seed_restock_orders()

    # Historical change impact analysis catches SKU-001 price hike and SKU-014 hiding.
    impacts = analyze_change_impacts(products, metrics, history)
    impact_by_sku = {i.product_id: i for i in impacts}
    assert impact_by_sku["SKU-001"].impact_classification == "severe_decline"
    assert impact_by_sku["SKU-001"].before is not None
    assert impact_by_sku["SKU-001"].after is not None
    assert impact_by_sku["SKU-001"].before.days == 19
    assert impact_by_sku["SKU-001"].after.days == 11
    assert impact_by_sku["SKU-001"].orders_pct_change is not None
    assert impact_by_sku["SKU-001"].orders_pct_change < -70.0

    assert impact_by_sku["SKU-014"].impact_classification == "total_stoppage"
    assert impact_by_sku["SKU-014"].after is not None
    assert impact_by_sku["SKU-014"].after.avg_daily_orders == 0.0

    # Inventory risk analysis flags SKU-008 stockout and recognizes SKU-019 open RO-002.
    risks = analyze_inventory_risks(products, metrics, restocks)
    risk_by_sku = {r.product_id: r for r in risks}

    sku8_risk = risk_by_sku["SKU-008"]
    assert sku8_risk.risk_level == "urgent_stockout_risk"
    assert sku8_risk.estimated_coverage_days is not None
    assert 2.5 <= sku8_risk.estimated_coverage_days <= 3.5
    assert sku8_risk.open_restock_quantity == 0
    assert sku8_risk.recommended_restock_quantity > 0

    sku19_risk = risk_by_sku["SKU-019"]
    assert sku19_risk.risk_level == "out_of_stock_restock_open"
    assert sku19_risk.open_restock_order_ids == ["RO-002"]
    assert sku19_risk.open_restock_quantity == 300
    assert sku19_risk.recommended_restock_quantity == 0


def test_analysis_handles_empty_single_day_missing_dates_and_zero_denominators() -> None:
    prod = Product(
        id="SKU-ZERO",
        name="Zero Sales Item",
        category="test",
        price=25.0,
        unit_cost=10.0,
        stock=10,
        status="active",
        supplier_max_restock=100,
    )

    # Empty metrics dataset.
    empty_perf = analyze_store_performance([prod], [])
    assert empty_perf.total_days == 0
    assert empty_perf.baseline_period is None
    assert empty_perf.recent_period is None
    assert empty_perf.revenue_pct_change is None

    empty_risks = analyze_inventory_risks([prod], [], [])
    assert empty_risks[0].avg_daily_orders == 0.0
    assert empty_risks[0].estimated_coverage_days is None

    # Single-day dataset with zero views and zero orders.
    one_day = [
        DailyMetric(
            date="2024-05-01",
            product_id="SKU-ZERO",
            page_views=0,
            add_to_carts=0,
            orders=0,
            revenue=0.0,
        )
    ]
    single_perf = analyze_store_performance([prod], one_day)
    assert single_perf.total_days == 1
    assert single_perf.baseline_period is None
    assert single_perf.recent_period is not None
    assert single_perf.recent_period.weighted_conversion_rate is None
    assert single_perf.recent_period.average_order_value is None

    # Missing dates inside a 4-day window normalize by calendar days (4), not row count (2).
    sparse_metrics = [
        DailyMetric(
            date="2028-01-01",
            product_id="SKU-ZERO",
            page_views=100,
            add_to_carts=10,
            orders=4,
            revenue=100.0,
        ),
        DailyMetric(
            date="2028-01-04",
            product_id="SKU-ZERO",
            page_views=100,
            add_to_carts=10,
            orders=4,
            revenue=100.0,
        ),
    ]
    summary = compute_period_summary(sparse_metrics, "2028-01-01", "2028-01-04")
    assert summary.days == 4
    assert summary.observed_dates == 2
    assert summary.avg_daily_revenue == 50.0
    assert summary.avg_daily_orders == 2.0
    assert summary.weighted_conversion_rate == 0.04
    assert summary.average_order_value == 25.0
