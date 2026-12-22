"""Use store measurements for facts and keep the model's explanations as hypotheses."""

from __future__ import annotations

from typing import Any

from agent.analysis import ChangeImpactReport, InventoryRiskReport, StorePerformanceReport
from agent.tools import InvestigationReport


def _change(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _summary(performance: StorePerformanceReport) -> str:
    before, after = performance.baseline_period, performance.recent_period
    if not before or not after or not before.observed_dates or not after.observed_dates:
        raise ValueError("Insufficient data for a period comparison.")
    return (
        f"Daily revenue changed from ${before.avg_daily_revenue:,.2f} "
        f"({before.start_date} to {before.end_date}) to ${after.avg_daily_revenue:,.2f} "
        f"({after.start_date} to {after.end_date}), {_change(performance.revenue_pct_change)}. "
        f"Daily page views {_change(performance.traffic_pct_change)}, "
        f"orders {_change(performance.orders_pct_change)}."
    )


def _history(event: ChangeImpactReport) -> str:
    return (
        f"{event.change_id} on {event.event_date} by {event.actor}: "
        f"{event.change_field} {event.old_value} -> {event.new_value}. "
        f"Orders {_change(event.orders_pct_change)}, conversion {_change(event.conversion_pct_change)}."
    )


def _inventory(risk: InventoryRiskReport) -> str:
    days = risk.estimated_coverage_days
    coverage = "unknown" if days is None else f"{days:.2f} days"
    return f"{risk.stock} units, {risk.avg_daily_orders:.2f} orders/day, coverage {coverage}."


def ground_report(report: InvestigationReport, results: dict[str, Any]) -> None:
    """Reject unsupported reports before proposals can enter the approval workflow."""
    missing = {"store_performance", "change_impacts", "inventory_risks"} - results.keys()
    if missing:
        raise ValueError(f"Missing analysis tools: {', '.join(sorted(missing))}.")

    performance = StorePerformanceReport.model_validate(results["store_performance"])
    report.store_performance_summary = _summary(performance)
    products = {p.product_id: p for p in performance.product_performances}
    changes = [ChangeImpactReport.model_validate(row) for row in results["change_impacts"]]
    risks = {
        r["product_id"]: InventoryRiskReport.model_validate(r) for r in results["inventory_risks"]
    }
    evidence = {}
    for finding in report.root_cause_findings:
        sku = finding.product_id
        product = products.get(sku)
        if not product or product.avg_daily_revenue_delta >= 0:
            raise ValueError(f"No measured revenue decline for {sku}.")
        finding.product_name = product.name
        finding.estimated_daily_revenue_impact = product.avg_daily_revenue_delta
        finding.confirmed_evidence = (
            f"Daily revenue ${product.baseline_avg_daily_revenue:,.2f} -> "
            f"${product.recent_avg_daily_revenue:,.2f}, orders {_change(product.orders_pct_change)}."
        )
        finding.historical_change_evidence = " ".join(
            _history(event) for event in changes if event.product_id == sku
        )
        evidence[sku] = f"{finding.confirmed_evidence} {finding.historical_change_evidence}".strip()

    for item in report.inventory_risks:
        risk = risks.get(item.product_id)
        if not risk or risk.risk_level == "healthy":
            raise ValueError(f"No measured inventory risk for {item.product_id}.")
        item.product_name = risk.product_name
        item.risk_type = risk.risk_level
        item.verified_metrics = _inventory(risk)
        orders = ", ".join(risk.open_restock_order_ids) or "none"
        item.open_restock_status = f"{orders} ({risk.open_restock_quantity} units)"
        item.recommended_action = risk.justification
        evidence.setdefault(item.product_id, item.verified_metrics + " " + item.open_restock_status)

    for action in report.proposed_actions:
        sku = action.product_id
        if sku not in evidence:
            raise ValueError(f"No supported finding for proposed action on {sku}.")
        action.supporting_evidence = evidence[sku]
        if action.action_type == "create_restock":
            risk = risks.get(sku)
            if (
                not risk
                or not risk.recommended_restock_quantity
                or (action.proposed_quantity != risk.recommended_restock_quantity)
            ):
                raise ValueError(f"Unsupported restock quantity for {sku}.")
            action.supporting_evidence = risk.justification
