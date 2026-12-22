from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field, StrictInt

from store_api.models import Product, RestockOrder

ActionType = Literal["update_price", "update_status", "create_restock"]
PolicyOutcome = Literal["allowed", "blocked", "no_change_required"]

MAX_PRICE_CHANGE_RATIO = Decimal("0.30")
DEFAULT_RESTOCK_TARGET_DAYS = 14


def to_cents(amount: float | Decimal) -> Decimal:
    """Convert a numeric dollar value to exact 2-decimal-place Decimal cents."""
    return Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


class ActionProposal(BaseModel):
    """Structured corrective action proposed for policy check and human approval."""

    action_id: str
    action_type: ActionType
    product_id: str
    product_name: str = ""
    current_value: StrictInt | float | str
    proposed_value: StrictInt | float | str
    reason: str
    supporting_evidence: str
    estimated_cost: float | None = None


class PolicyDecision(BaseModel):
    """Structured result of deterministic policy evaluation."""

    action_id: str
    decision: PolicyOutcome
    applicable_rules: list[str]
    rejection_reasons: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


def _parse_positive_price_cents(raw_value: object) -> tuple[Decimal | None, str | None]:
    if isinstance(raw_value, bool):
        return None, f"Invalid boolean price: {raw_value!r}."
    if isinstance(raw_value, (int, float, Decimal)):
        numeric_price = float(raw_value)
    elif isinstance(raw_value, str):
        try:
            numeric_price = float(raw_value)
        except ValueError:
            return None, f"Invalid non-numeric price: {raw_value!r}."
    else:
        return None, f"Invalid price type: {raw_value!r}."

    if not math.isfinite(numeric_price) or numeric_price <= 0:
        return None, f"Proposed price {raw_value!r} must be a positive finite number."

    proposed_cents = to_cents(numeric_price)
    if proposed_cents <= Decimal("0.00"):
        return None, f"Proposed price ${proposed_cents} rounds to $0.00 or less."
    return proposed_cents, None


def _evaluate_price_policy(proposal: ActionProposal, product: Product) -> PolicyDecision:
    rules = [
        "price_positive_finite",
        "price_above_unit_cost",
        "price_max_change_30pct",
        "no_discount_when_out_of_stock",
    ]
    proposed_cents, parse_error = _parse_positive_price_cents(proposal.proposed_value)
    if parse_error is not None or proposed_cents is None:
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="blocked",
            applicable_rules=rules,
            rejection_reasons=[parse_error or "Invalid price."],
        )

    reasons: list[str] = []
    unit_cost_cents = to_cents(product.unit_cost)
    current_cents = to_cents(product.price)

    if proposed_cents < unit_cost_cents:
        reasons.append(f"Proposed price ${proposed_cents} is below unit cost ${unit_cost_cents}.")

    if current_cents > Decimal("0.00"):
        pct_ratio = abs(proposed_cents - current_cents) / current_cents
        if pct_ratio > MAX_PRICE_CHANGE_RATIO:
            pct_display = (pct_ratio * Decimal(100)).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            )
            reasons.append(
                f"Price change of {pct_display}% exceeds the 30.00% limit from ${current_cents}."
            )

    if product.stock <= 0 and proposed_cents < current_cents:
        reasons.append(
            f"Cannot discount out-of-stock product {product.id} (stock={product.stock})."
        )

    if reasons:
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="blocked",
            applicable_rules=rules,
            rejection_reasons=reasons,
        )

    if proposed_cents == current_cents:
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="no_change_required",
            applicable_rules=rules,
            notes=[f"Product {product.id} price is already ${current_cents}."],
        )

    return PolicyDecision(
        action_id=proposal.action_id,
        decision="allowed",
        applicable_rules=rules,
    )


def _evaluate_status_policy(proposal: ActionProposal, product: Product) -> PolicyDecision:
    rules = ["valid_status", "status_change_needed"]
    requested = proposal.proposed_value
    if not isinstance(requested, str) or requested not in ("active", "hidden"):
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="blocked",
            applicable_rules=rules,
            rejection_reasons=[f"Invalid status {requested!r}; expected 'active' or 'hidden'."],
        )

    if requested == product.status:
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="no_change_required",
            applicable_rules=rules,
            notes=[f"Product {product.id} status is already '{product.status}'."],
        )

    return PolicyDecision(
        action_id=proposal.action_id,
        decision="allowed",
        applicable_rules=rules,
    )


def _evaluate_restock_policy(
    proposal: ActionProposal,
    product: Product,
    open_restock_orders: list[RestockOrder],
    avg_daily_orders: float | None,
    target_coverage_days: int,
) -> PolicyDecision:
    rules = [
        "restock_positive_integer",
        "restock_within_supplier_max",
        "no_duplicate_restock",
    ]
    reasons: list[str] = []
    qty = proposal.proposed_value

    if isinstance(qty, bool) or not isinstance(qty, int) or qty <= 0:
        reasons.append(f"Restock quantity {qty!r} must be a positive integer.")
    elif qty > product.supplier_max_restock:
        reasons.append(
            f"Requested quantity {qty} exceeds supplier maximum of {product.supplier_max_restock}."
        )

    matching_open = [
        o for o in open_restock_orders if o.product_id == product.id and o.status == "open"
    ]
    if matching_open:
        open_qty = sum(o.quantity for o in matching_open)
        order_ids = ", ".join(o.id for o in matching_open)
        if avg_daily_orders is None or avg_daily_orders <= 0:
            reasons.append(
                f"Product {product.id} already has open restock order(s) [{order_ids}] "
                f"for {open_qty} units."
            )
        else:
            target_units = math.ceil(avg_daily_orders * target_coverage_days)
            effective_stock = product.stock + open_qty
            if effective_stock >= target_units:
                reasons.append(
                    f"Product {product.id} already has sufficient incoming replenishment "
                    f"[{order_ids}] ({open_qty} units; effective stock {effective_stock} >= "
                    f"{target_coverage_days}-day target {target_units})."
                )

    if reasons:
        return PolicyDecision(
            action_id=proposal.action_id,
            decision="blocked",
            applicable_rules=rules,
            rejection_reasons=reasons,
        )

    return PolicyDecision(
        action_id=proposal.action_id,
        decision="allowed",
        applicable_rules=rules,
    )


def evaluate_policy(
    proposal: ActionProposal,
    product: Product,
    open_restock_orders: list[RestockOrder] | None = None,
    avg_daily_orders: float | None = None,
    target_coverage_days: int = DEFAULT_RESTOCK_TARGET_DAYS,
) -> PolicyDecision:
    """Deterministically validate an action proposal against mandatory store safety rules."""
    if proposal.action_type == "update_price":
        return _evaluate_price_policy(proposal, product)
    if proposal.action_type == "update_status":
        return _evaluate_status_policy(proposal, product)
    if proposal.action_type == "create_restock":
        return _evaluate_restock_policy(
            proposal,
            product,
            open_restock_orders or [],
            avg_daily_orders,
            target_coverage_days,
        )
    return PolicyDecision(
        action_id=proposal.action_id,
        decision="blocked",
        applicable_rules=[],
        rejection_reasons=[f"Unsupported action_type: {proposal.action_type!r}."],
    )
