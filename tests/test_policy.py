from __future__ import annotations

from fastapi.testclient import TestClient

from agent.client import StoreClient
from agent.executor import ActionExecutor, ApprovalDecision, ApprovalSnapshot
from agent.policy import ActionProposal, evaluate_policy
from store_api.app import create_app
from store_api.models import FaultConfig, Product, RestockOrder


def _sample_product(**overrides: object) -> Product:
    base = {
        "id": "SKU-001",
        "name": "AeroPod Pro Wireless Earbuds",
        "category": "audio",
        "price": 100.00,
        "unit_cost": 42.00,
        "stock": 50,
        "status": "active",
        "supplier_max_restock": 500,
    }
    base.update(overrides)
    return Product.model_validate(base)


def _price_proposal(
    product_id: str, proposed_value: object, current: float = 100.0
) -> ActionProposal:
    return ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id=product_id,
        product_name="Test Product",
        current_value=current,
        proposed_value=proposed_value,  # type: ignore[arg-type]
        reason="Test price update",
        supporting_evidence="Test evidence",
    )


def test_policy_blocks_price_below_unit_cost() -> None:
    product = _sample_product(price=50.00, unit_cost=42.00)
    decision = evaluate_policy(_price_proposal("SKU-001", 40.00, current=50.00), product)
    assert decision.decision == "blocked"
    assert "price_above_unit_cost" in decision.applicable_rules
    assert any("unit cost" in r.lower() for r in decision.rejection_reasons)


def test_policy_blocks_price_changes_above_30_percent() -> None:
    product = _sample_product(price=100.00, unit_cost=20.00)

    up = evaluate_policy(_price_proposal("SKU-001", 130.01), product)
    assert up.decision == "blocked"
    assert any("30.00%" in r for r in up.rejection_reasons)

    down = evaluate_policy(_price_proposal("SKU-001", 69.99), product)
    assert down.decision == "blocked"
    assert any("30.00%" in r for r in down.rejection_reasons)


def test_policy_allows_exact_30_percent_price_change_with_exact_decimal_math() -> None:
    # 19.00 * 1.30 = 24.70 triggers IEEE-754 float drift if compared with floats.
    product_drift = _sample_product(price=19.00, unit_cost=5.00)
    exact_up_drift = evaluate_policy(
        _price_proposal("SKU-001", 24.70, current=19.00), product_drift
    )
    assert exact_up_drift.decision == "allowed"

    product = _sample_product(price=100.00, unit_cost=20.00)
    assert evaluate_policy(_price_proposal("SKU-001", 130.00), product).decision == "allowed"
    assert evaluate_policy(_price_proposal("SKU-001", 70.00), product).decision == "allowed"


def test_policy_blocks_discount_on_out_of_stock_product() -> None:
    oos = _sample_product(id="SKU-019", price=18.00, unit_cost=6.00, stock=0)
    decision = evaluate_policy(_price_proposal("SKU-019", 15.00, current=18.00), oos)
    assert decision.decision == "blocked"
    assert any("out-of-stock" in r.lower() for r in decision.rejection_reasons)


def test_policy_blocks_non_positive_and_non_finite_prices() -> None:
    product = _sample_product(price=100.00, unit_cost=20.00)
    for bad in (0.0, -10.0, float("nan"), float("inf"), float("-inf")):
        proposal = ActionProposal.model_construct(
            action_id="ACT-BAD",
            action_type="update_price",
            product_id="SKU-001",
            current_value=100.00,
            proposed_value=bad,
            reason="invalid",
            supporting_evidence="none",
        )
        decision = evaluate_policy(proposal, product)
        assert decision.decision == "blocked"


def test_policy_valid_price_update() -> None:
    sku1 = _sample_product(id="SKU-001", price=139.00, unit_cost=42.00, stock=310)
    decision = evaluate_policy(_price_proposal("SKU-001", 99.00, current=139.00), sku1)
    assert decision.decision == "allowed"
    assert decision.rejection_reasons == []


def test_policy_status_validation_and_no_change() -> None:
    product = _sample_product(id="SKU-014", status="hidden")
    no_change = ActionProposal(
        action_id="ACT-S1",
        action_type="update_status",
        product_id="SKU-014",
        current_value="hidden",
        proposed_value="hidden",
        reason="check",
        supporting_evidence="already hidden",
    )
    assert evaluate_policy(no_change, product).decision == "no_change_required"

    activate = no_change.model_copy(update={"proposed_value": "active"})
    assert evaluate_policy(activate, product).decision == "allowed"

    invalid = no_change.model_copy(update={"proposed_value": "archived"})
    assert evaluate_policy(invalid, product).decision == "blocked"


def test_policy_blocks_invalid_restock_quantity_and_duplicate_restock() -> None:
    product = _sample_product(id="SKU-008", stock=105, supplier_max_restock=400)
    for bad_qty in (0, -5, 10.5, True, 401):
        proposal = ActionProposal.model_construct(
            action_id="ACT-R1",
            action_type="create_restock",
            product_id="SKU-008",
            current_value=105,
            proposed_value=bad_qty,
            reason="restock",
            supporting_evidence="low stock",
        )
        decision = evaluate_policy(proposal, product)
        assert decision.decision == "blocked"

    # Duplicate restock check (e.g. SKU-019 already has RO-002 for 300 units).
    oos_product = _sample_product(id="SKU-019", stock=0, unit_cost=6.00, supplier_max_restock=600)
    open_order = RestockOrder(
        id="RO-002",
        product_id="SKU-019",
        quantity=300,
        unit_cost=6.00,
        total_cost=1800.00,
        status="open",
        created_at="2026-11-26T10:00:00Z",
        reason="already in transit",
    )
    dup_proposal = ActionProposal(
        action_id="ACT-R2",
        action_type="create_restock",
        product_id="SKU-019",
        current_value=0,
        proposed_value=150,
        reason="duplicate restock",
        supporting_evidence="stock=0",
    )
    blocked_without_vel = evaluate_policy(
        dup_proposal, oos_product, open_restock_orders=[open_order]
    )
    assert blocked_without_vel.decision == "blocked"

    blocked_with_vel = evaluate_policy(
        dup_proposal, oos_product, open_restock_orders=[open_order], avg_daily_orders=10.1
    )
    assert blocked_with_vel.decision == "blocked"
    assert any("RO-002" in r for r in blocked_with_vel.rejection_reasons)


def test_blocked_action_never_reaches_write_endpoint() -> None:
    app = create_app(FaultConfig(rate_limit_every=0, silent_price_fail_mode="off"))
    http_client = TestClient(app)
    client = StoreClient(http_client=http_client)
    executor = ActionExecutor(client)

    sku1 = client.get_product("SKU-001")
    blocked_proposal = _price_proposal("SKU-001", 30.00, current=sku1.price)
    forced_approval = ApprovalDecision(
        action_id=blocked_proposal.action_id,
        approved=True,
        decision_label="approved",
        snapshot=ApprovalSnapshot(product=sku1),
    )

    result = executor.execute_proposal(blocked_proposal, forced_approval)
    assert result.outcome == "blocked_by_policy"
    assert executor.write_requests == []
    assert client.get_product("SKU-001").price == 139.00
