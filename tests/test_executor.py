from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from agent.cli import parse_approval_input
from agent.client import RejectedRequestError, StoreClient
from agent.executor import ActionExecutor, ApprovalDecision, ApprovalSnapshot
from agent.policy import ActionProposal
from store_api.app import create_app
from store_api.models import FaultConfig, RestockOrder


def _build_client(
    *,
    rate_limit_every: int = 0,
    silent_price_fail_mode: str = "first_write",
    status_lag_seconds: float = 0.0,
    now_ref: list[float] | None = None,
) -> tuple[TestClient, StoreClient, list[float]]:
    clock_state = now_ref if now_ref is not None else [100.0]
    app = create_app(
        FaultConfig(
            rate_limit_every=rate_limit_every,
            silent_price_fail_mode=silent_price_fail_mode,  # type: ignore[arg-type]
            status_lag_seconds=status_lag_seconds,
        ),
        clock=lambda: clock_state[0],
    )
    http_client = TestClient(app)

    def fake_sleep(seconds: float) -> None:
        clock_state[0] += seconds

    store_client = StoreClient(http_client=http_client, sleep=fake_sleep)
    return http_client, store_client, clock_state


def test_parse_approval_input_rejects_empty_and_ambiguous() -> None:
    assert parse_approval_input("y") is True
    assert parse_approval_input(" YES ") is True
    for rejected in ("", "   ", "n", "no", "maybe", "ok", "1", "yes please"):
        assert parse_approval_input(rejected) is False


def test_rejected_and_unapproved_actions_perform_no_writes() -> None:
    http_client, client, _ = _build_client()
    executor = ActionExecutor(client)

    sku1 = client.get_product("SKU-001")
    proposal = ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id="SKU-001",
        product_name=sku1.name,
        current_value=sku1.price,
        proposed_value=99.00,
        reason="Revert spike",
        supporting_evidence="Conversion fell",
    )

    rejected = ApprovalDecision(
        action_id="ACT-001",
        approved=False,
        decision_label="rejected",
        reason="User declined",
        snapshot=ApprovalSnapshot(product=sku1),
    )
    res_rejected = executor.execute_proposal(proposal, rejected)
    res_none = executor.execute_proposal(proposal, None)

    assert res_rejected.outcome == "rejected_by_human"
    assert res_none.outcome == "rejected_by_human"
    assert executor.write_requests == []
    assert http_client.get("/products/SKU-001").json()["price"] == 139.00


def test_changed_relevant_state_invalidates_stale_approval() -> None:
    http_client, client, _ = _build_client(silent_price_fail_mode="off")
    executor = ActionExecutor(client)

    sku1_at_approval = client.get_product("SKU-001")
    proposal = ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id="SKU-001",
        product_name=sku1_at_approval.name,
        current_value=139.00,
        proposed_value=99.00,
        reason="Revert price",
        supporting_evidence="Drop after hike",
    )
    approval = ApprovalDecision(
        action_id="ACT-001",
        approved=True,
        decision_label="approved",
        snapshot=ApprovalSnapshot(product=sku1_at_approval),
    )

    # Simulate external price change between human approval and execution (139 -> 120).
    http_client.patch(
        "/products/SKU-001/price", json={"price": 120.00, "reason": "concurrent edit"}
    )

    reconfirm_calls: list[str] = []
    res_declined = executor.execute_proposal(
        proposal,
        approval,
        reconfirm_callback=lambda _p, _prod, _pol, diff: reconfirm_calls.append(diff) or False,
    )
    assert res_declined.outcome == "rejected_by_human"
    assert len(reconfirm_calls) == 1
    assert "139.00 -> 120.00" in reconfirm_calls[0]
    assert executor.write_requests == []
    assert http_client.get("/products/SKU-001").json()["price"] == 120.00

    # If user re-confirms after seeing updated state, execution proceeds cleanly.
    res_reconfirmed = executor.execute_proposal(
        proposal,
        approval,
        reconfirm_callback=lambda _p, _prod, _pol, _diff: True,
    )
    assert res_reconfirmed.outcome == "verified_success"
    assert http_client.get("/products/SKU-001").json()["price"] == 99.00


def test_first_silent_price_failure_recovers_and_always_mode_fails() -> None:
    http_client, client, _ = _build_client(silent_price_fail_mode="first_write")
    executor = ActionExecutor(client)

    sku1 = client.get_product("SKU-001")
    proposal = ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id="SKU-001",
        product_name=sku1.name,
        current_value=sku1.price,
        proposed_value=99.00,
        reason="Revert 40% hike",
        supporting_evidence="Conversion dropped",
    )
    approval = ApprovalDecision(
        action_id="ACT-001",
        approved=True,
        decision_label="approved",
        snapshot=ApprovalSnapshot(product=sku1),
    )

    res = executor.execute_proposal(proposal, approval)
    assert res.outcome == "verified_success"
    assert res.final_observed_value == 99.00
    assert len(executor.write_requests) == 2
    assert len(executor.verification_attempts) == 2
    assert executor.verification_attempts[0].verified is False
    assert executor.verification_attempts[1].verified is True

    # Reset and switch to permanent silent price failure mode ("always").
    http_client.post("/admin/reset")
    http_client.post("/admin/faults", json={"silent_price_fail_mode": "always"})
    executor_always = ActionExecutor(client)
    sku1_fresh = client.get_product("SKU-001")
    res_always = executor_always.execute_proposal(
        proposal,
        ApprovalDecision(
            action_id="ACT-001",
            approved=True,
            decision_label="approved",
            snapshot=ApprovalSnapshot(product=sku1_fresh),
        ),
    )
    assert res_always.outcome == "verification_failed"
    assert res_always.final_observed_value == 139.00
    assert client.get_product("SKU-001").price == 139.00


def test_delayed_status_propagation_polls_without_resubmitting() -> None:
    now_ref = [100.0]
    _http_client, client, _ = _build_client(status_lag_seconds=2.0, now_ref=now_ref)
    executor = ActionExecutor(
        client,
        sleep=lambda s: now_ref.__setitem__(0, now_ref[0] + s),
        clock=lambda: now_ref[0],
        status_poll_interval=0.5,
        status_timeout=5.0,
    )

    sku14 = client.get_product("SKU-014")
    proposal = ActionProposal(
        action_id="ACT-002",
        action_type="update_status",
        product_id="SKU-014",
        product_name=sku14.name,
        current_value="hidden",
        proposed_value="active",
        reason="Restore unintentionally hidden SKU",
        supporting_evidence="Bulk catalog import hid SKU-014",
    )
    res = executor.execute_proposal(
        proposal,
        ApprovalDecision(
            action_id="ACT-002",
            approved=True,
            decision_label="approved",
            snapshot=ApprovalSnapshot(product=sku14),
        ),
    )
    assert res.outcome == "verified_success"
    assert res.final_observed_value == "active"
    # PATCH sent only once while polling waited for propagation.
    assert len(executor.write_requests) == 1
    assert len(executor.verification_attempts) == 5
    assert executor.verification_attempts[-1].verified is True

    # Bounded timeout fails cleanly when status lag exceeds verification window.
    now2 = [200.0]
    _http_client2, client2, _ = _build_client(status_lag_seconds=10.0, now_ref=now2)
    _http_client2.post("/admin/faults", json={"status_lag_seconds": 10.0})
    executor_timeout = ActionExecutor(
        client2,
        sleep=lambda s: now2.__setitem__(0, now2[0] + s),
        clock=lambda: now2[0],
        status_poll_interval=0.5,
        status_timeout=1.5,
    )
    sku14_b = client2.get_product("SKU-014")
    res_timeout = executor_timeout.execute_proposal(
        proposal,
        ApprovalDecision(
            action_id="ACT-002",
            approved=True,
            decision_label="approved",
            snapshot=ApprovalSnapshot(product=sku14_b),
        ),
    )
    assert res_timeout.outcome == "verification_failed"
    assert res_timeout.final_observed_value == "hidden"


def test_rate_limit_429_retries_and_422_does_not_retry() -> None:
    _http_client, client, _ = _build_client(rate_limit_every=3)
    for _ in range(6):
        products = client.list_products()
        assert len(products) == 20
    assert len(client.retry_events) >= 2
    assert all(e.status_code == 429 for e in client.retry_events)
    assert all(e.wait_seconds == 1.0 for e in client.retry_events)

    # Fallback backoff when Retry-After header is absent, and zero retries on 422.
    calls = {"429": 0, "422": 0}
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/products":
            calls["429"] += 1
            if calls["429"] == 1:
                return httpx.Response(429, json={"detail": "slow down"})
            return httpx.Response(200, json=[])
        calls["422"] += 1
        return httpx.Response(422, json={"detail": "Invalid quantity"})

    mock_http = httpx.Client(base_url="http://mock", transport=httpx.MockTransport(handler))
    mock_client = StoreClient(http_client=mock_http, base_backoff_seconds=0.25, sleep=slept.append)
    assert mock_client.list_products() == []
    assert slept == [0.25]

    try:
        mock_client.create_restock_order("SKU-008", 0)
        raise AssertionError("Expected RejectedRequestError")
    except RejectedRequestError as exc:
        assert exc.status_code == 422
    assert calls["422"] == 1


def test_restock_verification_and_non_idempotent_timeout_reconciliation() -> None:
    _http_client, client, _ = _build_client(
        rate_limit_every=7, silent_price_fail_mode="first_write"
    )
    executor = ActionExecutor(client)

    sku8 = client.get_product("SKU-008")
    restock_prop = ActionProposal(
        action_id="ACT-003",
        action_type="create_restock",
        product_id="SKU-008",
        product_name=sku8.name,
        current_value=sku8.stock,
        proposed_value=381,
        reason="Replenish to 14-day target",
        supporting_evidence="3.0 days of stock left",
        estimated_cost=round(381 * sku8.unit_cost, 2),
    )
    res = executor.execute_proposal(
        restock_prop,
        ApprovalDecision(
            action_id="ACT-003",
            approved=True,
            decision_label="approved",
            snapshot=ApprovalSnapshot(product=sku8, open_restock_orders=[]),
        ),
    )
    assert res.outcome == "verified_success"
    assert res.final_observed_value["quantity"] == 381
    assert res.final_observed_value["status"] == "open"
    assert res.final_observed_value["physical_stock"] == 105
    assert client.get_product("SKU-008").stock == 105

    # Ambiguous timeout on POST /restock-orders must NOT blindly retry POST; reconcile instead.
    for order_present_on_reconcile, expected_outcome in (
        (True, "verified_success"),
        (False, "outcome_unknown"),
    ):
        post_count = {"n": 0}

        def timeout_handler(
            request: httpx.Request,
            _present: bool = order_present_on_reconcile,
            _counter: dict[str, int] = post_count,
        ) -> httpx.Response:
            if request.method == "POST" and request.url.path == "/restock-orders":
                _counter["n"] += 1
                raise httpx.ReadTimeout("timed out waiting for response")
            if request.method == "GET" and request.url.path == "/products/SKU-008":
                return httpx.Response(
                    200,
                    json={
                        "id": "SKU-008",
                        "name": "Luma Desk Lamp Pro",
                        "category": "home_office",
                        "price": 74.0,
                        "unit_cost": 28.0,
                        "stock": 105,
                        "status": "active",
                        "supplier_max_restock": 400,
                    },
                )
            if request.method == "GET" and request.url.path == "/restock-orders":
                if _present and _counter["n"] > 0:
                    order = RestockOrder(
                        id="RO-999",
                        product_id="SKU-008",
                        quantity=200,
                        unit_cost=28.0,
                        total_cost=5600.0,
                        status="open",
                        created_at="2026-11-30T12:00:00Z",
                        reason="Replenish",
                    ).model_dump()
                    return httpx.Response(200, json=[order])
                return httpx.Response(200, json=[])
            return httpx.Response(404)

        t_http = httpx.Client(
            base_url="http://mock", transport=httpx.MockTransport(timeout_handler)
        )
        t_client = StoreClient(http_client=t_http, sleep=lambda _s: None)
        t_exec = ActionExecutor(t_client)
        sku8_mock = t_client.get_product("SKU-008")
        prop = restock_prop.model_copy(update={"proposed_value": 200})
        outcome = t_exec.execute_proposal(
            prop,
            ApprovalDecision(
                action_id="ACT-003",
                approved=True,
                decision_label="approved",
                snapshot=ApprovalSnapshot(product=sku8_mock, open_restock_orders=[]),
            ),
        )
        assert post_count["n"] == 1
        assert outcome.outcome == expected_outcome


def test_concurrent_edit_during_silent_failure_stops_retry(monkeypatch) -> None:
    _, client, _ = _build_client()
    product = client.get_product("SKU-001")
    proposal = ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id=product.id,
        current_value=product.price,
        proposed_value=99,
        reason="Restore price",
        supporting_evidence="Sales declined after the price increase.",
    )
    approval = ApprovalDecision(
        action_id=proposal.action_id,
        approved=True,
        decision_label="approved",
        snapshot=ApprovalSnapshot(product=product),
    )
    update = client.update_price

    def concurrent_edit(*args):
        response = update(*args)
        update(product.id, 110, "Other manager")
        return response

    monkeypatch.setattr(client, "update_price", concurrent_edit)
    executor = ActionExecutor(client)
    result = executor.execute_proposal(proposal, approval)
    assert result.outcome == "verification_failed"
    assert len(executor.write_requests) == 1
    assert client.get_product(product.id).price == 110


def test_second_edit_during_reapproval_stops_write() -> None:
    _, client, _ = _build_client(silent_price_fail_mode="off")
    product = client.get_product("SKU-001")
    proposal = ActionProposal(
        action_id="ACT-001",
        action_type="update_price",
        product_id=product.id,
        current_value=product.price,
        proposed_value=99,
        reason="Restore price",
        supporting_evidence="Sales declined after the price increase.",
    )
    approval = ApprovalDecision(
        action_id=proposal.action_id,
        approved=True,
        decision_label="approved",
        snapshot=ApprovalSnapshot(product=product),
    )
    client.update_price(product.id, 120, "First concurrent change")

    def approve_again(*_args):
        client.update_price(product.id, 110, "Second concurrent change")
        return True

    executor = ActionExecutor(client)
    result = executor.execute_proposal(proposal, approval, reconfirm_callback=approve_again)
    assert result.outcome == "rejected_by_human"
    assert not executor.write_requests
    assert client.get_product(product.id).price == 110
