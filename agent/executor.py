from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from agent.client import (
    AmbiguousRequestError,
    RateLimitExhaustedError,
    RejectedRequestError,
    StoreClient,
    StoreClientError,
)
from agent.policy import ActionProposal, ActionType, PolicyDecision, evaluate_policy, to_cents
from store_api.models import Product, ProductStatus, RestockOrder

ExecutionOutcome = Literal[
    "blocked_by_policy",
    "rejected_by_human",
    "verified_success",
    "verification_failed",
    "execution_failed",
    "outcome_unknown",
    "no_change_required",
]


class ApprovalSnapshot(BaseModel):
    """Authoritative product and restock state observed when approval was granted."""

    product: Product
    open_restock_orders: list[RestockOrder] = Field(default_factory=list)


class ApprovalDecision(BaseModel):
    """Recorded human approval decision for a proposed action."""

    action_id: str
    approved: bool
    decision_label: str
    reason: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    snapshot: ApprovalSnapshot | None = None


class WriteRequestRecord(BaseModel):
    """Trace record of a write HTTP request sent to the store API."""

    action_id: str
    method: str
    path: str
    payload: dict[str, Any]
    status_code: int | None = None
    response_body: Any = None
    error: str | None = None


class VerificationAttempt(BaseModel):
    """Trace record of a read-back verification check after a write."""

    action_id: str
    attempt: int
    method: str
    path: str
    expected_value: Any
    observed_value: Any
    verified: bool
    note: str = ""


class ExecutionResult(BaseModel):
    """Final verified execution outcome for one proposed action."""

    action_id: str
    action_type: ActionType
    product_id: str
    product_name: str
    outcome: ExecutionOutcome
    detail: str
    final_observed_value: Any = None
    policy_decision: PolicyDecision | None = None


ReconfirmCallback = Callable[[ActionProposal, Product, PolicyDecision, str], bool]


def capture_approval_snapshot(client: StoreClient, proposal: ActionProposal) -> ApprovalSnapshot:
    """Fetch fresh product state (and open restock orders when relevant) at approval time."""
    product = client.get_product(proposal.product_id)
    open_orders = (
        client.list_restock_orders(product_id=proposal.product_id, status="open")
        if proposal.action_type == "create_restock"
        else []
    )
    return ApprovalSnapshot(product=product, open_restock_orders=open_orders)


def current_proposal(proposal: ActionProposal, product: Product) -> ActionProposal:
    """Use the same state for the display, estimated cost and policy check."""
    value = {
        "update_price": product.price,
        "update_status": product.status,
        "create_restock": product.stock,
    }[proposal.action_type]
    cost = None
    if proposal.action_type == "create_restock" and isinstance(proposal.proposed_value, int):
        cost = round(product.unit_cost * proposal.proposed_value, 2)
    return proposal.model_copy(
        update={
            "current_value": value,
            "product_name": product.name,
            "estimated_cost": cost,
        }
    )


def _state_change(kind: ActionType, old: ApprovalSnapshot, new: ApprovalSnapshot) -> str:
    fields = {
        "update_price": ("price", "unit_cost", "stock"),
        "update_status": ("status",),
        "create_restock": ("stock", "unit_cost", "supplier_max_restock", "status"),
    }
    differences = []
    for field in fields[kind]:
        before, after = getattr(old.product, field), getattr(new.product, field)
        if before == after:
            continue
        if field in {"price", "unit_cost"}:
            differences.append(f"{field} {before:.2f} -> {after:.2f}")
        else:
            differences.append(f"{field} {before} -> {after}")
    if kind == "create_restock":
        previous = {o.id: o.quantity for o in old.open_restock_orders}
        incoming = {o.id: o.quantity for o in new.open_restock_orders}
        if previous != incoming:
            differences.append(f"open orders {previous} -> {incoming}")
    return "; ".join(differences)


def outcome(
    proposal: ActionProposal,
    status: ExecutionOutcome,
    detail: str,
    observed: Any = None,
    policy: PolicyDecision | None = None,
) -> ExecutionResult:
    return ExecutionResult(
        action_id=proposal.action_id,
        action_type=proposal.action_type,
        product_id=proposal.product_id,
        product_name=proposal.product_name,
        outcome=status,
        detail=detail,
        final_observed_value=observed,
        policy_decision=policy,
    )


class ActionExecutor:
    """Recheck each approval, record writes and verify against uncached reads."""

    def __init__(
        self,
        client: StoreClient,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        status_poll_interval: float = 0.5,
        status_timeout: float = 5.0,
    ) -> None:
        self._client = client
        self._sleep = sleep
        self._clock = clock
        self._status_poll_interval = status_poll_interval
        self._status_timeout = status_timeout
        self.write_requests: list[WriteRequestRecord] = []
        self.verification_attempts: list[VerificationAttempt] = []

    def execute_proposal(
        self,
        proposal: ActionProposal,
        approval: ApprovalDecision | None,
        avg_daily_orders: float | None = None,
        reconfirm_callback: ReconfirmCallback | None = None,
    ) -> ExecutionResult:
        if (
            not approval
            or not approval.approved
            or approval.action_id != proposal.action_id
            or not approval.snapshot
            or approval.snapshot.product.id != proposal.product_id
        ):
            return outcome(proposal, "rejected_by_human", "No matching human approval.")

        fresh = capture_approval_snapshot(self._client, proposal)
        policy = evaluate_policy(
            proposal, fresh.product, fresh.open_restock_orders, avg_daily_orders
        )
        current = current_proposal(proposal, fresh.product)
        if policy.decision != "allowed":
            return outcome(
                current,
                "blocked_by_policy" if policy.decision == "blocked" else "no_change_required",
                "; ".join(policy.rejection_reasons or policy.notes),
                current.current_value,
                policy,
            )

        diff = _state_change(proposal.action_type, approval.snapshot, fresh)
        if diff:
            if not reconfirm_callback or not reconfirm_callback(
                current, fresh.product, policy, diff
            ):
                return outcome(
                    current,
                    "rejected_by_human",
                    f"State changed ({diff}). Approval expired.",
                    current.current_value,
                    policy,
                )
            # A second edit during re-approval must not inherit the first decision.
            reapproved = approval.model_copy(update={"snapshot": fresh})
            return self.execute_proposal(current, reapproved, avg_daily_orders)

        try:
            result = self._execute(current, fresh)
        except (StoreClientError, ValueError) as exc:
            result = outcome(current, "execution_failed", str(exc))
        result.policy_decision = result.policy_decision or policy
        return result

    def _execute(self, proposal: ActionProposal, fresh: ApprovalSnapshot) -> ExecutionResult:
        if proposal.action_type == "update_price":
            return self._price(proposal, fresh)
        if proposal.action_type == "update_status":
            return self._status(proposal)
        return self._restock(proposal, fresh)

    def _write(
        self,
        proposal: ActionProposal,
        path: str,
        payload: dict[str, Any],
        send: Callable[[], BaseModel],
    ) -> WriteRequestRecord:
        restock = proposal.action_type == "create_restock"
        record = WriteRequestRecord(
            action_id=proposal.action_id,
            method="POST" if restock else "PATCH",
            path=path,
            payload={**payload, "reason": proposal.reason},
        )
        self.write_requests.append(record)
        try:
            record.response_body = send().model_dump()
            record.status_code = 201 if restock else 200
        except (AmbiguousRequestError, ValueError) as exc:
            # The store may have applied the write even if its response was lost or malformed.
            record.error = str(exc)
        except StoreClientError as exc:
            record.error = str(exc)
            if isinstance(exc, RejectedRequestError):
                record.status_code = exc.status_code
            elif isinstance(exc, RateLimitExhaustedError):
                record.status_code = 429
            raise
        return record

    def _verification(
        self, proposal: ActionProposal, attempt: int, path: str, expected: Any
    ) -> VerificationAttempt:
        check = VerificationAttempt(
            action_id=proposal.action_id,
            attempt=attempt,
            method="GET",
            path=path,
            expected_value=expected,
            observed_value=None,
            verified=False,
        )
        self.verification_attempts.append(check)
        return check

    def _read_product(
        self, proposal: ActionProposal, attempt: int, expected: Any
    ) -> Product | ExecutionResult:
        check = self._verification(proposal, attempt, f"/products/{proposal.product_id}", expected)
        try:
            product = self._client.get_product(proposal.product_id)
        except (StoreClientError, ValueError) as exc:
            check.note = f"Read-back unavailable: {exc}"
            return outcome(proposal, "outcome_unknown", check.note)
        check.observed_value = (
            product.price if proposal.action_type == "update_price" else product.status
        )
        check.verified = check.observed_value == expected
        check.note = "Verified." if check.verified else "Stored value differs from request."
        return product

    def _price(self, proposal: ActionProposal, fresh: ApprovalSnapshot) -> ExecutionResult:
        price = float(to_cents(float(proposal.proposed_value)))
        sku = proposal.product_id
        for attempt in (1, 2):
            write = self._write(
                proposal,
                f"/products/{sku}/price",
                {"price": price},
                lambda: self._client.update_price(sku, price, proposal.reason),
            )
            product = self._read_product(proposal, attempt, price)
            if isinstance(product, ExecutionResult):
                return product
            if product.price == price:
                prefix = "First write did not persist. Retry succeeded. " if attempt == 2 else ""
                return outcome(
                    proposal, "verified_success", f"{prefix}Verified price ${price:.2f}.", price
                )
            if write.error:
                return outcome(proposal, "outcome_unknown", write.error, product.price)
            if attempt == 1:
                blocked = self._check_retry(proposal, fresh, product)
                if blocked:
                    return blocked
        return outcome(
            proposal,
            "verification_failed",
            f"Expected ${price:.2f} after retry, read ${product.price:.2f}.",
            product.price,
        )

    @staticmethod
    def _check_retry(
        proposal: ActionProposal, fresh: ApprovalSnapshot, product: Product
    ) -> ExecutionResult | None:
        policy = evaluate_policy(proposal, product)
        if policy.decision != "allowed":
            return outcome(
                proposal,
                "blocked_by_policy",
                "; ".join(policy.rejection_reasons),
                product.price,
                policy,
            )
        diff = _state_change("update_price", fresh, ApprovalSnapshot(product=product))
        if diff:
            return outcome(
                proposal,
                "verification_failed",
                f"State changed ({diff}). New approval required before retry.",
                product.price,
            )
        return None

    def _status(self, proposal: ActionProposal) -> ExecutionResult:
        sku = proposal.product_id
        target = cast(ProductStatus, proposal.proposed_value)
        write = self._write(
            proposal,
            f"/products/{sku}/status",
            {"status": target},
            lambda: self._client.update_status(sku, target, proposal.reason),
        )
        deadline = self._clock() + self._status_timeout
        attempt = 0
        while True:
            attempt += 1
            product = self._read_product(proposal, attempt, target)
            if isinstance(product, ExecutionResult):
                return product
            if product.status == target:
                return outcome(
                    proposal,
                    "verified_success",
                    f"Verified status '{target}' after {attempt} read(s).",
                    target,
                )
            remaining = deadline - self._clock()
            if remaining <= 0:
                return outcome(
                    proposal,
                    "outcome_unknown" if write.error else "verification_failed",
                    write.error or f"Status remained '{product.status}' until timeout.",
                    product.status,
                )
            self._sleep(min(remaining, self._status_poll_interval))

    def _restock(self, proposal: ActionProposal, fresh: ApprovalSnapshot) -> ExecutionResult:
        sku, qty = proposal.product_id, int(proposal.proposed_value)
        payload = {"product_id": sku, "quantity": qty}
        write = self._write(
            proposal,
            "/restock-orders",
            payload,
            lambda: self._client.create_restock_order(sku, qty, proposal.reason),
        )
        created_id = (write.response_body or {}).get("id")
        existing = {o.id for o in fresh.open_restock_orders}
        expected = {**payload, "status": "open"}
        if created_id:
            expected["id"] = created_id
        check = self._verification(
            proposal, 1, f"/restock-orders?product_id={sku}&status=open", expected
        )
        try:
            orders = self._client.list_restock_orders(product_id=sku, status="open")
            matches = [
                o
                for o in orders
                if o.id not in existing
                and o.product_id == sku
                and o.quantity == qty
                and o.status == "open"
                and (not created_id or o.id == created_id)
            ]
            if len(matches) != 1:
                check.note = "Could not identify a unique new open order."
                return outcome(
                    proposal,
                    "outcome_unknown" if write.error else "verification_failed",
                    check.note,
                )
            order = matches[0]
            check.observed_value = order.model_dump()
            stock = self._client.get_product(sku).stock
        except (StoreClientError, ValueError) as exc:
            check.note = f"Restock read-back unavailable: {exc}"
            return outcome(proposal, "outcome_unknown", check.note)
        check.verified = True
        check.note = f"Confirmed open order {order.id}."
        return outcome(
            proposal,
            "verified_success",
            f"Verified {order.id} for {qty} units (${order.total_cost:,.2f}). Physical stock: {stock}.",
            {"order_id": order.id, "quantity": qty, "status": "open", "physical_stock": stock},
        )
