from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated, Literal, get_args

import uvicorn
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse

from store_api.faults import FaultState
from store_api.models import (
    ChangeEvent,
    CreateRestockRequest,
    DailyMetric,
    FaultConfig,
    FaultConfigUpdate,
    PriceUpdateRequest,
    PriceUpdateResponse,
    Product,
    ProductStatus,
    RestockOrder,
    RestockStatus,
    SilentPriceFailMode,
    StatusUpdateRequest,
    StatusUpdateResponse,
)
from store_api.seed import (
    build_seed_change_history,
    build_seed_metrics,
    build_seed_products,
    build_seed_restock_orders,
)

_EXEMPT_PATHS = frozenset({"/health", "/docs", "/openapi.json", "/redoc"})
_VALID_SILENT_MODES = frozenset(get_args(SilentPriceFailMode))


class StoreBackend:
    """In-memory deterministic e-commerce backend with realistic failure modes."""

    def __init__(
        self,
        fault_config: FaultConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._lock = threading.Lock()
        self._clock = clock
        self.faults = FaultState(config=fault_config or FaultConfig())
        self.products: dict[str, Product] = {}
        self.metrics: list[DailyMetric] = []
        self.change_history: list[ChangeEvent] = []
        self.restock_orders: list[RestockOrder] = []
        self.reset(fault_config=fault_config)

    def reset(self, fault_config: FaultConfig | None = None) -> None:
        """Restore seed data and reset request and fault counters."""
        with self._lock:
            self.products = build_seed_products()
            self.metrics = build_seed_metrics()
            self.change_history = build_seed_change_history()
            self.restock_orders = build_seed_restock_orders()
            self.faults.reset(config=fault_config)

    def _require_product(self, product_id: str) -> Product:
        product = self.products.get(product_id)
        if product is None:
            raise HTTPException(status_code=404, detail=f"Product '{product_id}' not found.")
        return product

    def _record_change(
        self,
        product_id: str,
        field: Literal["price", "status"],
        old_value: str,
        new_value: str,
        note: str,
    ) -> None:
        self.change_history.append(
            ChangeEvent(
                id=f"CHG-{len(self.change_history) + 1:03d}",
                timestamp=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                product_id=product_id,
                actor="store_ops_agent",
                field=field,
                old_value=old_value,
                new_value=new_value,
                note=note,
            )
        )

    def _apply_status(self, product_id: str, new_status: ProductStatus, reason: str) -> None:
        product = self.products.get(product_id)
        if product is None or product.status == new_status:
            return
        old_status = product.status
        self.products[product_id] = product.model_copy(update={"status": new_status})
        self._record_change(product_id, "status", old_status, new_status, reason)

    def _flush_ready_status_changes(self) -> None:
        for change in self.faults.pop_ready_status_changes(now=self._clock()):
            self._apply_status(change.product_id, change.new_status, change.reason)

    def list_products(
        self,
        category: str | None = None,
        status: ProductStatus | None = None,
    ) -> list[Product]:
        """Return products matching optional category and status filters."""
        with self._lock:
            self._flush_ready_status_changes()
            return [
                p.model_copy()
                for p in self.products.values()
                if (category is None or p.category == category)
                and (status is None or p.status == status)
            ]

    def get_product(self, product_id: str) -> Product:
        """Return one product by ID."""
        with self._lock:
            self._flush_ready_status_changes()
            return self._require_product(product_id).model_copy()

    def list_metrics(
        self,
        product_id: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[DailyMetric]:
        """Return daily metrics filtered by product, category, and date range."""
        with self._lock:
            if product_id is not None:
                self._require_product(product_id)
            category_ids = (
                {p.id for p in self.products.values() if p.category == category}
                if category is not None
                else None
            )
            return [
                m
                for m in self.metrics
                if (product_id is None or m.product_id == product_id)
                and (category_ids is None or m.product_id in category_ids)
                and (start_date is None or m.date >= start_date)
                and (end_date is None or m.date <= end_date)
            ]

    def list_change_history(
        self,
        product_id: str | None = None,
        since: str | None = None,
    ) -> list[ChangeEvent]:
        """Return price and status change events."""
        with self._lock:
            self._flush_ready_status_changes()
            return [
                e
                for e in self.change_history
                if (product_id is None or e.product_id == product_id)
                and (since is None or e.timestamp >= since)
            ]

    def list_restock_orders(
        self,
        product_id: str | None = None,
        status: RestockStatus | None = None,
    ) -> list[RestockOrder]:
        """Return restock orders filtered by product and status."""
        with self._lock:
            return [
                o
                for o in self.restock_orders
                if (product_id is None or o.product_id == product_id)
                and (status is None or o.status == status)
            ]

    def update_price(self, product_id: str, body: PriceUpdateRequest) -> PriceUpdateResponse:
        """Apply a price change unless the configured silent-failure fault drops it."""
        with self._lock:
            product = self._require_product(product_id)
            if body.price <= 0:
                raise HTTPException(status_code=422, detail="Price must be greater than 0.")

            requested = round(body.price, 2)
            if not self.faults.should_silently_drop_price(product_id):
                old_price = product.price
                self.products[product_id] = product.model_copy(update={"price": requested})
                self._record_change(
                    product_id, "price", f"{old_price:.2f}", f"{requested:.2f}", body.reason
                )
            return PriceUpdateResponse(
                accepted=True,
                product_id=product_id,
                requested_price=requested,
                message="Price update accepted.",
            )

    def update_status(self, product_id: str, body: StatusUpdateRequest) -> StatusUpdateResponse:
        """Queue or apply a catalog visibility change with configured propagation lag."""
        with self._lock:
            self._flush_ready_status_changes()
            self._require_product(product_id)
            if self.faults.config.status_lag_seconds == 0:
                self._apply_status(product_id, body.status, body.reason)
            else:
                self.faults.schedule_status_change(
                    product_id=product_id,
                    new_status=body.status,
                    reason=body.reason,
                    now=self._clock(),
                )
            return StatusUpdateResponse(
                accepted=True,
                product_id=product_id,
                requested_status=body.status,
                message="Status update queued for catalog propagation.",
            )

    def create_restock_order(self, body: CreateRestockRequest) -> RestockOrder:
        """Create an open restock order within the supplier's maximum quantity."""
        with self._lock:
            product = self._require_product(body.product_id)
            if body.quantity <= 0:
                raise HTTPException(
                    status_code=422,
                    detail="Restock quantity must be a positive integer.",
                )
            if body.quantity > product.supplier_max_restock:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Quantity {body.quantity} exceeds supplier maximum of "
                        f"{product.supplier_max_restock} for {product.id}."
                    ),
                )
            order = RestockOrder(
                id=f"RO-{len(self.restock_orders) + 1:03d}",
                product_id=product.id,
                quantity=body.quantity,
                unit_cost=product.unit_cost,
                total_cost=round(body.quantity * product.unit_cost, 2),
                status="open",
                created_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                reason=body.reason,
            )
            self.restock_orders.append(order)
            return order


def _default_fault_config_from_env() -> FaultConfig:
    rate_limit = int(os.environ.get("STORE_RATE_LIMIT_EVERY", "7"))
    silent_mode = os.environ.get("STORE_SILENT_PRICE_FAIL_MODE", "first_write")
    if silent_mode not in _VALID_SILENT_MODES:
        allowed = ", ".join(sorted(_VALID_SILENT_MODES))
        raise ValueError(
            f"Invalid STORE_SILENT_PRICE_FAIL_MODE={silent_mode!r}; expected one of: {allowed}."
        )
    status_lag = float(os.environ.get("STORE_STATUS_LAG_SECONDS", "2.0"))
    return FaultConfig(
        rate_limit_every=rate_limit,
        silent_price_fail_mode=silent_mode,
        status_lag_seconds=status_lag,
    )


def _register_store_routes(app: FastAPI, backend: StoreBackend) -> None:
    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/products", response_model=list[Product])
    def list_products(
        category: Annotated[str | None, Query()] = None,
        status: Annotated[ProductStatus | None, Query()] = None,
    ) -> list[Product]:
        return backend.list_products(category=category, status=status)

    @app.get("/products/{product_id}", response_model=Product)
    def get_product(product_id: str) -> Product:
        return backend.get_product(product_id)

    @app.get("/metrics", response_model=list[DailyMetric])
    def list_metrics(
        product_id: Annotated[str | None, Query()] = None,
        category: Annotated[str | None, Query()] = None,
        start_date: Annotated[
            str | None, Query(description="Inclusive ISO date YYYY-MM-DD")
        ] = None,
        end_date: Annotated[str | None, Query(description="Inclusive ISO date YYYY-MM-DD")] = None,
    ) -> list[DailyMetric]:
        return backend.list_metrics(
            product_id=product_id,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )

    @app.get("/change-history", response_model=list[ChangeEvent])
    def list_change_history(
        product_id: Annotated[str | None, Query()] = None,
        since: Annotated[str | None, Query(description="Inclusive ISO timestamp prefix")] = None,
    ) -> list[ChangeEvent]:
        return backend.list_change_history(product_id=product_id, since=since)

    @app.get("/restock-orders", response_model=list[RestockOrder])
    def list_restock_orders(
        product_id: Annotated[str | None, Query()] = None,
        status: Annotated[RestockStatus | None, Query()] = None,
    ) -> list[RestockOrder]:
        return backend.list_restock_orders(product_id=product_id, status=status)

    @app.patch("/products/{product_id}/price", response_model=PriceUpdateResponse)
    def update_price(product_id: str, body: PriceUpdateRequest) -> PriceUpdateResponse:
        return backend.update_price(product_id, body)

    @app.patch("/products/{product_id}/status", response_model=StatusUpdateResponse)
    def update_status(product_id: str, body: StatusUpdateRequest) -> StatusUpdateResponse:
        return backend.update_status(product_id, body)

    @app.post("/restock-orders", response_model=RestockOrder, status_code=201)
    def create_restock_order(body: CreateRestockRequest) -> RestockOrder:
        return backend.create_restock_order(body)


def _register_admin_routes(app: FastAPI, backend: StoreBackend) -> None:
    @app.post("/admin/reset")
    def admin_reset() -> dict[str, str]:
        backend.reset(fault_config=_default_fault_config_from_env())
        return {"status": "reset"}

    @app.get("/admin/faults", response_model=FaultConfig)
    def get_faults() -> FaultConfig:
        return backend.faults.config

    @app.post("/admin/faults", response_model=FaultConfig)
    def set_faults(body: FaultConfigUpdate) -> FaultConfig:
        return backend.faults.update_config(body)


def create_app(
    fault_config: FaultConfig | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> FastAPI:
    """Build the FastAPI application with configured fault behavior."""
    backend = StoreBackend(
        fault_config=fault_config or _default_fault_config_from_env(),
        clock=clock,
    )
    app = FastAPI(
        title="Express Analytics Mock Store Platform",
        version="0.1.0",
        description="Deterministic e-commerce mock API with realistic failure modes.",
    )
    app.state.backend = backend

    @app.middleware("http")
    async def rate_limit_middleware(request: Request, call_next):
        path = request.url.path
        exempt = path in _EXEMPT_PATHS or path.startswith("/admin")
        if not exempt and backend.faults.should_rate_limit():
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Retry with backoff."},
                headers={"Retry-After": "1"},
            )
        return await call_next(request)

    _register_store_routes(app, backend)
    _register_admin_routes(app, backend)
    return app


app = create_app()


def run() -> None:
    """Start the local mock store server."""
    port = int(os.environ.get("STORE_API_PORT", "8100"))
    uvicorn.run("store_api.app:app", host="127.0.0.1", port=port, reload=False)


if __name__ == "__main__":
    run()
