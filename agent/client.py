from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Self

import httpx
from pydantic import BaseModel

from store_api.models import (
    ChangeEvent,
    CreateRestockRequest,
    DailyMetric,
    PriceUpdateRequest,
    PriceUpdateResponse,
    Product,
    ProductStatus,
    RestockOrder,
    RestockStatus,
    StatusUpdateRequest,
    StatusUpdateResponse,
)


class RetryEvent(BaseModel):
    """Structured record of an HTTP retry attempt."""

    method: str
    path: str
    status_code: int | None
    attempt: int
    wait_seconds: float
    reason: str


class StoreClientError(Exception):
    """Base error raised by StoreClient."""


class RejectedRequestError(StoreClientError):
    """Request rejected deterministically by the server (e.g. HTTP 404 or 422)."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {detail}")


class RateLimitExhaustedError(StoreClientError):
    """HTTP 429 rate-limit retries exhausted."""


class AmbiguousRequestError(StoreClientError):
    """Network or timeout failure where server execution outcome is uncertain."""


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text or response.reason_phrase
    if isinstance(payload, dict) and "detail" in payload:
        return str(payload["detail"])
    return response.text or response.reason_phrase


def _parse_retry_after(header_value: str | None, attempt: int, base_backoff: float) -> float:
    if header_value is not None:
        try:
            seconds = float(header_value.strip())
            if seconds >= 0:
                return min(seconds, 30.0)
        except ValueError:
            pass
    return min(base_backoff * (2 ** (attempt - 1)), 10.0)


class StoreClient:
    """Typed HTTPX client for the Mock Store API with bounded retries and 429 handling."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8100",
        timeout: float = 10.0,
        max_retries: int = 4,
        base_backoff_seconds: float = 0.5,
        http_client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(base_url=self.base_url, timeout=timeout)
        self.retry_events: list[RetryEvent] = []

    def close(self) -> None:
        """Close the underlying HTTPX client if owned by this instance."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _record_retry(
        self,
        method: str,
        path: str,
        status_code: int | None,
        attempt: int,
        wait_seconds: float,
        reason: str,
    ) -> None:
        self.retry_events.append(
            RetryEvent(
                method=method,
                path=path,
                status_code=status_code,
                attempt=attempt,
                wait_seconds=wait_seconds,
                reason=reason,
            )
        )

    def _handle_retry_or_raise(
        self,
        method: str,
        path: str,
        response: httpx.Response,
        attempt: int,
        allow_5xx_retry: bool,
    ) -> bool:
        status = response.status_code
        if status < 400:
            return False

        # Never retry client validation/not-found errors (400, 404, 422, etc.).
        if status != 429 and status < 500:
            raise RejectedRequestError(status, _extract_error_detail(response))

        if status == 429:
            if attempt > self.max_retries:
                raise RateLimitExhaustedError(
                    f"Rate limit exceeded after {self.max_retries} retries for {method} {path}."
                )
            wait_s = _parse_retry_after(
                response.headers.get("Retry-After"), attempt, self.base_backoff_seconds
            )
            self._record_retry(method, path, 429, attempt, wait_s, "HTTP 429 rate limited")
            self._sleep(wait_s)
            return True

        if allow_5xx_retry and attempt <= self.max_retries:
            wait_s = _parse_retry_after(None, attempt, self.base_backoff_seconds)
            self._record_retry(method, path, status, attempt, wait_s, f"HTTP {status} server error")
            self._sleep(wait_s)
            return True

        raise AmbiguousRequestError(
            f"HTTP {status} on {method} {path}: {_extract_error_detail(response)}"
        )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        allow_transport_retry: bool = True,
    ) -> httpx.Response:
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        for attempt in range(1, self.max_retries + 2):
            try:
                response = self._client.request(
                    method,
                    path,
                    params=clean_params or None,
                    json=json_body,
                )
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                # Non-idempotent requests (e.g. POST /restock-orders) must not blindly retry
                # after uncertain transport failures; callers reconcile state instead.
                if not allow_transport_retry or attempt > self.max_retries:
                    raise AmbiguousRequestError(
                        f"Network failure on {method} {path}: {exc}"
                    ) from exc
                wait_s = _parse_retry_after(None, attempt, self.base_backoff_seconds)
                self._record_retry(method, path, None, attempt, wait_s, f"Transport error: {exc}")
                self._sleep(wait_s)
                continue

            should_retry = self._handle_retry_or_raise(
                method,
                path,
                response,
                attempt,
                allow_5xx_retry=allow_transport_retry,
            )
            if not should_retry:
                return response

        raise StoreClientError(f"Unexpected retry termination for {method} {path}")

    def health(self) -> dict[str, str]:
        """Check API health."""
        response = self._request("GET", "/health")
        return dict(response.json())

    def list_products(
        self,
        category: str | None = None,
        status: ProductStatus | None = None,
    ) -> list[Product]:
        """Fetch products with optional category and status filters."""
        response = self._request(
            "GET",
            "/products",
            params={"category": category, "status": status},
        )
        return [Product.model_validate(item) for item in response.json()]

    def get_product(self, product_id: str) -> Product:
        """Fetch a single product by ID."""
        response = self._request("GET", f"/products/{product_id}")
        return Product.model_validate(response.json())

    def list_metrics(
        self,
        product_id: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[DailyMetric]:
        """Fetch daily metrics matching optional filters."""
        response = self._request(
            "GET",
            "/metrics",
            params={
                "product_id": product_id,
                "category": category,
                "start_date": start_date,
                "end_date": end_date,
            },
        )
        return [DailyMetric.model_validate(item) for item in response.json()]

    def list_change_history(
        self,
        product_id: str | None = None,
        since: str | None = None,
    ) -> list[ChangeEvent]:
        """Fetch historical price and status change events."""
        response = self._request(
            "GET",
            "/change-history",
            params={"product_id": product_id, "since": since},
        )
        return [ChangeEvent.model_validate(item) for item in response.json()]

    def list_restock_orders(
        self,
        product_id: str | None = None,
        status: RestockStatus | None = None,
    ) -> list[RestockOrder]:
        """Fetch restock orders filtered by product and status."""
        response = self._request(
            "GET",
            "/restock-orders",
            params={"product_id": product_id, "status": status},
        )
        return [RestockOrder.model_validate(item) for item in response.json()]

    def update_price(self, product_id: str, price: float, reason: str = "") -> PriceUpdateResponse:
        """Submit a price update for a product."""
        body = PriceUpdateRequest(price=price, reason=reason)
        # PATCH on store_api only retries 429; transport failures stay ambiguous for read-back.
        response = self._request(
            "PATCH",
            f"/products/{product_id}/price",
            json_body=body.model_dump(),
            allow_transport_retry=False,
        )
        return PriceUpdateResponse.model_validate(response.json())

    def update_status(
        self,
        product_id: str,
        status: ProductStatus,
        reason: str = "",
    ) -> StatusUpdateResponse:
        """Submit a catalog status update for a product."""
        body = StatusUpdateRequest(status=status, reason=reason)
        response = self._request(
            "PATCH",
            f"/products/{product_id}/status",
            json_body=body.model_dump(),
            allow_transport_retry=False,
        )
        return StatusUpdateResponse.model_validate(response.json())

    def create_restock_order(
        self,
        product_id: str,
        quantity: int,
        reason: str = "",
    ) -> RestockOrder:
        """Submit a new restock order without retrying ambiguous transport failures."""
        body = CreateRestockRequest(product_id=product_id, quantity=quantity, reason=reason)
        response = self._request(
            "POST",
            "/restock-orders",
            json_body=body.model_dump(),
            allow_transport_retry=False,
        )
        return RestockOrder.model_validate(response.json())
