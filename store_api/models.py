from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ProductStatus = Literal["active", "hidden"]
RestockStatus = Literal["open", "received", "cancelled"]
SilentPriceFailMode = Literal["first_write", "always", "off"]


class Product(BaseModel):
    id: str
    name: str
    category: str
    price: float
    unit_cost: float
    stock: int
    status: ProductStatus
    supplier_max_restock: int


class DailyMetric(BaseModel):
    date: str
    product_id: str
    page_views: int
    add_to_carts: int
    orders: int
    revenue: float


class ChangeEvent(BaseModel):
    id: str
    timestamp: str
    product_id: str
    actor: str
    field: Literal["price", "status"]
    old_value: str
    new_value: str
    note: str = ""


class RestockOrder(BaseModel):
    id: str
    product_id: str
    quantity: int
    unit_cost: float
    total_cost: float
    status: RestockStatus
    created_at: str
    reason: str = ""


class PriceUpdateRequest(BaseModel):
    price: float = Field(..., description="New product price in USD.")
    reason: str = Field(default="", description="Why the price is being changed.")


class PriceUpdateResponse(BaseModel):
    accepted: bool
    product_id: str
    requested_price: float
    message: str


class StatusUpdateRequest(BaseModel):
    status: ProductStatus
    reason: str = Field(default="", description="Why the status is being changed.")


class StatusUpdateResponse(BaseModel):
    accepted: bool
    product_id: str
    requested_status: ProductStatus
    message: str


class CreateRestockRequest(BaseModel):
    product_id: str
    quantity: int
    reason: str = Field(default="", description="Why this restock order is being placed.")


class FaultConfig(BaseModel):
    rate_limit_every: int = Field(
        default=7,
        ge=0,
        description="Return HTTP 429 on every Nth store API request (0 disables rate limiting).",
    )
    silent_price_fail_mode: SilentPriceFailMode = Field(
        default="first_write",
        description=(
            "'first_write' silently drops the first price update per SKU while returning 200; "
            "'always' drops every price update; 'off' disables silent drops."
        ),
    )
    status_lag_seconds: float = Field(
        default=2.0,
        ge=0.0,
        le=30.0,
        description="Delay in seconds before a status change becomes visible on reads.",
    )


class FaultConfigUpdate(BaseModel):
    rate_limit_every: int | None = Field(default=None, ge=0)
    silent_price_fail_mode: SilentPriceFailMode | None = None
    status_lag_seconds: float | None = Field(default=None, ge=0.0, le=30.0)
