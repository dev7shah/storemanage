from __future__ import annotations

import time
from dataclasses import dataclass, field

from store_api.models import FaultConfig, FaultConfigUpdate, ProductStatus


@dataclass
class PendingStatusChange:
    product_id: str
    new_status: ProductStatus
    visible_at: float
    reason: str


@dataclass
class FaultState:
    config: FaultConfig = field(default_factory=FaultConfig)
    request_count: int = 0
    silent_dropped_skus: set[str] = field(default_factory=set)
    pending_status_changes: dict[str, PendingStatusChange] = field(default_factory=dict)

    def reset(self, config: FaultConfig | None = None) -> None:
        self.config = config or FaultConfig()
        self.request_count = 0
        self.silent_dropped_skus.clear()
        self.pending_status_changes.clear()

    def update_config(self, patch: FaultConfigUpdate) -> FaultConfig:
        data = self.config.model_dump()
        for key, value in patch.model_dump(exclude_none=True).items():
            data[key] = value
        self.config = FaultConfig(**data)
        return self.config

    def should_rate_limit(self) -> bool:
        self.request_count += 1
        every = self.config.rate_limit_every
        return every > 0 and (self.request_count % every == 0)

    def should_silently_drop_price(self, product_id: str) -> bool:
        mode = self.config.silent_price_fail_mode
        if mode == "off":
            return False
        if mode == "always":
            return True
        if product_id not in self.silent_dropped_skus:
            self.silent_dropped_skus.add(product_id)
            return True
        return False

    def schedule_status_change(
        self,
        product_id: str,
        new_status: ProductStatus,
        reason: str,
        now: float | None = None,
    ) -> float:
        current = time.monotonic() if now is None else now
        visible_at = current + self.config.status_lag_seconds
        self.pending_status_changes[product_id] = PendingStatusChange(
            product_id=product_id,
            new_status=new_status,
            visible_at=visible_at,
            reason=reason,
        )
        return visible_at

    def pop_ready_status_changes(self, now: float | None = None) -> list[PendingStatusChange]:
        current = time.monotonic() if now is None else now
        ready: list[PendingStatusChange] = []
        for sku in list(self.pending_status_changes):
            change = self.pending_status_changes[sku]
            if current >= change.visible_at:
                ready.append(self.pending_status_changes.pop(sku))
        return ready
