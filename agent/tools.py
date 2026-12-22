from __future__ import annotations

from collections.abc import Callable
from datetime import date
from typing import Any, Literal, TypeVar

from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field, field_validator, model_validator

from agent.analysis import (
    DEFAULT_RECENT_DAYS,
    DEFAULT_RESTOCK_TARGET_DAYS,
    DEFAULT_STOCKOUT_THRESHOLD_DAYS,
    analyze_change_impacts,
    analyze_inventory_risks,
    analyze_store_performance,
    compute_period_summary,
)
from agent.client import StoreClient, StoreClientError
from agent.policy import ActionProposal, ActionType
from store_api.models import (
    ChangeEvent,
    DailyMetric,
    Product,
    ProductStatus,
    RestockOrder,
    RestockStatus,
)

_T = TypeVar("_T")


class GetProductsArgs(BaseModel):
    category: str | None = Field(default=None, description="Optional category filter.")
    status: ProductStatus | None = Field(default=None, description="Optional 'active' or 'hidden'.")


class GetProductArgs(BaseModel):
    product_id: str = Field(..., min_length=1, description="SKU ID, e.g. 'SKU-001'.")


class GetMetricsArgs(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    category: str | None = Field(default=None, description="Optional category filter.")
    start_date: str | None = Field(default=None, description="Inclusive YYYY-MM-DD start date.")
    end_date: str | None = Field(default=None, description="Inclusive YYYY-MM-DD end date.")
    include_rows: bool = Field(
        default=False,
        description="Include raw daily rows when dataset slice is small (<= 35 rows).",
    )

    @field_validator("start_date", "end_date")
    @classmethod
    def _validate_iso_date(cls, value: str | None) -> str | None:
        if value is not None:
            date.fromisoformat(value)
        return value


class GetChangeHistoryArgs(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    since: str | None = Field(default=None, description="Inclusive ISO timestamp prefix.")


class GetRestockOrdersArgs(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")
    status: RestockStatus | None = Field(
        default=None, description="Optional 'open', 'received', or 'cancelled'."
    )


class AnalyzePerformanceArgs(BaseModel):
    recent_days: int = Field(
        default=DEFAULT_RECENT_DAYS,
        ge=1,
        le=365,
        description="Number of trailing days for the recent comparison period.",
    )
    category: str | None = Field(default=None, description="Optional category filter.")


class AnalyzeChangeImpactsArgs(BaseModel):
    product_id: str | None = Field(default=None, description="Optional SKU filter.")


class AnalyzeInventoryRisksArgs(BaseModel):
    stockout_threshold_days: float = Field(
        default=DEFAULT_STOCKOUT_THRESHOLD_DAYS,
        gt=0.0,
        le=90.0,
        description="Coverage days threshold flagging urgent stockout risks.",
    )
    target_coverage_days: int = Field(
        default=DEFAULT_RESTOCK_TARGET_DAYS,
        ge=1,
        le=90,
        description="Replenishment target coverage in days for recommended restock quantities.",
    )


class DiagnosticFindingInput(BaseModel):
    product_id: str
    product_name: str = ""
    issue_type: str
    description: str
    confirmed_evidence: str = ""
    inferred_cause: str
    historical_change_evidence: str = ""
    recommended_action: str
    estimated_daily_revenue_impact: float | None = None


class InventoryRiskFindingInput(BaseModel):
    product_id: str
    product_name: str = ""
    risk_type: str
    description: str
    verified_metrics: str = ""
    open_restock_status: str = ""
    recommended_action: str


class PriceActionProposal(BaseModel):
    """Structured proposal to change a product's price."""

    action_type: Literal["update_price"] = "update_price"
    product_id: str = Field(..., min_length=1)
    proposed_price: float = Field(
        ...,
        strict=True,
        allow_inf_nan=False,
        lt=1e24,
        gt=-1e24,
        description="Proposed new price in USD.",
    )
    reason: str = Field(..., min_length=1)
    supporting_evidence: str = ""


class StatusActionProposal(BaseModel):
    """Structured proposal to change a product's catalog visibility status."""

    action_type: Literal["update_status"] = "update_status"
    product_id: str = Field(..., min_length=1)
    proposed_status: ProductStatus = Field(..., description="Target status: 'active' or 'hidden'.")
    reason: str = Field(..., min_length=1)
    supporting_evidence: str = ""


class RestockActionProposal(BaseModel):
    """Structured proposal to create a supplier restock order."""

    action_type: Literal["create_restock"] = "create_restock"
    product_id: str = Field(..., min_length=1)
    proposed_quantity: int = Field(
        ..., strict=True, description="Positive integer restock order quantity."
    )
    reason: str = Field(..., min_length=1)
    supporting_evidence: str = ""


ProposedAction = PriceActionProposal | StatusActionProposal | RestockActionProposal


class ProposedActionInput(BaseModel):
    """Flat tool-compatible action proposal validated into a typed action schema."""

    action_type: ActionType
    product_id: str = Field(..., min_length=1)
    proposed_price: float | None = Field(
        default=None, description="Required new USD price when action_type='update_price'."
    )
    proposed_status: ProductStatus | None = Field(
        default=None, description="Required 'active' or 'hidden' when action_type='update_status'."
    )
    proposed_quantity: int | None = Field(
        default=None,
        description="Required positive integer quantity when action_type='create_restock'.",
    )
    reason: str = Field(..., min_length=1)
    supporting_evidence: str = ""

    @model_validator(mode="after")
    def _validate_variant_fields(self) -> ProposedActionInput:
        # Validate against strict per-action Pydantic models without emitting `anyOf`
        # union schemas that some OpenAI-compatible tool parsers (e.g. Groq) reject.
        self.to_typed_proposal()
        return self

    def to_typed_proposal(self) -> ProposedAction:
        """Convert to the strict variant model for this action_type."""
        if self.action_type == "update_price":
            price_val = (
                float(self.proposed_price)
                if isinstance(self.proposed_price, int)
                and not isinstance(self.proposed_price, bool)
                else self.proposed_price
            )
            return PriceActionProposal.model_validate(
                {
                    "action_type": "update_price",
                    "product_id": self.product_id,
                    "proposed_price": price_val,
                    "reason": self.reason,
                    "supporting_evidence": self.supporting_evidence,
                }
            )
        if self.action_type == "update_status":
            return StatusActionProposal.model_validate(
                {
                    "action_type": "update_status",
                    "product_id": self.product_id,
                    "proposed_status": self.proposed_status,
                    "reason": self.reason,
                    "supporting_evidence": self.supporting_evidence,
                }
            )
        return RestockActionProposal.model_validate(
            {
                "action_type": "create_restock",
                "product_id": self.product_id,
                "proposed_quantity": self.proposed_quantity,
                "reason": self.reason,
                "supporting_evidence": self.supporting_evidence,
            }
        )


class InvestigationReport(BaseModel):
    """Final evidence-backed store diagnosis and typed corrective action proposals."""

    store_performance_summary: str = Field(..., min_length=1)
    root_cause_findings: list[DiagnosticFindingInput] = Field(default_factory=list)
    inventory_risks: list[InventoryRiskFindingInput] = Field(default_factory=list)
    proposed_actions: list[ProposedActionInput] = Field(default_factory=list)


class StoreToolbox:
    """Investigation-scoped LangChain read & deterministic analysis tools with read caching."""

    def __init__(self, client: StoreClient) -> None:
        self.client = client
        self._products_cache: dict[tuple[str | None, ProductStatus | None], list[Product]] = {}
        self._product_cache: dict[str, Product] = {}
        self._metrics_cache: dict[
            tuple[str | None, str | None, str | None, str | None], list[DailyMetric]
        ] = {}
        self._history_cache: dict[tuple[str | None, str | None], list[ChangeEvent]] = {}
        self._restock_cache: dict[tuple[str | None, RestockStatus | None], list[RestockOrder]] = {}

        self.analysis_results: dict[str, Any] = {}
        self.avg_daily_orders_by_sku: dict[str, float] = {}

    @staticmethod
    def _run_tool(fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        try:
            return fn(*args, **kwargs)
        except (StoreClientError, ValueError) as exc:
            raise ToolException(str(exc)) from exc

    def fetch_products(
        self, category: str | None = None, status: ProductStatus | None = None
    ) -> list[Product]:
        """Fetch products using the run-scoped cache."""
        key = (category, status)
        if key in self._products_cache:
            return self._products_cache[key]
        if (None, None) in self._products_cache:
            filtered = [
                p
                for p in self._products_cache[(None, None)]
                if (category is None or p.category == category)
                and (status is None or p.status == status)
            ]
            self._products_cache[key] = filtered
            return filtered

        products = self.client.list_products(category=category, status=status)
        self._products_cache[key] = products
        for product in products:
            self._product_cache.setdefault(product.id, product)
        return products

    def fetch_product(self, product_id: str) -> Product:
        """Fetch a single product using the investigation read cache."""
        if product_id in self._product_cache:
            return self._product_cache[product_id]
        product = self.client.get_product(product_id)
        self._product_cache[product_id] = product
        return product

    def fetch_metrics(
        self,
        product_id: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[DailyMetric]:
        """Fetch daily metrics using the investigation read cache."""
        key = (product_id, category, start_date, end_date)
        if key in self._metrics_cache:
            return self._metrics_cache[key]
        metrics = self.client.list_metrics(
            product_id=product_id,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        self._metrics_cache[key] = metrics
        return metrics

    def fetch_change_history(
        self, product_id: str | None = None, since: str | None = None
    ) -> list[ChangeEvent]:
        """Fetch change history using the investigation read cache."""
        key = (product_id, since)
        if key in self._history_cache:
            return self._history_cache[key]
        if (None, None) in self._history_cache:
            filtered = [
                e
                for e in self._history_cache[(None, None)]
                if (product_id is None or e.product_id == product_id)
                and (since is None or e.timestamp >= since)
            ]
            self._history_cache[key] = filtered
            return filtered
        events = self.client.list_change_history(product_id=product_id, since=since)
        self._history_cache[key] = events
        return events

    def fetch_restock_orders(
        self, product_id: str | None = None, status: RestockStatus | None = None
    ) -> list[RestockOrder]:
        """Fetch restock orders using the investigation read cache."""
        key = (product_id, status)
        if key in self._restock_cache:
            return self._restock_cache[key]
        if (None, None) in self._restock_cache:
            filtered = [
                o
                for o in self._restock_cache[(None, None)]
                if (product_id is None or o.product_id == product_id)
                and (status is None or o.status == status)
            ]
            self._restock_cache[key] = filtered
            return filtered
        orders = self.client.list_restock_orders(product_id=product_id, status=status)
        self._restock_cache[key] = orders
        return orders

    def get_products(
        self, category: str | None = None, status: ProductStatus | None = None
    ) -> dict[str, Any]:
        """List store products with optional category and status filters."""
        products = self._run_tool(self.fetch_products, category=category, status=status)
        return {"count": len(products), "products": [p.model_dump() for p in products]}

    def get_product(self, product_id: str) -> dict[str, Any]:
        """Fetch current catalog details for a single product ID."""
        return self._run_tool(self.fetch_product, product_id).model_dump()

    def get_metrics(
        self,
        product_id: str | None = None,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        include_rows: bool = False,
    ) -> dict[str, Any]:
        """Fetch daily sales metrics filtered by product_id, category, or date range."""
        rows = self._run_tool(
            self.fetch_metrics,
            product_id=product_id,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        if not rows:
            return {"row_count": 0, "summary": None, "rows": []}

        dates = sorted({r.date for r in rows})
        summary = compute_period_summary(rows, start_date or dates[0], end_date or dates[-1])
        payload: dict[str, Any] = {"row_count": len(rows), "summary": summary.model_dump()}
        if len(rows) <= 35 and (include_rows or product_id is not None):
            payload["rows"] = [r.model_dump() for r in rows]
        else:
            payload["rows_note"] = (
                "Raw rows omitted due to size; use analyze_store_performance or filter by product_id."
            )
        return payload

    def get_change_history(
        self, product_id: str | None = None, since: str | None = None
    ) -> dict[str, Any]:
        """Fetch price and status change audit history."""
        events = self._run_tool(self.fetch_change_history, product_id=product_id, since=since)
        return {"count": len(events), "events": [e.model_dump() for e in events]}

    def get_restock_orders(
        self, product_id: str | None = None, status: RestockStatus | None = None
    ) -> dict[str, Any]:
        """Fetch restock orders filtered by product_id and status."""
        orders = self._run_tool(self.fetch_restock_orders, product_id=product_id, status=status)
        return {"count": len(orders), "orders": [o.model_dump() for o in orders]}

    def analyze_store_performance_tool(
        self, recent_days: int = DEFAULT_RECENT_DAYS, category: str | None = None
    ) -> dict[str, Any]:
        """Run deterministic baseline-vs-recent period analysis and product decline ranking."""
        products = self._run_tool(self.fetch_products)
        metrics = self._run_tool(self.fetch_metrics)
        report = analyze_store_performance(
            products, metrics, recent_days=recent_days, category=category
        )
        full_result = report.model_dump()
        self.analysis_results["store_performance"] = full_result

        # Return store totals plus declining SKUs to keep LLM context compact;
        # full 20-SKU breakdown remains stored in self.analysis_results for grounding/tracing.
        declining = [
            p.model_dump() for p in report.product_performances if p.avg_daily_revenue_delta < 0
        ]
        summary_payload = report.model_dump(exclude={"product_performances"})
        summary_payload["total_products_analyzed"] = len(report.product_performances)
        summary_payload["declining_products"] = declining
        return summary_payload

    def analyze_change_impacts_tool(self, product_id: str | None = None) -> dict[str, Any]:
        """Compute before-and-after metrics around each historical price or status change."""
        products = self._run_tool(self.fetch_products)
        metrics = self._run_tool(self.fetch_metrics)
        history = self._run_tool(self.fetch_change_history)
        result = [
            item.model_dump()
            for item in analyze_change_impacts(products, metrics, history, product_id=product_id)
        ]
        self.analysis_results["change_impacts"] = result
        return {"count": len(result), "impacts": result}

    def analyze_inventory_risks_tool(
        self,
        stockout_threshold_days: float = DEFAULT_STOCKOUT_THRESHOLD_DAYS,
        target_coverage_days: int = DEFAULT_RESTOCK_TARGET_DAYS,
    ) -> dict[str, Any]:
        """Compute velocity, coverage days, open orders, and documented restock targets."""
        products = self._run_tool(self.fetch_products)
        metrics = self._run_tool(self.fetch_metrics)
        orders = self._run_tool(self.fetch_restock_orders)
        risks = analyze_inventory_risks(
            products,
            metrics,
            orders,
            stockout_threshold_days=stockout_threshold_days,
            target_coverage_days=target_coverage_days,
        )
        for risk in risks:
            self.avg_daily_orders_by_sku[risk.product_id] = risk.avg_daily_orders
        full_result = [r.model_dump() for r in risks]
        self.analysis_results["inventory_risks"] = full_result
        at_risk = [r.model_dump() for r in risks if r.risk_level != "healthy"]
        return {
            "total_products_analyzed": len(risks),
            "healthy_product_count": len(risks) - len(at_risk),
            "at_risk_count": len(at_risk),
            "risks": at_risk,
        }

    def tools(self) -> list[BaseTool]:
        """Return typed LangChain read and deterministic analysis tools (never write tools)."""
        definitions: list[tuple[Callable[..., Any], str, str, type[BaseModel]]] = [
            (
                self.get_products,
                "get_products",
                "List store products with optional category and status filters.",
                GetProductsArgs,
            ),
            (
                self.get_product,
                "get_product",
                "Fetch current catalog details for a single product ID.",
                GetProductArgs,
            ),
            (
                self.get_metrics,
                "get_metrics",
                "Fetch daily sales metrics filtered by product_id, category, or date range.",
                GetMetricsArgs,
            ),
            (
                self.get_change_history,
                "get_change_history",
                "Fetch price and status change audit history.",
                GetChangeHistoryArgs,
            ),
            (
                self.get_restock_orders,
                "get_restock_orders",
                "Fetch restock orders filtered by product_id and status.",
                GetRestockOrdersArgs,
            ),
            (
                self.analyze_store_performance_tool,
                "analyze_store_performance",
                (
                    "Run deterministic Python analysis comparing baseline vs recent periods and "
                    "ranking product-level revenue declines."
                ),
                AnalyzePerformanceArgs,
            ),
            (
                self.analyze_change_impacts_tool,
                "analyze_change_impacts",
                "Compute before-and-after metrics around each historical price or status change.",
                AnalyzeChangeImpactsArgs,
            ),
            (
                self.analyze_inventory_risks_tool,
                "analyze_inventory_risks",
                (
                    "Compute sales velocity, coverage in days, open restock orders, and "
                    "documented replenishment targets."
                ),
                AnalyzeInventoryRisksArgs,
            ),
        ]
        return [
            StructuredTool.from_function(
                func=fn,
                name=name,
                description=desc,
                args_schema=schema,
                handle_tool_error=True,
            )
            for fn, name, desc, schema in definitions
        ]


def materialize_action_proposals(
    report: InvestigationReport,
    toolbox: StoreToolbox,
) -> list[ActionProposal]:
    """Convert typed structured output proposals into policy-ready ActionProposal records."""
    proposals: list[ActionProposal] = []
    for idx, raw_item in enumerate(report.proposed_actions, start=1):
        item = raw_item.to_typed_proposal()
        product = toolbox.fetch_product(item.product_id)
        current_val: int | float | str
        proposed_val: int | float | str
        estimated_cost: float | None = None

        if isinstance(item, PriceActionProposal):
            current_val = product.price
            proposed_val = item.proposed_price
        elif isinstance(item, StatusActionProposal):
            current_val = product.status
            proposed_val = item.proposed_status
        else:
            current_val = product.stock
            proposed_val = item.proposed_quantity
            if item.proposed_quantity > 0:
                estimated_cost = round(item.proposed_quantity * product.unit_cost, 2)

        proposals.append(
            ActionProposal(
                action_id=f"ACT-{idx:03d}",
                action_type=item.action_type,
                product_id=product.id,
                product_name=product.name,
                current_value=current_val,
                proposed_value=proposed_val,
                reason=item.reason,
                supporting_evidence=item.supporting_evidence,
                estimated_cost=estimated_cost,
            )
        )
    return proposals
