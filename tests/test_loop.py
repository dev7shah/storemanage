from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from openai import APIConnectionError
from pydantic import Field

from agent.cli import RunOptions, main, run_store_agent
from agent.client import StoreClient
from agent.executor import ActionExecutor
from agent.loop import run_investigation
from agent.tools import StoreToolbox
from agent.trace import RunTrace
from store_api.app import create_app
from store_api.models import FaultConfig


class ScriptBox:
    """Mutable queue wrapper unaffected by Pydantic model copying in bind_tools."""

    def __init__(self, responses: list[AIMessage | Exception]) -> None:
        self.responses = list(responses)


class FakeToolChatModel(BaseChatModel):
    """Deterministic LangChain BaseChatModel returning scripted AIMessages or errors."""

    script: ScriptBox
    model_name: str = "fake-gpt"
    bound_tools: list[Any] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> FakeToolChatModel:
        return self.__class__(
            script=self.script,
            model_name=self.model_name,
            bound_tools=list(tools),
        )

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        if not self.script.responses:
            raise AssertionError(f"FakeToolChatModel exhausted after {len(messages)} messages.")
        nxt = self.script.responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return ChatResult(generations=[ChatGeneration(message=nxt)])


def _ai_tool_msg(calls: list[tuple[str, str, dict[str, Any]]]) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"id": cid, "name": name, "args": args} for cid, name, args in calls],
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
    )


def _analysis_calls() -> AIMessage:
    return _ai_tool_msg(
        [
            ("performance", "analyze_store_performance", {}),
            ("history", "analyze_change_impacts", {}),
            ("inventory", "analyze_inventory_risks", {}),
        ]
    )


def _investigation_report_args(*, include_blocked_proposal: bool = False) -> dict[str, Any]:
    proposals: list[dict[str, Any]] = [
        {
            "action_type": "update_price",
            "product_id": "SKU-001",
            "proposed_price": 99.00,
            "reason": "Revert the 40.4% automated price hike back to $99.00.",
            "supporting_evidence": (
                "CHG-003 raised price from $99.00 to $139.00 on 2026-11-20; orders fell >75%."
            ),
        },
        {
            "action_type": "update_status",
            "product_id": "SKU-014",
            "proposed_status": "active",
            "reason": "Restore visibility for SKU-014 hidden during bulk import.",
            "supporting_evidence": (
                "CHG-004 set status to hidden on 2026-11-22; revenue dropped from ~$1,746/day to $0."
            ),
        },
        {
            "action_type": "create_restock",
            "product_id": "SKU-008",
            "proposed_quantity": 381,
            "reason": "Replenish SKU-008 to a 14-day coverage target (~486 units minus 105 stock).",
            "supporting_evidence": (
                "Stock is 105 units at ~34.7 orders/day (~3.0 days left) with 0 open restock orders."
            ),
        },
    ]
    if include_blocked_proposal:
        proposals.append(
            {
                "action_type": "update_price",
                "product_id": "SKU-019",
                "proposed_price": 12.00,
                "reason": "Discount out-of-stock cable to boost interest.",
                "supporting_evidence": "Revenue fell after OOS.",
            }
        )

    return {
        "store_performance_summary": (
            "Average daily revenue dropped ~18.2% in the final 10 days (2026-11-21 to 2026-11-30) "
            "compared to the baseline 20 days while page views stayed flat (~-1.5%)."
        ),
        "root_cause_findings": [
            {
                "product_id": "SKU-001",
                "product_name": "AeroPod Pro Wireless Earbuds",
                "issue_type": "price_hike_conversion_drop",
                "description": (
                    "Price rose from $99.00 to $139.00 on 2026-11-20 followed by sharp order decline."
                ),
                "confirmed_evidence": "Daily revenue fell -$2,090.20/day; conversion fell ~78%.",
                "inferred_cause": "Customers likely rejected the 40.4% price increase.",
                "historical_change_evidence": "CHG-003 by pricing_sync_bot on 2026-11-20",
                "recommended_action": "Revert price to $99.00.",
                "estimated_daily_revenue_impact": -2090.2,
            },
            {
                "product_id": "SKU-014",
                "product_name": "ErgoStand Aluminum Laptop Riser",
                "issue_type": "product_hidden",
                "description": "Catalog status changed to hidden on 2026-11-22, halting sales.",
                "confirmed_evidence": (
                    "Daily revenue dropped -$1,577.60/day; orders went from ~30.1/day to 0."
                ),
                "inferred_cause": "Unintended bulk catalog import override.",
                "historical_change_evidence": "CHG-004 by catalog_import_v2 on 2026-11-22",
                "recommended_action": "Set status back to active.",
                "estimated_daily_revenue_impact": -1577.6,
            },
        ],
        "inventory_risks": [
            {
                "product_id": "SKU-008",
                "product_name": "Luma Desk Lamp Pro",
                "risk_type": "urgent_stockout_risk",
                "description": "Only ~3.0 days of inventory remaining at ~34.7 orders/day.",
                "verified_metrics": "stock=105, avg_daily_orders=34.7, coverage_days=3.03",
                "open_restock_status": "No open restock orders.",
                "recommended_action": "Order 381 units to reach 14-day target.",
            },
            {
                "product_id": "SKU-019",
                "product_name": "Braided USB-C Cable 2m",
                "risk_type": "out_of_stock_restock_open",
                "description": "Currently out of stock, but replenishment is already open.",
                "verified_metrics": "stock=0, open_restock_quantity=300",
                "open_restock_status": "RO-002 (300 units open)",
                "recommended_action": "No duplicate restock needed.",
            },
        ],
        "proposed_actions": proposals,
    }


def test_agent_loop_tool_dispatch_validation_cache_and_separation() -> None:
    app = create_app(FaultConfig(rate_limit_every=0))
    http_client = TestClient(app)
    request_counter = {"get_products": 0}
    original_list_products = StoreClient.list_products

    client = StoreClient(http_client=http_client)
    toolbox = StoreToolbox(client)

    # Separation: write execution endpoints are never exposed as LangChain tools.
    tool_names = {t.name for t in toolbox.tools()}
    assert not (tool_names & {"update_price", "update_status", "create_restock_order"})
    assert {
        "get_products",
        "get_product",
        "get_metrics",
        "get_change_history",
        "get_restock_orders",
        "analyze_store_performance",
        "analyze_change_impacts",
        "analyze_inventory_risks",
    } == tool_names

    # Spy on client.list_products to confirm investigation read caching works.
    def counted_list_products(self: StoreClient, category=None, status=None):  # type: ignore[no-untyped-def]
        request_counter["get_products"] += 1
        return original_list_products(self, category=category, status=status)

    client.list_products = counted_list_products.__get__(client, StoreClient)  # type: ignore[method-assign]

    model = FakeToolChatModel(
        script=ScriptBox(
            [
                # Turn 1: invalid date arg, unknown tool, and valid get_products.
                _ai_tool_msg(
                    [
                        ("c1", "get_metrics", {"start_date": "not-a-date"}),
                        ("c2", "execute_write_now", {}),
                        ("c3", "get_products", {}),
                    ]
                ),
                # Turn 2: repeated get_products (hits cache!) + deterministic analysis tools.
                _ai_tool_msg(
                    [
                        ("c4", "get_products", {}),
                        ("c5", "analyze_store_performance", {"recent_days": 10}),
                        ("c6", "analyze_change_impacts", {}),
                        ("c7", "analyze_inventory_risks", {}),
                    ]
                ),
                # Turn 3: structured output via LangChain ToolStrategy(InvestigationReport).
                _ai_tool_msg([("c8", "InvestigationReport", _investigation_report_args())]),
            ]
        )
    )
    trace = RunTrace(
        user_request="Diagnose revenue drop",
        model=model.model_name,
        store_api_url="http://testserver",
    )

    result = run_investigation("Diagnose revenue drop", model, toolbox, trace, max_iterations=6)
    assert result.status == "investigation_completed"
    assert len(result.proposals) == 3
    assert [p.action_type for p in result.proposals] == [
        "update_price",
        "update_status",
        "create_restock",
    ]
    # Unfiltered /products should have been fetched only once despite multiple calls.
    assert request_counter["get_products"] == 1

    # Invalid date arg and unknown tool returned LangChain error ToolMessages without crashing.
    turn1_errors = [tc.error for tc in trace.iterations[0].tool_calls]
    assert turn1_errors[0] is not None
    assert turn1_errors[1] is not None
    assert turn1_errors[2] is None


def test_agent_loop_handles_max_iterations_provider_errors_and_missing_report() -> None:
    app = create_app(FaultConfig(rate_limit_every=0))
    client = StoreClient(http_client=TestClient(app))

    # Max iterations reached via ModelCallLimitMiddleware.
    toolbox_max = StoreToolbox(client)
    model_max = FakeToolChatModel(
        script=ScriptBox([_ai_tool_msg([("c1", "get_products", {})]) for _ in range(4)])
    )
    trace_max = RunTrace(
        user_request="Check", model=model_max.model_name, store_api_url="http://test"
    )
    res_max = run_investigation("Check", model_max, toolbox_max, trace_max, max_iterations=2)
    assert res_max.status == "max_iterations_reached"
    assert trace_max.status == "failed"

    # Provider error (e.g. OpenAI APIConnectionError).
    toolbox_err = StoreToolbox(client)
    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    model_err = FakeToolChatModel(
        script=ScriptBox([APIConnectionError(message="network down", request=req)])
    )
    trace_err = RunTrace(
        user_request="Check", model=model_err.model_name, store_api_url="http://test"
    )
    res_err = run_investigation("Check", model_err, toolbox_err, trace_err, max_iterations=3)
    assert res_err.status == "provider_error"
    assert trace_err.status == "failed"

    # Plain text response without structured InvestigationReport output.
    toolbox_plain = StoreToolbox(client)
    model_plain = FakeToolChatModel(script=ScriptBox([AIMessage(content="Just plain text.")]))
    trace_plain = RunTrace(
        user_request="Check", model=model_plain.model_name, store_api_url="http://test"
    )
    res_plain = run_investigation(
        "Check", model_plain, toolbox_plain, trace_plain, max_iterations=3
    )
    assert res_plain.status == "missing_structured_output"
    assert trace_plain.status == "failed"


def test_end_to_end_cli_workflow_with_faults_approval_rejection_and_trace(tmp_path: Path) -> None:
    now_ref = [100.0]
    app = create_app(
        FaultConfig(
            rate_limit_every=7, silent_price_fail_mode="first_write", status_lag_seconds=2.0
        ),
        clock=lambda: now_ref[0],
    )
    http_client = TestClient(app)
    http_client.post("/admin/reset")
    http_client.post(
        "/admin/faults",
        json={
            "rate_limit_every": 7,
            "silent_price_fail_mode": "first_write",
            "status_lag_seconds": 2.0,
        },
    )

    def fake_sleep(seconds: float) -> None:
        now_ref[0] += seconds

    client = StoreClient(http_client=http_client, sleep=fake_sleep)
    executor = ActionExecutor(
        client,
        sleep=fake_sleep,
        clock=lambda: now_ref[0],
        status_poll_interval=0.5,
        status_timeout=5.0,
    )

    # Run 1: Approve ACT-001 (SKU-001 price), ACT-002 (SKU-014 status), reject ACT-003 (SKU-008 restock),
    # while ACT-004 (SKU-019 OOS discount) is blocked by policy.
    model_run1 = FakeToolChatModel(
        script=ScriptBox(
            [
                _ai_tool_msg(
                    [
                        ("c1", "analyze_store_performance", {"recent_days": 10}),
                        ("c2", "analyze_change_impacts", {}),
                        ("c3", "analyze_inventory_risks", {}),
                    ]
                ),
                _ai_tool_msg(
                    [
                        (
                            "c4",
                            "InvestigationReport",
                            _investigation_report_args(include_blocked_proposal=True),
                        )
                    ]
                ),
            ]
        )
    )
    answers = iter(["y", "yes", ""])
    output = io.StringIO()
    trace, trace_path = run_store_agent(
        "Revenue is down about 20% recently even though traffic is roughly flat. Find out why and propose fixes.",
        client=client,
        llm=model_run1,
        options=RunOptions(
            dry_run=False,
            traces_dir=tmp_path,
            prompt_fn=lambda _prompt: next(answers),
            out=output,
            executor=executor,
        ),
    )

    text = output.getvalue()
    assert "Store Performance Summary" in text
    assert "Root Cause Analysis" in text
    assert "Urgent Inventory Risks" in text
    assert "Saved Trace Location" in text
    assert trace_path.exists()

    saved = json.loads(trace_path.read_text(encoding="utf-8"))
    assert saved["run_id"] == trace.run_id
    assert saved["status"] == "completed"
    assert len(saved["iterations"]) == 2
    assert saved["iterations"][0]["token_usage"]["total_tokens"] == 150
    assert len(saved["http_retry_events"]) >= 1
    assert len(saved["write_requests"]) >= 3
    assert len(saved["verification_attempts"]) >= 4

    outcomes_by_id = {o["action_id"]: o["outcome"] for o in saved["execution_outcomes"]}
    assert outcomes_by_id == {
        "ACT-001": "verified_success",
        "ACT-002": "verified_success",
        "ACT-003": "rejected_by_human",
        "ACT-004": "blocked_by_policy",
    }
    assert client.get_product("SKU-001").price == 99.00
    assert client.get_product("SKU-014").status == "active"
    assert len(client.list_restock_orders(status="open")) == 1

    # Run 2: Dry-run mode after resetting store performs zero writes.
    http_client.post("/admin/reset")
    model_dry = FakeToolChatModel(
        script=ScriptBox(
            [
                _analysis_calls(),
                _ai_tool_msg([("d2", "InvestigationReport", _investigation_report_args())]),
            ]
        )
    )
    dry_out = io.StringIO()
    dry_trace, _ = run_store_agent(
        "Dry run check",
        client=client,
        llm=model_dry,
        options=RunOptions(dry_run=True, traces_dir=tmp_path, out=dry_out),
    )
    assert dry_trace.status == "dry_run_completed"
    assert dry_trace.write_requests == []
    assert client.get_product("SKU-001").price == 139.00


def test_structured_proposal_validation_recovers_via_tool_strategy() -> None:
    app = create_app(FaultConfig(rate_limit_every=0))
    client = StoreClient(http_client=TestClient(app))
    toolbox = StoreToolbox(client)

    bad_report = {
        "store_performance_summary": "",
        "proposed_actions": [
            {
                "action_type": "create_restock",
                "product_id": "SKU-008",
                "proposed_quantity": "not-an-int",
                "reason": "low stock",
                "supporting_evidence": "3 days left",
            }
        ],
    }
    model = FakeToolChatModel(
        script=ScriptBox(
            [
                _analysis_calls(),
                _ai_tool_msg([("s1", "InvestigationReport", bad_report)]),
                _ai_tool_msg([("s2", "InvestigationReport", _investigation_report_args())]),
            ]
        )
    )
    trace = RunTrace(
        user_request="Investigate", model=model.model_name, store_api_url="http://testserver"
    )
    result = run_investigation("Investigate", model, toolbox, trace, max_iterations=4)
    assert result.status == "investigation_completed"
    assert len(trace.iterations) == 3
    assert trace.iterations[1].tool_calls[0].error is not None
    assert len(result.proposals) == 3


def test_cli_exits_cleanly_when_openai_api_key_missing(monkeypatch: Any) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert main(["Revenue dropped 20%"]) == 1


def _run_script(
    tmp_path: Path, client: StoreClient, messages: list[AIMessage | Exception], answers: list[str]
) -> tuple[dict[str, Any], list[str], str]:
    prompts = []
    output = io.StringIO()

    def prompt(message: str) -> str:
        prompts.append(message)
        return answers.pop(0)

    _, path = run_store_agent(
        "Investigate the revenue drop",
        client=client,
        llm=FakeToolChatModel(script=ScriptBox(messages)),
        options=RunOptions(traces_dir=tmp_path, prompt_fn=prompt, out=output),
    )
    return json.loads(path.read_text()), prompts, output.getvalue()


def _report_message(report: dict[str, Any]) -> AIMessage:
    return _ai_tool_msg([("report", "InvestigationReport", report)])


def test_report_without_analysis_never_reaches_approval(tmp_path: Path) -> None:
    client = StoreClient(http_client=TestClient(create_app(FaultConfig(rate_limit_every=0))))
    report = _investigation_report_args()
    report["store_performance_summary"] = "Revenue rose 99%."
    trace, prompts, output = _run_script(tmp_path, client, [_report_message(report)], [])
    assert trace["status"] == "failed"
    assert "Missing analysis" in trace["error"]
    assert not prompts and not trace["write_requests"]
    assert "rose 99%" not in output


def test_approval_uses_fresh_price_and_verified_metrics(tmp_path: Path, monkeypatch: Any) -> None:
    store = TestClient(create_app(FaultConfig(rate_limit_every=0, silent_price_fail_mode="off")))
    client = StoreClient(http_client=store)
    get_product = client.get_product

    def concurrent_edit(sku: str):
        client.update_price(sku, 110, "Another manager changed the price before review")
        monkeypatch.setattr(client, "get_product", get_product)
        return get_product(sku)

    monkeypatch.setattr(client, "get_product", concurrent_edit)
    report = _investigation_report_args()
    report["proposed_actions"] = report["proposed_actions"][:1]
    report["store_performance_summary"] = "Revenue rose 99%."
    report["root_cause_findings"][0]["confirmed_evidence"] = "Invented numbers"
    report["inventory_risks"][0]["verified_metrics"] = "Invented numbers"
    trace, prompts, output = _run_script(
        tmp_path, client, [_analysis_calls(), _report_message(report)], ["yes"]
    )
    assert "rose 99%" not in output and "Invented numbers" not in output
    assert "-18.24%" in output and "3.03 days" in output
    assert len(prompts) == 1 and "$110.00 -> $99.00" in prompts[0]
    assert trace["proposed_actions"][0]["current_value"] == 110
    assert get_product("SKU-001").price == 99


def test_provider_failure_preserves_prior_calls(tmp_path: Path) -> None:
    client = StoreClient(http_client=TestClient(create_app(FaultConfig(rate_limit_every=0))))
    error = APIConnectionError(request=httpx.Request("POST", "https://test.invalid"))
    trace, prompts, _ = _run_script(tmp_path, client, [_analysis_calls(), error], [])
    assert trace["status"] == "failed"
    assert len(trace["iterations"][0]["tool_calls"]) == 3
    assert trace["iterations"][0]["token_usage"]["total_tokens"] == 150
    assert not prompts and not trace["write_requests"]


def test_lost_readback_retains_write_and_earlier_success(tmp_path: Path, monkeypatch: Any) -> None:
    from agent.client import AmbiguousRequestError

    store = TestClient(
        create_app(
            FaultConfig(rate_limit_every=0, silent_price_fail_mode="off", status_lag_seconds=0)
        )
    )
    client = StoreClient(http_client=store)
    update = client.update_status

    def unavailable(_sku: str):
        raise AmbiguousRequestError("Read-back unavailable")

    def update_then_fail(*args: Any):
        response = update(*args)
        monkeypatch.setattr(client, "get_product", unavailable)
        return response

    monkeypatch.setattr(client, "update_status", update_then_fail)
    report = _investigation_report_args()
    report["proposed_actions"] = report["proposed_actions"][:2]
    trace, _, _ = _run_script(
        tmp_path, client, [_analysis_calls(), _report_message(report)], ["y", "y"]
    )
    assert store.get("/products/SKU-014").json()["status"] == "active"
    assert trace["status"] == "partial_failure"
    assert [r["outcome"] for r in trace["execution_outcomes"]] == [
        "verified_success",
        "outcome_unknown",
    ]
    assert len(trace["write_requests"]) == 2
    assert trace["write_requests"][1]["status_code"] == 200
    assert not trace["verification_attempts"][-1]["verified"]
    assert "unavailable" in trace["verification_attempts"][-1]["note"]


def test_unjustified_restock_is_never_approved(tmp_path: Path) -> None:
    client = StoreClient(http_client=TestClient(create_app(FaultConfig(rate_limit_every=0))))
    report = _investigation_report_args()
    report["proposed_actions"][2]["proposed_quantity"] = 400
    trace, prompts, _ = _run_script(
        tmp_path, client, [_analysis_calls(), _report_message(report)], []
    )
    assert "Unsupported restock quantity" in trace["error"]
    assert not prompts and not trace["write_requests"]


def test_openai_wire_format_with_simulated_responses(tmp_path: Path, monkeypatch: Any) -> None:
    """Exercise the installed OpenAI SDK and LangChain binding without a paid API call."""
    from langchain_openai._compat import httpx as sdk_http

    from agent.loop import create_chat_model

    turns = iter([_analysis_calls(), _report_message(_investigation_report_args())])

    def respond(_transport: Any, request: sdk_http.Request) -> sdk_http.Response:
        data = json.loads(request.content)
        names = {tool["function"]["name"] for tool in data["tools"]}
        assert "analyze_store_performance" in names and "InvestigationReport" in names
        assert "update_price" not in names
        calls = next(turns).tool_calls
        if calls[0]["name"] == "InvestigationReport":
            assert sum(m["role"] == "tool" for m in data["messages"]) == 3
        message = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": c["id"],
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                }
                for c in calls
            ],
        }
        return sdk_http.Response(
            200,
            json={
                "id": "chatcmpl-test-" + calls[0]["id"],
                "object": "chat.completion",
                "created": 1,
                "model": data["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
            },
        )

    monkeypatch.setattr(sdk_http.HTTPTransport, "handle_request", respond)
    client = StoreClient(http_client=TestClient(create_app(FaultConfig(rate_limit_every=0))))
    trace, _ = run_store_agent(
        "Investigate",
        client=client,
        llm=create_chat_model("offline-test"),
        options=RunOptions(traces_dir=tmp_path, dry_run=True, out=io.StringIO()),
    )
    assert trace.status == "dry_run_completed", trace.error
    assert len(trace.proposed_actions) == 3 and not trace.write_requests


def test_example_run(tmp_path: Path) -> None:
    """Show a reproducible offline walkthrough with pytest -s and no API credentials."""
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    def approve(prompt: str) -> str:
        print(prompt + "y")
        return "y"

    app = create_app(FaultConfig(), clock=lambda: now[0])
    client = StoreClient(base_url="http://testserver", http_client=TestClient(app), sleep=sleep)
    model = FakeToolChatModel(
        model_name="scripted-offline-demo",
        script=ScriptBox([_analysis_calls(), _report_message(_investigation_report_args())]),
    )
    trace, path = run_store_agent(
        "Revenue is down about 20% recently even though traffic is roughly flat. "
        "Find out why and propose fixes.",
        client=client,
        llm=model,
        options=RunOptions(
            traces_dir=tmp_path,
            prompt_fn=approve,
            executor=ActionExecutor(client, sleep=sleep, clock=lambda: now[0]),
        ),
    )
    assert path.exists() and trace.status == "completed"
    assert [r["outcome"] for r in trace.execution_outcomes] == ["verified_success"] * 3
    assert trace.execution_outcomes[-1]["final_observed_value"]["quantity"] == 381
    assert trace.http_retry_events and len(trace.write_requests) == 4
