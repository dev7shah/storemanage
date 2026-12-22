from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from langchain_core.language_models.chat_models import BaseChatModel

from agent.client import StoreClient, StoreClientError
from agent.executor import (
    ActionExecutor,
    ApprovalDecision,
    ExecutionResult,
    capture_approval_snapshot,
    current_proposal,
    outcome,
)
from agent.loop import create_chat_model, get_model_name, run_investigation
from agent.policy import ActionProposal, PolicyDecision, evaluate_policy, to_cents
from agent.tools import InvestigationReport, StoreToolbox
from agent.trace import RunTrace, save_trace
from store_api.models import Product

PromptFn = Callable[[str], str]


@dataclass
class RunOptions:
    """Optional runtime configuration and I/O hooks for run_store_agent."""

    dry_run: bool = False
    traces_dir: Path | str = Path("traces")
    max_iterations: int = 10
    prompt_fn: PromptFn = input
    out: TextIO = sys.stdout
    executor: ActionExecutor | None = None


def load_dotenv(env_path: Path = Path(".env")) -> None:
    """Populate unset environment variables from a local .env file if present."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        clean_key = key.strip()
        clean_val = value.strip().strip('"').strip("'")
        if clean_key:
            os.environ.setdefault(clean_key, clean_val)


def parse_approval_input(raw_input: str) -> bool:
    """Require explicit 'y' or 'yes'; default to rejection on empty/ambiguous input."""
    return raw_input.strip().lower() in {"y", "yes"}


def _format_value(action_type: str, value: object) -> str:
    if action_type == "update_price" and isinstance(value, (int, float)):
        return f"${to_cents(value):.2f}"
    if action_type == "create_restock" and isinstance(value, int):
        return f"{value} units"
    return str(value)


def _format_impact(amount: float) -> str:
    sign = "-" if amount < 0 else "+"
    return f"{sign}${abs(amount):,.2f}/day"


def _format_transition(action_type: str, current: object, proposed: object) -> str:
    if action_type == "create_restock":
        return f"stock {current} units -> order +{proposed} units"
    return f"{_format_value(action_type, current)} -> {_format_value(action_type, proposed)}"


def _render_diagnosis(
    report: InvestigationReport,
    out: TextIO,
) -> None:
    out.write("\n=== Store Performance Summary ===\n")
    out.write(f"{report.store_performance_summary}\n")

    out.write("\n=== Root Cause Analysis ===\n")
    if not report.root_cause_findings:
        out.write("No active revenue-decline root causes reported.\n")
    for idx, finding in enumerate(report.root_cause_findings, start=1):
        impact_str = (
            f" | Est. daily revenue impact: {_format_impact(finding.estimated_daily_revenue_impact)}"
            if finding.estimated_daily_revenue_impact is not None
            else ""
        )
        out.write(
            f"{idx}. [{finding.product_id}] {finding.product_name} ({finding.issue_type}){impact_str}\n"
            f"   Model interpretation: {finding.description}\n"
            f"   Confirmed evidence: {finding.confirmed_evidence}\n"
            f"   Inferred cause: {finding.inferred_cause}\n"
        )
        if finding.historical_change_evidence:
            out.write(f"   Change history: {finding.historical_change_evidence}\n")
        out.write(f"   Recommended action: {finding.recommended_action}\n")

    out.write("\n=== Urgent Inventory Risks ===\n")
    if not report.inventory_risks:
        out.write("No urgent inventory risks identified.\n")
    for idx, risk in enumerate(report.inventory_risks, start=1):
        out.write(
            f"{idx}. [{risk.product_id}] {risk.product_name} ({risk.risk_type})\n"
            f"   Model interpretation: {risk.description}\n"
            f"   Verified metrics: {risk.verified_metrics}\n"
            f"   Open restock status: {risk.open_restock_status}\n"
            f"   Recommended action: {risk.recommended_action}\n"
        )


def _render_proposal(proposal: ActionProposal, decision: PolicyDecision, out: TextIO) -> None:
    cost_line = (
        f"\n   Estimated Cost: ${proposal.estimated_cost:,.2f}"
        if proposal.estimated_cost is not None
        else ""
    )
    out.write(
        f"- {proposal.action_id}: {proposal.action_type} on {proposal.product_id} "
        f"({proposal.product_name})\n"
        f"   Current -> Proposed: "
        f"{_format_transition(proposal.action_type, proposal.current_value, proposal.proposed_value)}"
        f"{cost_line}\n"
        f"   Proposed reason: {proposal.reason}\n"
        f"   Evidence: {proposal.supporting_evidence}\n"
        f"   Policy Result: {decision.decision.upper()} "
        f"(rules: {', '.join(decision.applicable_rules)})\n"
    )
    if decision.rejection_reasons:
        out.write(f"   Policy Rejections: {'; '.join(decision.rejection_reasons)}\n")
    if decision.notes:
        out.write(f"   Policy Notes: {'; '.join(decision.notes)}\n")


def _render_execution_sections(
    results: list[ExecutionResult],
    trace_path: Path,
    dry_run: bool,
    out: TextIO,
) -> None:
    out.write("\n=== Verified Execution Results ===\n")
    if dry_run:
        out.write("Dry-run mode enabled: no write requests were executed.\n")
    elif not results:
        out.write("No actions executed.\n")
    else:
        out.writelines(
            f"- {res.action_id} [{res.product_id} {res.product_name}] ({res.action_type}): "
            f"{res.outcome.upper()}\n"
            f"   Detail: {res.detail}\n"
            for res in results
        )
        out.write(
            "Note: Verified writes confirm store configuration/order state only; "
            "future revenue impact must be observed after deployment.\n"
        )

    out.write("\n=== Saved Trace Location ===\n")
    out.write(f"{trace_path}\n")


def _approve(
    proposal: ActionProposal, options: RunOptions, trace: RunTrace, change: str = ""
) -> ApprovalDecision:
    if change:
        options.out.write(f"State changed since approval: {change}.\n")
    verb = "Re-approve" if change else "Approve"
    transition = _format_transition(
        proposal.action_type, proposal.current_value, proposal.proposed_value
    )
    cost = f" (${proposal.estimated_cost:,.2f})" if proposal.estimated_cost is not None else ""
    answer = options.prompt_fn(
        f"{verb} {proposal.action_id} ({proposal.action_type} {proposal.product_id}: "
        f"{transition}{cost})? [y/N]: "
    )
    approved = parse_approval_input(answer)
    label = "approved" if approved else "rejected"
    decision = ApprovalDecision(
        action_id=proposal.action_id,
        approved=approved,
        decision_label=("reconfirmation_" if change else "") + label,
        reason=change or ("Explicit approval." if approved else "Rejected or ambiguous input."),
    )
    trace.approval_decisions.append(decision.model_dump(exclude={"snapshot"}))
    return decision


def _review_action(
    proposal: ActionProposal,
    toolbox: StoreToolbox,
    executor: ActionExecutor,
    trace: RunTrace,
    options: RunOptions,
) -> ExecutionResult | None:
    snapshot = capture_approval_snapshot(toolbox.client, proposal)
    proposal = current_proposal(proposal, snapshot.product)
    velocity = toolbox.avg_daily_orders_by_sku.get(proposal.product_id)
    policy = evaluate_policy(proposal, snapshot.product, snapshot.open_restock_orders, velocity)
    trace.proposed_actions.append(proposal.model_dump())
    trace.policy_decisions.append(policy.model_dump())
    _render_proposal(proposal, policy, options.out)

    if options.dry_run or policy.decision != "allowed":
        label = "dry_run" if options.dry_run else f"skipped_{policy.decision}"
        detail = "; ".join(policy.rejection_reasons or policy.notes) or "Dry run."
        decision = ApprovalDecision(
            action_id=proposal.action_id, approved=False, decision_label=label, reason=detail
        )
        trace.approval_decisions.append(decision.model_dump(exclude={"snapshot"}))
        if options.dry_run:
            return None
        status = "blocked_by_policy" if policy.decision == "blocked" else "no_change_required"
        result = outcome(proposal, status, detail, proposal.current_value, policy)
    else:
        approval = _approve(proposal, options, trace)
        approval.snapshot = snapshot

        def reconfirm(
            current: ActionProposal, _product: Product, fresh: PolicyDecision, diff: str
        ) -> bool:
            trace.policy_decisions.append(fresh.model_dump())
            return _approve(current, options, trace, diff).approved

        result = executor.execute_proposal(proposal, approval, velocity, reconfirm)
    return result


def _determine_final_status(
    proposals: list[ActionProposal],
    results: list[ExecutionResult],
    dry_run: bool,
) -> str:
    if dry_run:
        return "dry_run_completed"
    if not proposals:
        return "no_actions_proposed"
    outcomes = {r.outcome for r in results}
    if outcomes & {"verification_failed", "execution_failed", "outcome_unknown"}:
        return "partial_failure" if "verified_success" in outcomes else "failed"
    if outcomes <= {"rejected_by_human", "blocked_by_policy", "no_change_required"}:
        return "all_rejected"
    return "completed"


def run_store_agent(
    user_request: str,
    *,
    client: StoreClient,
    llm: BaseChatModel,
    options: RunOptions | None = None,
) -> tuple[RunTrace, Path]:
    """Execute the complete store-operations workflow and persist a structured JSON trace."""
    opts = options or RunOptions()
    t_start = time.monotonic()
    trace = RunTrace(
        user_request=user_request,
        model=get_model_name(llm),
        store_api_url=client.base_url,
        dry_run=opts.dry_run,
    )
    toolbox = StoreToolbox(client)
    executor = opts.executor or ActionExecutor(client)

    results: list[ExecutionResult] = []
    retry_start = len(client.retry_events)
    write_start = len(executor.write_requests)
    check_start = len(executor.verification_attempts)
    try:
        investigation = run_investigation(user_request, llm, toolbox, trace, opts.max_iterations)
        if investigation.report is None:
            opts.out.write(f"Investigation failed: {investigation.error}\n")
        else:
            _render_diagnosis(investigation.report, opts.out)
            opts.out.write("\n=== Proposed Actions & Policy Checks ===\n")
            for proposal in investigation.proposals:
                result = _review_action(proposal, toolbox, executor, trace, opts)
                if result:
                    results.append(result)
            trace.status = _determine_final_status(investigation.proposals, results, opts.dry_run)
    except (StoreClientError, ValueError, EOFError, KeyboardInterrupt) as exc:
        trace.error = str(exc) or "Review interrupted."
        trace.status = "partial_failure" if results else "failed"
        opts.out.write(f"Run stopped: {trace.error}\n")
    finally:
        trace.execution_outcomes = [r.model_dump() for r in results]
        trace.write_requests = [r.model_dump() for r in executor.write_requests[write_start:]]
        trace.verification_attempts = [
            v.model_dump() for v in executor.verification_attempts[check_start:]
        ]
        trace.http_retry_events = [e.model_dump() for e in client.retry_events[retry_start:]]
        trace.total_duration_ms = round((time.monotonic() - t_start) * 1000, 2)
        trace_path = save_trace(trace, opts.traces_dir)

    _render_execution_sections(results, trace_path, opts.dry_run, opts.out)
    return trace, trace_path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent.cli",
        description="Store Operations AI Agent CLI",
    )
    parser.add_argument(
        "request",
        help="Natural-language operational request from the store manager.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Investigate and display proposals/policy checks without executing writes.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override OPENAI_MODEL (default from env or gpt-4o-mini).",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="Override STORE_API_URL (default from env or http://127.0.0.1:8100).",
    )
    parser.add_argument(
        "--traces-dir",
        default="traces",
        help="Directory to write JSON run traces (default: traces).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=10,
        help="Maximum LLM reasoning iterations (default: 10).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for the Store Operations AI Agent."""
    load_dotenv()
    args = _build_parser().parse_args(argv)

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_openai_api_key_here":
        sys.stderr.write(
            "Error: OPENAI_API_KEY environment variable is required to run the live agent.\n"
            "Copy .env.example to .env and set OPENAI_API_KEY, or export it in your shell.\n"
        )
        return 1

    model = args.model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    api_url = args.api_url or os.environ.get("STORE_API_URL", "http://127.0.0.1:8100")

    llm = create_chat_model(api_key=api_key, model=model)
    with StoreClient(base_url=api_url) as client:
        trace, _ = run_store_agent(
            args.request,
            client=client,
            llm=llm,
            options=RunOptions(
                dry_run=args.dry_run,
                traces_dir=Path(args.traces_dir),
                max_iterations=args.max_iterations,
            ),
        )

    return int(trace.status in {"failed", "partial_failure"})


if __name__ == "__main__":
    raise SystemExit(main())
