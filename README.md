# Store Operations Agent

A Python CLI that investigates a revenue drop in the [Express Analytics mock store](https://github.com/ExpressAnalytics/store-ops-starter-kit). It explains the sales impact, flags stock risks and asks a manager to approve each proposed change.

## Try it without an API key

From the repository root, use Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked --extra dev
uv run --extra dev pytest -q -s tests/test_loop.py::test_example_run
uv run --extra dev pytest -q
uv run --extra dev ruff check .
```

The walkthrough uses scripted model responses and approvals, the real LangChain loop, and an isolated FastAPI test store. The clock advances during simulated waits. No external service is required. The [example trace](traces/example_run_trace.json) is from this walkthrough. Its token counts are simulated.

## Run with OpenAI

Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. The defaults are `OPENAI_MODEL=gpt-4o-mini` and `STORE_API_URL=http://127.0.0.1:8100`. The live run sends the request and mock store tool results to the configured model.

Start the mock store in one terminal.

```bash
uv run store-api
```

In another terminal, inspect the proposals first, then run interactively.

```bash
request="Revenue is down about 20% recently even though traffic is roughly flat. Find out why and propose fixes."
uv run store-agent --dry-run "$request"
uv run store-agent "$request"
```

Only `y` or `yes` approves an action. Each approval takes effect immediately. Restart the mock server to restore the seed data. Run traces are saved to `traces/run-*.json` and ignored by Git.

## Example diagnosis

In the seeded store, average daily revenue fell **18.24%** from $16,113.10 on Nov 1–20 to $13,173.40 on Nov 21–30. Daily page views fell just 1.50%. The two largest declines together exceed the net drop because other products gained sales.

| Product | Evidence | Proposed response |
| --- | --- | --- |
| SKU-001 | Daily revenue fell $2,090.20. Conversion fell 78.32% after the Nov 20 price increase. | Restore $99 from $139. |
| SKU-014 | Daily revenue fell $1,577.60. Orders stopped when the product was hidden on Nov 22. | Restore visibility. |
| SKU-008 | 105 units at 34.67 orders per day cover 3.03 days. | Order 381 units for $10,668 to reach 14 days of supply. |
| SKU-019 | No stock remains. RO-002 already covers 300 units. | Track the existing order. |

The dollar changes compare the two store-wide periods. The conversion and order observations compare dates before and after each catalog change. A price reversal is a hypothesis to test against future sales.

### Approval and verification excerpt

```text
Approve ACT-001 (update_price SKU-001: $139.00 -> $99.00)? [y/N]: y
Approve ACT-002 (update_status SKU-014: hidden -> active)? [y/N]: y
Approve ACT-003 (create_restock SKU-008: stock 105 units -> order +381 units ($10,668.00))? [y/N]: y

- ACT-001 [SKU-001 AeroPod Pro Wireless Earbuds] (update_price): VERIFIED_SUCCESS
   Detail: First write did not persist. Retry succeeded. Verified price $99.00.
- ACT-002 [SKU-014 ErgoStand Aluminum Laptop Riser] (update_status): VERIFIED_SUCCESS
   Detail: Verified status 'active' after 3 read(s).
- ACT-003 [SKU-008 Luma Desk Lamp Pro] (create_restock): VERIFIED_SUCCESS
   Detail: Verified RO-003 for 381 units ($10,668.00). Physical stock: 105.
```

## Design and limits

- **Investigation.** LangChain `create_agent` gets typed read and analysis tools. Python computes period comparisons, change impacts and inventory coverage. All three analyses must complete. Python fills in measured evidence and rejects unsupported SKUs or restock quantities. The model supplies explanations and proposals.
- **Review.** The CLI gets fresh product state for the prompt. Python blocks prices below cost, changes over 30%, discounts on empty stock, invalid quantities and redundant replenishment. The executor checks again before writing. A change to relevant state invalidates approval.
- **Verification.** HTTP 429 responses use bounded retries with `Retry-After` or backoff. A silently dropped price gets one retry if state is unchanged. Status updates are polled for up to five seconds. A timed-out order is reconciled against new open orders. A failed read-back leaves the result unknown and retains the write in the trace.
- **Next improvements.** Add conditional writes and idempotency keys if the store API supports them. A concurrent change can still land between the final read and write. Supplier lead times would also make the fixed 14-day coverage target more useful.
