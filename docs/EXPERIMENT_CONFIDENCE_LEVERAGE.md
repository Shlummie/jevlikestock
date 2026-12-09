# Ten-minute confidence and leverage experiment

Protocol `jev-btc-confidence-leverage-10m-v1`. **Implemented as application replay version 5.**

One operator-started run lasts **10 minutes total**, including warm-up and closing positions. All variants run together. The objective is a quick comparison of whether longer holds, confidence filters, and confidence-based size improve the observed result after costs.

| Dimension | Settings |
|---|---|
| Forecast and holding period | 1, 3, 5 minutes |
| Entry filter | All valid forecasts; raw confidence at least 0.80 |
| Target effective leverage | Fixed 1x, 5x, 10x; confidence-based |

That is **24 main variants**, plus six simple momentum references and cash. The main display is six rows (horizon/filter) by four sizing columns. Controls appear in the details.

**Confidence-based sizing:** below 0.80 uses 1x; 0.80 through below 0.90 uses 5x; at least 0.90 uses 10x. Filtered variants skip confidence below 0.80. Use the raw TypeSafe `confidence`, not the selected label's probability. This is a test rule, not an assumed win probability. [TypeSafe confidence](https://docs.typesafe.ai/confidence)

**Capital:** each new experiment account starts once with $10,000 simulated equity. Allocate $1,000 isolated collateral per position, targeting approximately $1,000 / $5,000 / $10,000 exposure. Effective leverage means position value divided by allocated collateral. Fix quantity at the original snapshot, rounded down to recorded BTC precision. One position per account, no stacking, compounding, or automatic margin top-ups. Existing losses and historical runs remain recorded; subsequent ten-minute runs carry the same accounts' balances. Record each run's change separately from cumulative net worth.

**The ten-minute clock**

| Elapsed time | Behavior |
|---|---|
| 0:00-1:00 | Free public-feed warm-up and completed-candle loading |
| From 1:00 | Shared forecasts every five seconds; entries only at their scheduled opportunities |
| Per-horizon cutoff | Enter only if the full forecast horizon and an eight-second closing allowance fit before 10:00 |
| 9:52 | Cancel remaining entry intents and request closure of any remaining positions |
| 10:00 | Stop the run and save the result |

Each horizon's entry opportunities are `65 + k * (horizon + 5)` seconds after Start. The first slot allows five seconds beyond the nominal warm-up for connection setup. This yields the following maximum counts before confidence filtering, errors, or insufficient funds:

| Horizon | Entry times in elapsed seconds | Full trade opportunities per account |
|---|---|---:|
| 1 minute | 65, 130, 195, 260, 325, 390, 455, 520 | 8 |
| 3 minutes | 65, 250 | 2 |
| 5 minutes | 65 | 1 |

A skipped opportunity stays skipped. If an exit remains unresolved in that horizon's group, skip the next group opportunity. Liquidation does not create an extra immediate entry. All accounts within a horizon receive the same scheduled prediction; the filter determines whether they act. A delayed warm-up or feed interruption reduces the sample and never extends the timer. A gap requires 60 seconds of new valid history within the remaining run.

At 10:00, unresolved exposure remains explicitly recorded as incomplete for later recovery. Do not invent a fill or keep a billable inference loop running to finish it. Funding reconciliation may finish after the timed run using public historical records, with no new model requests.

**Model requests and input**

One batched Jev request contains three UP/DOWN Choice questions, each explicitly about the midpoint at the original snapshot plus 60, 180, or 300 seconds. All 24 variants reuse those answers. Choose UP as the declared exact tie-break, retain raw probabilities/confidence, and keep profitability out of the direction question. Later responses never extend an existing exit deadline. [Choice and batching](https://docs.typesafe.ai/primitives/choice)

Inputs retain the existing book, spread/depth, 1/5/10/30/60-second returns, 30-second trade-volume and side-code summaries, 30/60-second volatility, RSI(14), and MACD(12,26,9). Seed the indicators from 250 completed one-minute candles. For longer historical context, add clearly labeled 3- and 5-minute completed-candle close returns, including their timestamps and ages. These do not require a five-minute live-book warm-up and are not mislabeled as current midpoint returns. No account P&L, earlier model predictions, or future data enter the question state.

Keep the received-data as-of joins and existing freshness gates: two-second book age, three-second exchange lag, three-second trailing-anchor tolerance, and 75-second completed-candle age. Volatility samples require 95% coverage. Store mark/oracle/funding observations separately for accounting. Freeze the request schema, prompt strings, requested model alias, and first returned model identifier for the run. A model change, malformed batch, or stale evidence cannot silently produce a trade.

**Execution and leverage accounting**

Retain observed spread and published depth, 4.5 bp taker fee per side, 1 bp assumed extra adverse slippage per side, and 250 ms order delay per side. The fee matches the documented base schedule; slippage and delay are simulator assumptions. Each counterfactual account independently walks the same book for its own size. Fees use actual fill notional; do not subtract spread or slippage twice. [Hyperliquid fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees)

A fill requires a fresh book both received and generated after order arrival. Entry waits at most two seconds for sufficient depth, requires the response to be no more than three seconds old, and fills completely or is rejected. Submit the scheduled exit at the original snapshot plus its horizon, then apply exit delay and actual available depth. Failed exits retain exposure, subject to the ten-minute stopping rule.

Use isolated collateral and recorded BTC margin tiers. Charge entry fees against the declared isolated-equity ledger, check fill-time initial-margin feasibility, and calculate maintenance from quantity times mark price and the recorded tier formula. Spare cash cannot rescue the isolated position automatically. Record funding at the documented hourly settlements, with unknown rates or uncertain oracle valuation explicitly marked. [Margining](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/margining), [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding)

Liquidation checks use captured mark updates, not the midpoint used to score direction. Prefer initialized `fastAssetCtxs`, merging partial updates on a healthy connection; omitted BTC fields mean unchanged. Mark-health loss blocks entries and prompts closure within the remaining time. A position spanning an unknown mark path is incomplete. A maintenance breach triggers a simulated forced market close; a two-thirds-maintenance backstop breach before closure uses the declared approximation of forfeiting the remaining position and isolated collateral, with any uncovered deficit recorded separately. Public feeds cannot reproduce private liquidator execution exactly. [Liquidation rules](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/liquidations), [WebSocket formats](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions)

An account retires if it reaches 20% drawdown from its cumulative net-worth peak or cannot fund its next fixed collateral allocation. Its losses stay in the result. No extra take-profit, stop-loss, or recovery trading rule is added to this first screen.

**Controls and scoring**

The six momentum references use the same opportunity, horizon, filter, and model-response release time, with $1,000 target notional. The one-minute signal uses the same trailing midpoint return; three- and five-minute momentum use the explicitly labeled completed-candle close returns. Zero momentum abstains. Gated momentum uses Jev confidence and bears its model expense; ungated momentum and cash have no standalone inference expense.

Show net P&L, gross price movement, every cost component, drawdown, closed trades, direction accuracy with unchanged outcomes separated, profitable-trade rate, turnover, notional-time exposure, simulated liquidations, skipped entries, and unresolved exposure. For each eligible opportunity, net trading basis points are `10,000 * net_trading_PnL / intended_notional`; a valid no-entry or failed entry contributes zero and an unresolved trade remains unknown. An account with no trades is labeled **No trades**, with its API expense and skip reasons still visible.

Compare filters within the same horizon and fixed leverage. Compare fixed leverage and confidence sizing using both dollar P&L and exposure/return-per-notional. A larger dollar result by itself is not evidence that confidence improved signal quality. There is no fitted exposure control, calibration phase, formal significance test, or minimum-trade requirement in this short protocol. Report **best observed in this run**, including the sample count; do not label a one-trade result a proven profitable strategy.

**Request and cost limits**

There is one request every five seconds, one in flight, a four-second timeout, and no snapshot retries. Requests run only from elapsed 60 through 530 seconds: at most **95 scheduled requests**, with a separate **120-attempt hard guard**. No request after elapsed 532 seconds can authorize even the shortest full horizon, so new inference stops there.

Set a proposed $0.25 estimated API-expense guard per run and reserve $0.01 before an attempt. Missing usage or pricing stops new calls. The guard is an estimate, not a provider-enforced invoice ceiling. The prior measured batch cost suggests about **$0.02** for 95 calls; the new payload's actual usage must be recorded.

Charge actual provider expense once at experiment level. For a conservative standalone result, subtract the whole run's shared stream expense from each model-dependent counterfactual account; never sum those repeated hypothetical expenses into an invoice. API expense is external to exchange collateral but included in reported net worth and drawdown.

**Completion**

At the end, save the six-row comparison, all ledger/market/model evidence, and a replay archive. Label the run completed or incomplete, with the reason. There is no automatic repeat. A later operator-started ten-minute run uses the same fixed settings and carries balances; a changed rule receives a new protocol identity. Keep every previous result visible.

Open the local app, select **10-minute confidence & leverage**, choose **LIVE**, and press **Start 10-minute experiment**. Opening the page does not call Jev. The countdown includes the full 60-second warm-up. **DEMO FIXTURE** follows the same clock using synthetic prices and mocked responses. Results are automatically archived under `data/exports/` on completion or interruption; the dashboard also exports the current ledger. Legacy replay versions 1-4 remain supported.

Balances and risk peaks carry across development/evaluation labels within the same protocol and source. Demo and live accounts remain separate. Unknown prior API charges or funding block a new run until reconciled. A previous missing mark path remains flagged in cumulative history even after its positions close; the recorded balance carries without erasing losses.

Setup verification uses fixtures and read-only public market checks, with zero additional paid model calls.

The [machine-readable specification](experiment-confidence-leverage.v1.json) contains the exact parameters and question template.
