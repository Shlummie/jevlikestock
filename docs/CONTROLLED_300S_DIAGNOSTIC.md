# Controlled five-minute diagnostic

Protocol: `jev-btc-300s-candle-ab-v1`, reducer **9**. This is an addition to the existing Streamlit/SQLite application. Versions 1–8 keep their original reducers, prompts, accounting and replay. The new results are never pooled with their headlines.

## Start, pause and resume

1. Run `launch.cmd` and select **Controlled 5-minute diagnostic** in **Experiment**.
2. Choose **LIVE** for public BTC data and billable TypeSafe requests, or **DEMO FIXTURE** for synthetic data and mocked answers. The credential stays in the existing local `.env`, server-side.
3. Predeclare **Fixed scheduled snapshots** before pressing **Start Session**. The default is **500**, at most **1,000** HTTP attempts, roughly **42 active hours**. This target is not a significance guarantee.
4. **Stop Session** stops new inference and new entries, then collects through the final original deadline plus an **8-second buffer**. Keep the launcher running during this drain. Existing open paper trades retain their scheduled exits.
5. **Resume Session** continues the same immutable campaign and remaining target after another 60-second warm-up. Paused intervals have no scheduled observations. Failed/invalid/late slots already scheduled remain counted. **Start a new campaign** explicitly creates another separate comparison.

Opening the app or a saved campaign does not call Jev. Restarting an interrupted application records recovery and requires another explicit Start/Resume. A forced shutdown can leave unknown endpoints, response costs or paper exposure; these are retained. **Collect to resolve** runs public collection for a bounded 308 seconds without inference. No private exchange key, exchange order endpoint or funded account is used.

Each explicit session segment has a first cutoff after 60 seconds, then exact 300-second spacing. A resumed segment cannot overlap the previous label. Cutoffs processed more than one second late become invalid scheduled slots. Requests not dispatched within the original three-second eligibility window are recorded as missed rather than sent later. The cutoff is frozen before applying a later packet, including later gap/coverage information. The deadline is always `snapshot_unix_ms + 300000`, never response time plus five minutes.

## What the model receives

Both requests use `POST https://api.typesafe.ai/v1/systemone`, top-level `model`, canonical JSON-text `state`, and the exact complete two-question map in [the frozen specification](experiment-controlled-300s.v1.json). The requested model is **jev-1.13.0**. A different or missing resolved model on a successful response stops the comparison; its original response and usage remain recorded.

| Arm | State |
| --- | --- |
| A | Existing compact field set: bid/ask/mid, top-5 book and notional depth, spread, trailing midpoint returns, 30-second volume and raw side-code tally, volatility, RSI/MACD, completed-candle close returns. Explicit missing-data status and the depth scope accompany these fields. |
| B | Exactly A plus `candles_1m`: 250 consecutive, fully closed, received one-minute OHLCV/count rows, oldest first. |

The two payloads are constructed once, independently hashed, and dispatched concurrently. No later refresh of one arm is permitted. Cutoff and candle/quote provenance are exported. The **direction question controls the paper direction** with fixed sizing and no confidence gate. The **return-range question is shadow-only**, including its validation: an invalid/missing range answer does not block a valid direction trade. No learned memory, previous model outputs, outcomes or current paper P&L enter either state.

The additional flow windows, top-20 book history, and perpetual context are collected but excluded from both arms. Any later feature ablation requires an explicit, separately versioned experiment.

## Exact feature definitions and freshness

| Feature | Definition and handling |
| --- | --- |
| Units | USD/BTC prices, BTC quantities, Unix UTC timestamps and monotonic seconds. `1 bp = 0.01%`. Returns are `10000*(end/start-1)`. Decimal-price arithmetic preserves the declared bin boundaries. |
| Candles | Columns: open time, inclusive close time, open/high/low/close USD, BTC volume, trade count. Exactly 250 adjacent 60,000 ms bars. `close+1 <= receipt UTC` and receipt at/before cutoff. An unfinished receipt is never promoted merely because time passes. REST `candleSnapshot` bootstraps/repairs; the public `candle` subscription maintains the cache. Later revisions retain separate receipt provenance and cannot alter a frozen request. Latest close age must be ≤75 seconds. |
| RSI/MACD | Existing RSI(14), Wilder smoothing/SMA seed, flat series=50. MACD(12,26,9), SMA-seeded EMA, including signal, histogram, prior values and crossover. Recomputed over the same 250 closes for both arms. |
| Compact midpoint history | As-of received fast-book midpoint returns over 1/5/10/30/60 seconds; each anchor at/before the target with ≤3-second age. Volatility is population SD of adjacent 1-second midpoint returns over 30/60 seconds, at least 95% covered. |
| Momentum control | Original sign of the **five-minute completed-candle close return**, `10000*(last_close/close_five_bars_earlier-1)`. Positive→UP, negative→DOWN, exactly zero→cash. It is not a current-midpoint five-minute return. |
| Trades | Receipt windows 15/60/300 seconds; exchange event also inside the corresponding trailing UTC window. Count, total notional=`sum(px*size)`, VWAP=`sum(px*size)/sum(size)`. VWAP is null for zero quantity. Complete observed subscription coverage with no trades yields zero count/notional; incomplete coverage yields null aggregates with coverage and separately retained observed partial count. Compact 30-second volume follows the same received-data policy. |
| Trade identity/bootstrap | Dedupe `(block time, coin, tid)`, not price/size or `tid` alone. The entire first trade frame of every connection epoch is conservatively discarded and deduped as bootstrap. Public `WsTrade[]` does not document an `isSnapshot` flag, unlike certain user streams. A recent timestamp is not treated as proof that a reconnect frame is new flow. |
| Trade side | **Unverified.** Raw codes and raw B-minus-A quantity tally remain explicitly labelled. Taker-buy/sell quantities and signed imbalance remain null. In particular, absent/zero volume never becomes a fabricated balanced signed-flow value. No new aggressor mapping is enabled. |
| Book depth | Two public unaggregated subscriptions: existing fast/top-5 for compact features/primary labels; slow/top-20 for the excluded history group. No `nSigFigs` or `mantissa` aggregation. Depth=`sum(price*size)` over exactly 5 or 20 levels per side. Imbalance=`(bidDepth-askDepth)/(bidDepth+askDepth)`. Insufficient level count is explicit, never presented as full-book depth. |
| Book history | Retains 60 seconds plus an as-of predecessor. Piecewise-constant, **receipt-time-weighted** mean imbalance and end-minus-start change over 15/60 seconds. Hold intervals are capped at 3 seconds for fast or 15 seconds for slow. Incomplete windows return null with covered fraction. No hidden-order/cancellation inference. Current hypothetical buy/sell VWAP walks published depth for quantity=`1000/current_mid`; insufficient depth is explicit. |
| Perpetual context | Received BTC `activeAssetCtx`: OI in BTC, funding fraction/hour, mark/oracle USD/BTC. Five/fifteen-minute OI change=`100*(OI_now/OI_anchor-1)`, only after actual continuous history with ≤60-second gaps and an eligible anchor. Zero anchor, missing history or stale context yields null. Basis=`10000*(mark/oracle-1)`, which is not the exchange premium-index formula. |

Raw WebSocket text and HTTP payload text, exchange timestamps, UTC/monotonic receipt clocks, source/connection epochs, dedupe keys and processing sequence are retained in append-only inputs. Optional context has no invented exchange timestamp when the message does not supply one. Coverage means observed local subscription coverage; it is not proof of perfect venue delivery.

## Outcomes, execution and cost accounting

Primary label: the latest **accepted fast-book quote already received by the original monotonic deadline**, receipt age **≤1 second**, exchange lag ≤3 seconds with the original ≤2-second forward clock allowance. No eligible quote means **unknown**. The first fresh fast quote after the deadline and within the 8-second buffer is a separate sensitivity outcome with its delay. It never changes the primary label.

| Range | Endpoint return in basis points |
| --- | --- |
| DOWN_LARGE | `r < -30` |
| DOWN_MEDIUM | `-30 <= r < -15` |
| DOWN_SMALL | `-15 <= r < -5` |
| SIDEWAYS | `-5 <= r <= 5` |
| UP_SMALL | `5 < r <= 15` |
| UP_MEDIUM | `15 < r <= 30` |
| UP_LARGE | `r > 30` |

**SIDEWAYS is a small realized move, not uncertainty.** Exact unchanged midpoints are separately labelled FLAT; binary accuracy uses an explicitly shown nonflat denominator while all scheduled observations remain counted. The range score includes flats. No arbitrary payoffs are assigned to open-ended tail bins.

Every system intends **$1,000 at 1×**. BTC size is floored to five decimals at the snapshot midpoint. Entry requires a new accepted quote **at or after readiness +250 ms**, with receipt age ≤2 seconds and real sufficient published depth. It expires at readiness +2 seconds. A model response older than three seconds remains a forecast but is ineligible for entry. Exit is scheduled at **original cutoff +300 seconds +250 ms** and uses actual available accepted quotes. Worsening prices are execution losses, not exclusions. A prior unresolved position prevents overlapping exposure in that system/scenario.

Two alternative timing scenarios are reported:

- **Common:** all systems wait for the later of two valid, timely model responses, then apply the same delay/quote rules. This isolates signal differences.
- **Operational:** each model uses its own receipt time; deterministic controls use actual frozen-state processing readiness. Cash, always-UP, always-DOWN and frozen momentum use identical scheduled cohorts. No-entry failures retain zero exposure and API charges; pending/missing market outcomes are not fabricated.

The frozen simulated taker fee is **4.5 bp per side**, inherited from the previous protocol and labelled as an assumption, with source/version retained. It is not verified account pricing. **1 bp adverse slippage per side** and spread/depth are embedded in fills, not deducted again. Hourly funding uses signed BTC size × received pre-hour oracle × historical hourly rate. Public settlement timestamps may be milliseconds past the hour; the raw timestamp is preserved and the rate is indexed by its UTC hour. Oracle age must be ≤60 seconds. Missing funding rate/oracle leaves fully net paper P&L unknown.

API usage is charged **once globally per request**, including invalid/late/no-trade calls and the shadow question; each arm owns its own request expense. The two timing scenarios reference that same expense independently and are never summed. Configured token prices remain frozen estimates; absent usage stays unknown. DEMO displays hypothetical token expense and incurs zero provider charges.

Reports include class recalls, balanced/nonflat accuracy, flats, mean signed midpoint bp, seven-class Brier (sum over classes) and natural-log loss (probability floor `1e-15`), paired net paper contrasts, execution attributions, API costs, win/loss sizes, latency and missing/late/stale fractions. Proper scores normalize accepted rounded probabilities while preserving the original distribution and sum.

Historical range base rates are frozen before campaign creation from **prior LIVE development data only**, using chronological 300-second thinning and newly rechecked one-second endpoint eligibility. Laplace add-one smoothing is fixed. No eligible development observations means unavailable. Older processing timestamps proxy receipt time because those protocols did not record the new raw clocks/epochs; that limitation is retained. Diagnostic/evaluation outcomes never fit this control.

Uncertainty uses paired UTC-day and explicit-session-segment block bootstrap, seed 913 and 2,000 resamples, only with at least five observed blocks. Otherwise the GUI reports insufficient coverage. Intervals are descriptive: nonoverlapping labels need not be independent. No calibration, payoff fitting, threshold tuning, model training or fine-tuning is implemented.

## Implementation and verification

- New modules: `diagnostic.py`, `diagnostic_market.py`, `diagnostic_core.py`, `diagnostic_stats.py`, `diagnostic_runtime.py`, `diagnostic_ui.py` under `jevpaper/`.
- Integration: `engine.py`, `journal.py`, `replay.py`, `experiment_ui.py`, and `app.py`. Existing strategy/configuration/simulator files are unchanged. Exports contain raw inputs, derived ledger, frozen implementation, complete diagnostic JSON and CSVs.
- Local tests: `tests/test_diagnostic.py` and `tests/test_diagnostic_runtime.py`; the complete suite also checks all historical protocols. Tests use mocks/synthetic feeds; no API allowance is consumed.

No live provider diagnostic was run as part of implementation. This change establishes a measurable experiment, not evidence of predictive edge or profitability.

## Documentation checked on 2026-09-17

The [TypeSafe API](https://docs.typesafe.ai/api), [Choice](https://docs.typesafe.ai/primitives/choice), [State](https://docs.typesafe.ai/concepts/state), [Models](https://docs.typesafe.ai/models), and [parallel-questions cookbook](https://docs.typesafe.ai/cookbooks/parallel_questions) were checked. The model reference confirms the pinned identifier and lists $0.042 per million input tokens, with free output tokens. Prices in reports remain frozen estimates.

Hyperliquid's [subscriptions](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions), [information endpoint](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint), [perpetual context](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals), [funding](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding) and [fees](https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees) were checked. Aggressor B/A mapping and reliable public-trade bootstrap flags remain unverified; conservative handling is explicit above.
