# Historical August → September test

This is a new mode in the existing Jev Paper Lab, separate from every live protocol. Its identifier is `jev-btc-august-september-reference-v1`. It uses archived **Binance USD-M BTCUSDT perpetual** candles, not Hyperliquid data. No exchange account or private key is needed.

## The prepared study

- Development: **August 1–31, 2025**.
- Held-out test: **September 1–30, 2025**.
- Exactly **500** preselected test cutoffs spread across the whole month; maximum **1,000** requests. Cutoffs are five minutes apart or farther in market time, but the runner does not wait for historical time to pass.
- **8,877** eligible August feature/outcome examples, excluding the initial 250-minute history warm-up and a five-minute gap before September.
- **87,840** one-minute candles, with the public archive SHA-256 checksums verified. No missing candles are interpolated.
- Pinned model: `jev-1.13.0`. Missing/different successful-response model identity halts the comparison.
- Pace: at most two requests per second, at most two concurrent requests, one attempt per case/arm. The 1,000-request dispatch lower bound is **8 minutes 20 seconds**. Response latency and service limits can extend it. No paid benchmark was run to promise a completion time.
- Payload-based conservative planning estimate: approximately **$1.39**; configured estimated API cap **$2.00**. Actual charges use reported token usage and the frozen $0.042/million input-token estimate. The planning reserve is not a provider billing guarantee.

Preparing a study makes no paid calls; starting paid inference is always an explicit GUI action.

## What “feed August, test September” means here

Jev evaluates the state supplied in each API request. This implementation supplies earlier examples as context; it does **not** train or fine-tune Jev's underlying weights, and it does not assume the service remembers previous requests.

| Arm | Input |
| --- | --- |
| A | Exactly 250 completed one-minute candles preceding the test cutoff, plus fixed causal indicators. |
| B | The identical A state, plus eight similar August feature/outcome examples. |

The full August example library and feature scales are frozen before any test calls. Each September input selects its eight nearest August examples using mean squared standardized feature distance. Features have equal weight. Exact distance ties favor the earlier development example. Selection never uses September outcomes or the outcome of an August candidate. The selected August examples include their next-five-minute outcome because they are earlier reference episodes.

Both arms receive the same direction and seven-range questions. The application, not Jev, computes the held-out scores. No September labels, previous Jev answers, running P&L or score feedback enter a prediction. September's already elapsed candles become available as the historical clock advances; its future candles remain withheld at each cutoff.

The target cutoffs are chosen by equally spaced indices on the full five-minute UTC grid, before inspecting any test return. Failed/invalid cases remain in the fixed target. The run is not extended to replace unfavorable results.

## Inputs and exact labels

Archive columns used: opening timestamp, inclusive closing timestamp, open/high/low/close, BTC volume and trade count. All intervals must be consecutive 60,000 ms bars. A request's final bar closes at `cutoff - 1 ms`; its first opens at `cutoff - 250 minutes`.

Prices are rebased to `100 * price / cutoff_close`. Candle times become relative closing-minute offsets `-249 ... 0`. Volume is divided by the mean volume of the same past 250 bars; zero mean yields null. Absolute dates, absolute price levels and source row indices are omitted from model inputs. Actual timestamps and prices remain in the local audit files.

Fixed feature vector:

- Returns over 1, 5, 15 and 60 minutes: `10000*(latest_close/earlier_close-1)` bp.
- Population standard deviation of consecutive one-minute returns over 30 and 60 minutes, in bp.
- RSI(14), Wilder smoothing with SMA seed; a flat series equals 50.
- MACD(12,26,9), SMA-seeded EMAs; line and histogram divided by latest close and multiplied by 10,000.
- Average volume over the last five bars divided by average volume over the last 60 bars; null when the denominator is zero. A missing retrieval feature invalidates the paired case rather than inventing a value.
- Last-five-bar high minus low, divided by latest close, times 10,000.

The label compares the final completed trade-close before cutoff to the completed trade-close at cutoff plus five minutes:

`r = 10000 * (close_at_cutoff_plus_5m / close_at_cutoff - 1)`.

This is a candle-close label, not a midpoint, first barrier hit, or executable fill. Exact flats are reported separately in the binary task and remain in total sample counts. Seven fixed ranges cover every finite return:

| Range | Return, bp |
| --- | --- |
| DOWN_LARGE | `r < -30` |
| DOWN_MEDIUM | `-30 <= r < -15` |
| DOWN_SMALL | `-15 <= r < -5` |
| SIDEWAYS | `-5 <= r <= 5` |
| UP_SMALL | `5 < r <= 15` |
| UP_MEDIUM | `15 < r <= 30` |
| UP_LARGE | `r > 30` |

SIDEWAYS means a small realized move. Uncertainty belongs in the probabilities. No dollar payoff is assigned to an unbounded range.

## Scoring, controls and limits

Scores remain sealed until all planned requests have been attempted. Stop saves partial progress without revealing held-out scores; Resume sends only never-attempted requests. The fixed questions, sample schedule, reference library and implementation cannot change within a prepared study. Opening or restarting the app never resumes paid inference automatically.

Controls: cash, always-UP, always-DOWN, sign of the prior five-minute close return (zero means cash), and the fixed August nearest-neighbor vote. Seven-class probability controls are the August historical base rate and the eight neighbors, both with fixed add-one smoothing. No test-period observations fit these controls.

Reports contain directional accuracy, class recalls, balanced accuracy, exact flats, signed candle-close returns, seven-class Brier score and natural-log loss. Proper scores use normalized accepted probabilities; log loss floors probabilities at `1e-15`. Invalid shadow answers do not discard valid direction predictions. Primary comparisons use the same valid A/B cohort; full scheduled denominators and missing pairs are retained.

Paired B-minus-A differences have descriptive UTC-day block bootstrap intervals: 2,000 resamples, seed 913, at least five represented days. Fewer days means insufficient coverage. These are dependent market observations, not 500 independent coin flips.

The dollar table is arithmetic for a hypothetical $1,000 price exposure, assuming 1 USDT equals 1 USD. It separately shows fixed **11 bp** and **20 bp** total trading-cost sensitivities. Those are assumptions, not measured historical fees, spread, slippage or funding. **Executable fully net P&L stays unavailable.** Each arm bears its own actual estimated API expense once, including failed/unpaired calls. Alternative cost scenarios are not added together.

Unknown request usage, uncertain billing after interruption, model mismatch, or an exceeded estimated cap halts further paid calls. HTTP attempts are not automatically retried. Original requests, responses and failures remain recorded. No model calls were made to test these paths; local tests mock the provider.

Dates/price masking reduces obvious historical lookup cues but cannot prove that these periods were absent from Jev's pretraining. Final archived candles also do not establish exactly when each original live message was received. Historical results are an offline diagnostic, not proof of a tradable edge on Hyperliquid.

## Use it

1. Open Jev Paper Lab and choose **Historical August → September** in **Experiment**.
2. Select the already prepared **2025-09 · LIVE · 500 cases** study.
3. Press **Start historical test** to authorize its billable calls. Or prepare a **DEMO FIXTURE** study to exercise the workflow with mocked answers.
4. **Stop and save historical test** lets in-flight calls finish. Resume is explicit. Keep the launcher open during a running test.
5. When complete, use **Archive & audit → Build historical export** to download the frozen inputs, source implementation, raw responses, costs and scores.

The optional second preset uses August 2026 and September 1–16, 2026. It is a separate prepared study with separate archive checksums and is not pooled with the 2025 result. Repeated experiments on the same held-out period must be treated as development rather than a fresh confirmation test.

The stopped live comparison remains available under **Controlled 5-minute diagnostic**. Its existing records and exports are preserved.

## Files and verification

New application files: `historical_data.py`, `historical_run.py`, `historical_stats.py`, `historical_ui.py` in `jevpaper/`. Only `app.py` integrates the new mode; existing live reducers, engine, prompts and accounting are unchanged. New tests: `tests/test_historical.py`.

Studies use their own SQLite journal and frozen files beneath `data/historical/studies/`, preserving the live SQLite ledger.

Official references checked: [Binance public archives and checksums](https://github.com/binance/binance-public-data), [Hyperliquid candle retention](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint#candle-snapshot), [TypeSafe API](https://docs.typesafe.ai/api), [state](https://docs.typesafe.ai/concepts/state), [Choice](https://docs.typesafe.ai/primitives/choice), [parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions), [models and token pricing](https://docs.typesafe.ai/models).
