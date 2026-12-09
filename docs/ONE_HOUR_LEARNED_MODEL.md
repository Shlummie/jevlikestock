# One-hour learned model

Select **One-hour learned model** in the existing dashboard. **Prepare one-hour experiment** downloads or verifies the five Binance BTCUSDT perpetual monthly archives, freezes all requests and implementation sources, and makes no model calls. **Start one-hour experiment** explicitly starts the complete pipeline. Use **Stop and save one-hour experiment** to drain in-flight requests; **Resume** continues only unattempted cases. Opening the dashboard or restarting the application never resumes inference.

Use **DEMO FIXTURE** for synthetic provider answers on the same pipeline with zero API expense. Fixture scores are never evidence about Jev. The LIVE study is restricted to these dates and counts:

| Stage | UTC period | Hourly requests |
| --- | --- | ---: |
| Training | July–August 2025 | 1,482 |
| Development | September 2025 | 719 |
| Frozen test | October–November 2025 | 1,464 |
| Total | July–November 2025 | 3,665 |

The first cutoff is July 1 at 05:00 UTC, after 250 completed one-minute candles are available. Training and development each omit their final hourly cutoff, leaving a full hour between the last label endpoint and the next split. October has 744 test opportunities and November has 720. The last label ends at December 1, 00:00 UTC. Cases are never replaced based on answers or outcomes.

## Inputs and models

Each case predicts the return from the candle close immediately before its hourly cutoff to the close exactly one hour later. All 250 input candles are earlier than the cutoff. OHLC values are normalized to a last close of 100; volume is divided by its mean within that past window. Jev receives those candles and the existing eleven causal indicators, without dates, absolute prices, examples, previous answers, or outcomes. One request asks direction and seven return ranges together, using pinned `jev-1.13.0`.

The return ranges in basis points are `r < -50`, `-50 <= r < -25`, `-25 <= r < -10`, `-10 <= r <= 10`, `10 < r <= 25`, `25 < r <= 50`, and `r > 50`. Exact-zero realized returns are flat for forecast scoring. The directional question has two choices and declares UP as its probability tie break.

Model A is NumPy ridge regression on the eleven indicators. Model B adds Jev's probability of UP and its seven range probabilities. Jev's weights stay unchanged; the surrounding models are trained, following TypeSafe's [downstream model approach](https://docs.typesafe.ai/models) and [feature-discovery cookbook](https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery).

Both models use the same valid training rows. Median imputation, means, population standard deviations, and regression coefficients are fitted only on July–August. Entirely missing columns use zero; constant columns use scale one. The intercept is not penalized. SVD solves each ridge problem at regularization strengths 1, 10, 100 and 1,000. Every preprocessing value and coefficient is saved numerically as JSON in the artifact ledger and audit export; there are no pickled models or heavyweight ML dependencies.

September evaluates strict absolute-return entry thresholds of 11, 16, 21, 31 and 51 bp plus always holding cash. Each model independently selects the largest September return after an assumed 11 bp round-trip cost and its applicable API expense. Ties within $1e-9 favor fewer trades, then stronger regularization, then the higher threshold (cash first). Training coefficients are never refitted on September. At least 95% of scheduled responses must be valid in both training and development to advance.

Selected models, preprocessing, thresholds, candidate comparisons and hashes are committed before the first October request. An append-only ledger rejects model replacement after testing starts. October and November scores are revealed together only after all test requests finish. September is development because earlier September results were already examined; provider pretraining exposure cannot be ruled out.

## Costs, stopping and persistence

LIVE targets up to **10 requests per second**, with at most **20 in flight**. A continuous worker pool immediately reuses a slot when its response finishes; it does not wait for a whole batch to finish. Each dispatch reserves its estimated expense together with every outstanding request before sending. The planning estimate uses request UTF-8 byte length plus 10,000 tokens of overhead as a conservative token reserve. Actual usage is charged from the returned token counts at the frozen input price of $0.042 per million tokens and zero output-token price. The approximate $3–$5 expectation is distinct from this conservative reservation. The $10 cap is an application estimate, not a provider billing guarantee.

At 10 requests/second the request-rate lower bound is approximately **6.1 minutes**. A separate rolling one-second token window is capped at **250,000 tokens**, matching the [published model limit](https://docs.typesafe.ai/models), checked September 21, 2026. Each newly dispatched request reserves its estimated tokens; returned input plus output usage replaces that reservation in the window. Expensive inputs or slow responses can reduce the actual pace. Provider limits may change; 6.1 minutes is not a promised completion time. Preparation and local fitting add time.

Requests are attempted once, with no automatic retries. Missing or malformed usage, an unexpected resolved model, uncertain billing after interruption, or an authorization/rate-limit response halts further dispatch and drains all requests already sent. A stopped run keeps finished responses and drains requests already in flight. Restart requires explicit Resume. A request started without a durable response is retained as interrupted, never repeated; unknown LIVE expense finalizes that study as halted. Version 2 changes dispatch only: dates, requests, statistical model, selection and scoring rules are unchanged. Earlier preparations remain frozen and require a new preparation for the faster scheduler.

Shared OS-backed locking prevents this pipeline and the previous experiments from executing simultaneously. The new state lives only in `data/hybrid/`: verified archives, `hybrid.sqlite3`, and per-study frozen files. Previous protocols, ledgers and study exports retain their existing locations and replay behavior. New implementation hashes intentionally require re-preparation if code changes before Start/Resume.

## Reading results

Each nonzero decision holds fixed $1,000 exposure for one hour, closes, and can open a new position next hour. There is no compounding or position netting. Controls are cash and the sign of the preceding hour's close return. Gross candle-close arithmetic, separate 11/20 bp round-trip assumptions, trades, coverage, drawdown and monthly results are reported for A, B and both controls.

All test-stage Jev expense is charged once to B, including invalid answers and predictions that result in cash. Invalid test answers make B hold cash; A and momentum retain their scheduled decisions. Training/development research expense appears separately, with additional B totals after including those costs. Forecast MAE, RMSE, directional accuracy and recall use the same valid cohort for A and B. Exact flat outcomes are disclosed and excluded from the directional denominator.

Paired B-minus-A, B-minus-momentum and B-minus-cash differences include every scheduled test opportunity and use 5,000 whole-UTC-day bootstrap samples with seed 20260921. These are descriptive percentile intervals; dependence may extend across days. A test month below 95% valid coverage makes the result inconclusive. Jev adds evidence of value only when B-minus-A has a positive lower 95% bound. A cost scenario is called promising only when that evidence is present, B is positive in both months, and pooled B beats cash and momentum. Both cost scenarios are shown, with 11 bp the predeclared primary scenario.

This is **candle-close research arithmetic, not executable profit**. Historical spreads, order-book fills and funding are not reconstructed.

## Audit and verification

**Build one-hour export** makes a ZIP with the protocol and archive checksum manifest in `metadata.json`, normalized frozen requests in `plan.json.gz`, source candles, implementation sources and dependency version, original raw responses and usage in `requests.jsonl`, lifecycle and budget events, fitted candidates, frozen selected models and September comparisons, and completed per-case results and reports. Before completion, score/report files are excluded from exports. Frozen file hashes and numerical-model hashes are checked on load.

Run local checks without provider requests:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The tests exercise exact cutoffs and counts, causal future mutations, held-out independence, ridge solutions, deterministic selection, usage and reservations, invalid answers, stop/resume and interruption, mutual exclusion, score sealing, exports, and the complete mocked dashboard flow.
