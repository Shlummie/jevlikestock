# What Jev receives for each decision

The engine sends one fresh, self-contained BTC market snapshot with 12 Choice questions every five seconds after warm-up. All nine current strategy accounts share the same request and response. Every request now includes **all 250 completed one-minute OHLCV candles**, about four hours and ten minutes of history, alongside the calculated summaries. The window refreshes after each completed minute.

A full-candle request, measured locally over the 105 snapshots of one ten-minute run, averages about **22,419 UTF-8 state bytes** and **36,230 bytes for the entire compact JSON request**. Every constructed state contains exactly 250 candles that had already closed and been received before its snapshot. Open positions can add more state.

For comparison, the earlier summarized inputs averaged about 3,449 state bytes, 15,114 full-request bytes and **4,657 provider-reported input tokens**. That token count does **not** describe the full-candle requests; their token usage and provider latency are recorded per run.

| Data supplied | Detail |
|---|---|
| Full candle sequence | Exactly 250 completed consecutive 1m candles, oldest first: opening/closing timestamps, open/high/low/close in USD, volume in BTC, trade count. Explicit column names describe each numeric row |
| Current order book | Midpoint, bid, ask, spread; five bids and five asks with price and BTC size; aggregate bid/ask depth and imbalance |
| Recent price movement | Returns over 1, 5, 10, 30 and 60 seconds; returns between completed candle closes over 3 and 5 minutes |
| Volume and volatility | Recent 30-second BTC/USD volume; recent versus previous 30-second volume and ratio; 30/60-second one-second-return volatility and coverage |
| Trade-side information | Raw B-minus-A side-code tally; signed aggressor flow is null when side semantics are unverified, as in the measured run |
| Technical indicators | RSI(14), MACD(12,26,9), prior values, signal/histogram/crossover, source, units and candle age |
| Market conditions for the rules | Previous three completed one-minute candles' high/low; 60-second move and relevant reversal/extreme timing. The retired breakout_direction classification is omitted |
| Existing signal-exit positions | Per-horizon direction, entry price, quantity, target, stop, remaining original deadline, executable closing quote, future closing fee and current net trade value; null when flat |
| Timing and execution assumptions | Snapshot/exchange timestamps, data/clock diagnostics, exact forecast deadlines, 4.5 bps fee and 1 bp adverse slippage per side, 250 ms order delay |

The 12 questions are six target/stop/neither forecasts (long and short at 1, 3 and 5 minutes), three direction forecasts and three exit/hold/no-position choices. [TypeSafe's API reference](https://docs.typesafe.ai/api) documents the state-plus-questions request; its [parallel-questions cookbook](https://docs.typesafe.ai/cookbooks/parallel_questions) describes sharing one state across independent questions.

Both the model's full candle sequence and the local indicators use the same validated completed history. Future or unfinished candles are never promoted into a later request without a fresh receipt. Invalid OHLC ranges, negative/nonfinite volume, missing fields, conflicting duplicates and gaps block calls rather than producing a partial window. The application still does not send raw tick/trade history, chart images, previous requests/answers, news/social information or previous-run performance. It does not train or fine-tune Jev.

In the actual request, `state` is a compact JSON string. Exports contain the exact requests sent, with credentials removed.
