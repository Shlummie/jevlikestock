# Jev Paper Lab

A local research dashboard that tests whether [TypeSafe](https://typesafe.ai)'s Jev forecasting model can make useful short-horizon decisions on the Hyperliquid BTC perpetual, using **paper trades only**. It records public market data, asks Jev structured questions through the TypeSafe API, simulates fills with fees, spread, slippage, order delay and funding, and charges the real API expense against each paper account.

There is no wallet, no exchange credential, no order signing and no live-trading mode. Nothing is ever sent to an exchange.

Built with Python, Streamlit, Plotly and SQLite. CPU only.

## Requirements

- Python 3.10 or newer
- A TypeSafe API key (only for LIVE runs; the demo fixture needs none)
- Internet access to the public Hyperliquid API (live modes) or Binance public data archives (historical modes)

The included launcher (`launch.cmd`) is for Windows. The Python code itself is not Windows-specific, but other platforms have not been tested.

## Install and run

Windows:

```powershell
.\launch.cmd
```

The launcher creates a project-local `.venv`, installs `requirements.txt` on first run and opens the dashboard at <http://127.0.0.1:8501>. Running it again opens the existing dashboard.

Manual setup (any platform):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m jevpaper.launch
```

The server binds only to `127.0.0.1`.

## Configuration

- **API key:** set `TYPESAFE_API_KEY` in the environment, or copy `.env.example` to `.env` and fill it in. The dashboard never asks for the key and never stores it in the ledger or exports.
- **`config.json`:** port, database path, starting equity, target notional, fee and slippage assumptions, request caps, request timeout and provider pricing. Prices are estimates; check the provider's current pricing before relying on cost numbers.

## Experiment modes

Opening the dashboard only starts a free public-data preview. Every billable mode needs an explicit **Start** button press, and each mode has request and estimated-dollar caps. **DEMO FIXTURE** runs every mode on synthetic data with mocked model answers and zero API cost.

| Mode | What it does | Details |
|---|---|---|
| Jev rules (default) | Three Jev-dependent rule sets (selective entry, selective entry with signal exits, overreaction reversal) at 1, 3 and 5 minute horizons, nine paper accounts plus cash, one 10-minute run. Each request includes the last 250 completed 1-minute candles. | [What Jev receives](docs/JEV_DECISION_INPUT.md), [spec](docs/experiment-jev-candles.v1.json) |
| 10-minute confidence & leverage | 24 variants: 1/3/5-minute horizons, all forecasts vs. confidence at least 0.80, fixed 1x/5x/10x vs. confidence-based size, with isolated margin and simulated liquidation. | [Protocol](docs/EXPERIMENT_CONFIDENCE_LEVERAGE.md), [spec](docs/experiment-confidence-leverage.v1.json) |
| Controlled 5-minute diagnostic | A/B comparison of a compact market state versus the same state plus 250 closed candles, with a pinned model version. | [Protocol](docs/CONTROLLED_300S_DIAGNOSTIC.md), [spec](docs/experiment-controlled-300s.v1.json) |
| Historical August to September | Candle-only test on archived Binance BTCUSDT data: August examples as context, a frozen September evaluation. | [Guide](docs/HISTORICAL_AUGUST_SEPTEMBER.md) |
| One-hour learned model | Ridge regression on price/volume indicators, with and without Jev probabilities as features; trained on July to August, rules selected on September, evaluated on October to November. | [Guide](docs/ONE_HOUR_LEARNED_MODEL.md) |
| Legacy sessions | Earlier per-second protocols at 1 to 60 second horizons (cost-aware and direction-only), kept so old sessions replay exactly. | [Methodology](docs/METHODOLOGY.md) |

Earlier protocol specifications ([four rules](docs/experiment-four-rules.v1.json), [Jev rules without full candles](docs/experiment-jev-rules.v1.json)) are kept so saved runs replay under their original rules.

## Controls

- **Start**: begins a run in the selected mode, after a 60-second warm-up for live modes.
- **Pause New Entries / Resume Entries**: entries stop, existing exits continue. API calls made while paused are still billed.
- **Flatten All Paper Positions**: pauses entries and closes every paper position with the normal delay and depth rules.
- **Stop and Save**: stops new calls and entries and attempts delayed exits. Missing liquidity leaves visible, saved unresolved exposure.
- **Saved runs & export**: download archives (inputs, model responses, ledger, implementation sources, CSV summaries) and verify offline replay.

Closing the browser tab does not stop the engine. Use Stop and Save, then close the launcher.

## Data and replay

All local state lives in `data/` (gitignored): the append-only ledger `data/jevpaper.sqlite3`, exports in `data/exports/`, and separate stores for the historical and one-hour studies. Balances carry forward between runs of the same mode and feed; losses are never reset automatically.

```bash
python -m pytest -q
python -m jevpaper.replay --database data/jevpaper.sqlite3
python -m jevpaper.replay --archive exported-results.zip
```

Replay uses the recorded data and original model answers; it makes no API calls. The tests use mocks and synthetic feeds and never call the TypeSafe API.

## Limitations

- Fills are simulated from public L2 snapshots with an assumed fee, slippage and delay. They are not exchange fills.
- Settlement oracle values, funding and margin effects are estimates; unknown values are flagged rather than filled in.
- Model aliases can change behind a fixed name; pinned protocols halt on a different returned model.
- Samples are small. **No profitability claim is made**, and nothing here is financial advice.
- This project is unofficial and not affiliated with TypeSafe, Hyperliquid or Binance.

## License

MIT. See [LICENSE](LICENSE).
