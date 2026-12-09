"""Frozen chronological, candle-only historical study; no provider calls here."""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import zipfile
import numpy as np
import httpx
from .config import canonical, digest
from .diagnostic import MODEL, BUCKETS, bucket, endpoint_return
from .indicators import ema, rsi

PROTOCOL = "jev-btc-august-september-reference-v1"
VENUE = "Binance USD-M BTCUSDT perpetual"
MINUTE = 60000
HORIZON = 300000
FEATURES = ("return_1m_bps", "return_5m_bps", "return_15m_bps", "return_60m_bps",
            "volatility_30m_bps", "volatility_60m_bps", "rsi_14", "macd_line_bps",
            "macd_histogram_bps", "volume_5m_to_60m", "range_5m_bps")


def utc_ms(value):
    return int(datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class HistoricalConfig:
    development_start: str = "2025-08-01"
    test_start: str = "2025-09-01"
    test_end_exclusive: str = "2025-10-01"
    sample_target: int = 500
    examples: int = 8
    model: str = MODEL
    max_api_usd: float = 2.0
    input_usd_per_million: float = .042
    output_usd_per_million: float = 0.0
    requests_per_second: float = 2.0
    timeout_s: float = 20.0

    def __post_init__(self):
        a, b, c = (utc_ms(x) for x in (self.development_start, self.test_start, self.test_end_exclusive))
        if not a + 255 * MINUTE < b < c:
            raise ValueError("Development must precede a nonempty held-out interval")
        if self.model != MODEL or self.examples != 8:
            raise ValueError("Model/example changes require a separately versioned protocol")
        if isinstance(self.sample_target, bool) or not isinstance(self.sample_target, int) or not 1 <= self.sample_target <= 10000:
            raise ValueError("Predeclare 1–10000 test cases")
        if not all(math.isfinite(v) and v > 0 for v in (self.max_api_usd, self.requests_per_second, self.timeout_s)):
            raise ValueError("Cost, rate and timeout limits must be positive")
        if self.requests_per_second > 2 or self.timeout_s > 60:
            raise ValueError("Historical runner is capped at two requests/second and 60-second timeout")
        if self.input_usd_per_million != .042 or self.output_usd_per_million != 0:
            raise ValueError("Pricing is frozen to the checked model reference; version changes explicitly")


def questions():
    return {
        "direction_300s": {
            "type": "choice",
            "instructions": "Forecast whether the BTC perpetual last-trade price at the close five minutes after the cutoff will be above or below last_close_index=100. Use only the supplied 250 completed one-minute candles, causal indicators and, if supplied, earlier development examples. Every candle in current_history ends at or before cutoff_minute=0. Calendar dates and absolute prices are withheld. Development examples are separate earlier episodes with known five-minute outcomes, not future candles of the current episode. This is a price forecast before costs. Choose the more probable direction; choose UP on an exact probability tie. Express uncertainty through the probabilities.",
            "criteria": {"DOWN": "The last-trade close five minutes later is below the cutoff close.",
                         "UP": "The last-trade close five minutes later is above the cutoff close; declared tie-break."}},
        "return_bucket_300s": {
            "type": "choice",
            "instructions": "Forecast the endpoint last-trade close return five minutes after cutoff_minute=0: r=10000*(future_close_index/last_close_index-1) basis points, where last_close_index=100. Use only completed current_history and causal indicators; any development_examples are separate earlier episodes. Forecast the endpoint, not an intraperiod extreme. Prices are rebased; dates are withheld. These probabilities describe price outcomes before costs. SIDEWAYS is a small realized move, not uncertainty; express uncertainty across all ranges.",
            "criteria": dict(zip(BUCKETS, ("r < -30 bp", "-30 <= r < -15 bp", "-15 <= r < -5 bp",
                                          "-5 <= r <= 5 bp", "5 < r <= 15 bp", "15 < r <= 30 bp", "r > 30 bp")))}}


def archive_url(period, frequency="monthly"):
    # Only public market-data archives. No account API or user-supplied URLs.
    datetime.strptime(period, "%Y-%m" if frequency == "monthly" else "%Y-%m-%d")
    if frequency not in ("monthly", "daily"):
        raise ValueError("Invalid archive frequency")
    return f"https://data.binance.vision/data/futures/um/{frequency}/klines/BTCUSDT/1m/BTCUSDT-1m-{period}.zip"


def ensure_archive(folder, period, frequency="monthly"):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    url = archive_url(period, frequency)
    path = folder / url.rsplit("/", 1)[1]
    checksum_path = Path(str(path) + ".CHECKSUM")
    if not path.exists() or not checksum_path.exists():
        with httpx.Client(timeout=40, follow_redirects=True) as client:
            response = client.get(url + ".CHECKSUM"); response.raise_for_status()
            checksum_text = response.text
            expected = checksum_text.split()[0]
            response = client.get(url); response.raise_for_status()
            content = response.content
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError("Public archive checksum mismatch")
        if path.exists() and path.read_bytes() != content:
            raise ValueError("Existing archive changed; create a new dataset explicitly")
        path.write_bytes(content)
        checksum_path.write_text(checksum_text, encoding="utf-8")
    expected = checksum_path.read_text(encoding="utf-8").split()[0]
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Cached archive checksum mismatch")
    return path, {"url": url, "sha256": actual, "checksum_url": url + ".CHECKSUM", "bytes": path.stat().st_size}


def parse_archive(path):
    rows = []
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if len(members) != 1 or not members[0].filename.endswith(".csv") or members[0].file_size > 100_000_000:
            raise ValueError("Unexpected archive contents")
        # Read in memory, never extract archive-controlled paths.
        with archive.open(members[0]) as raw:
            for line, cells in enumerate(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig"))):
                if line == 0 and cells and cells[0] == "open_time":
                    continue
                if len(cells) != 12:
                    raise ValueError("Invalid Binance USD-M kline columns")
                t, end, count = int(cells[0]), int(cells[6]), int(cells[8])
                values = [float(cells[i]) for i in (1, 2, 3, 4, 5)]
                o, h, lo, close, volume = values
                if (t % MINUTE or end != t + MINUTE - 1 or count < 0 or
                    not all(math.isfinite(v) for v in values) or lo <= 0 or
                    not lo <= min(o, close) <= max(o, close) <= h or volume < 0):
                    raise ValueError("Malformed historical minute candle")
                rows.append([t, end, o, h, lo, close, volume, count])
    return rows


def validate_rows(rows):
    if not rows:
        raise ValueError("No historical rows")
    for a, b in zip(rows, rows[1:]):
        if b[0] - a[0] != MINUTE:
            raise ValueError("Historical candles have a gap, duplicate or out-of-order row; no interpolation")


def fetch_dataset(cfg, folder):
    start = datetime.fromisoformat(cfg.development_start)
    end = datetime.fromisoformat(cfg.test_end_exclusive)
    periods = []
    cursor = start
    while cursor < end:
        next_month = cursor.replace(year=cursor.year + 1, month=1, day=1) if cursor.month == 12 else cursor.replace(month=cursor.month + 1, day=1)
        if cursor.day == 1 and next_month <= end:
            periods.append((cursor.strftime("%Y-%m"), "monthly")); cursor = next_month
        else:
            from datetime import timedelta
            periods.append((cursor.strftime("%Y-%m-%d"), "daily")); cursor += timedelta(days=1)
    bars, manifest = [], []
    for period, frequency in periods:
        path, receipt = ensure_archive(folder, period, frequency)
        bars.extend(parse_archive(path)); manifest.append(receipt)
    bars = [r for r in bars if utc_ms(cfg.development_start) <= r[0] < utc_ms(cfg.test_end_exclusive)]
    validate_rows(bars)
    if bars[0][0] != utc_ms(cfg.development_start) or bars[-1][1] + 1 != utc_ms(cfg.test_end_exclusive):
        raise ValueError("Archives do not cover the declared dates exactly")
    return bars, manifest


def window(rows, cutoff):
    index = (cutoff - rows[0][0]) // MINUTE
    if index < 250 or index > len(rows) or cutoff % MINUTE:
        raise ValueError("Need exactly 250 earlier completed candles")
    result = rows[index - 250:index]
    if result[-1][1] + 1 != cutoff or result[0][0] != cutoff - 250 * MINUTE:
        raise ValueError("Causal history does not end at cutoff")
    return result


def features(history):
    closes = [r[5] for r in history]
    last = closes[-1]
    fast, slow = ema(closes, 12), ema(closes, 26)
    lines = [a - b for a, b in zip(fast, slow) if a is not None and b is not None]
    signal = ema(lines, 9)
    returns = [10000 * (b / a - 1) for a, b in zip(closes, closes[1:])]
    volume60 = sum(r[6] for r in history[-60:])
    return {**{f"return_{n}m_bps": endpoint_return(closes[-1 - n], last) for n in (1, 5, 15, 60)},
            "volatility_30m_bps": float(np.std(returns[-30:])), "volatility_60m_bps": float(np.std(returns[-60:])),
            "rsi_14": rsi(closes, 14), "macd_line_bps": lines[-1] / last * 10000,
            "macd_histogram_bps": (lines[-1] - signal[-1]) / last * 10000,
            "volume_5m_to_60m": (sum(r[6] for r in history[-5:]) / 5) / (volume60 / 60) if volume60 else None,
            "range_5m_bps": (max(r[3] for r in history[-5:]) - min(r[4] for r in history[-5:])) / last * 10000}


def outcome(rows, cutoff):
    index = (cutoff - rows[0][0]) // MINUTE
    if index < 1 or index + 5 > len(rows):
        raise ValueError("Endpoint outside archived coverage")
    start, end = rows[index - 1][5], rows[index + 4][5]
    r = endpoint_return(start, end)
    return {"return_bps": r, "bucket": bucket(r), "direction": "UP" if r > 0 else "DOWN" if r < 0 else "FLAT",
            "cutoff_close": start, "endpoint_close": end, "endpoint_unix_ms": cutoff + HORIZON}


def fit_development(rows, cfg):
    split = utc_ms(cfg.test_start)
    # Restrict the fitting function's data boundary before computing anything.
    development = [r for r in rows if r[1] < split]
    validate_rows(development)
    first = ((development[0][0] + 250 * MINUTE + HORIZON - 1) // HORIZON) * HORIZON
    examples = []
    # A full five-minute purge precedes the test boundary.
    for cutoff in range(first, split - 2 * HORIZON + 1, HORIZON):
        f = features(window(development, cutoff))
        if any(f[k] is None for k in FEATURES):
            continue
        examples.append({"cutoff_unix_ms": cutoff, "features": f, "outcome": outcome(development, cutoff)})
    if len(examples) < cfg.examples:
        raise ValueError("Insufficient earlier development examples")
    matrix = np.array([[e["features"][k] for k in FEATURES] for e in examples], dtype=float)
    means, scales = matrix.mean(axis=0), matrix.std(axis=0)
    scales[scales < 1e-12] = 1.0
    counts = {b: sum(e["outcome"]["bucket"] == b for e in examples) for b in BUCKETS}
    frozen = {"examples": examples, "feature_order": list(FEATURES), "means": means.tolist(), "scales": scales.tolist(),
              "counts": counts, "base_probabilities": {b: (counts[b] + 1) / (len(examples) + 7) for b in BUCKETS},
              "development_end_exclusive": split, "purge_ms": HORIZON, "training": "In-context reference retrieval only; Jev weights unchanged"}
    frozen["hash"] = digest(frozen)
    return frozen


def current_state(history, f):
    last = history[-1][5]
    mean_volume = sum(r[6] for r in history) / 250
    return {"instrument": VENUE, "study": "Historical candle-close forecast; no live quotes or simulated execution",
            "cutoff_minute": 0, "forecast_deadline_minute": 5, "last_close_index": 100,
            "price_definition": "All OHLC are 100*price/cutoff_close; calendar times and absolute prices are withheld",
            "volume_definition": "Candle BTC volume / mean BTC volume in the same past 250 bars; null when mean is zero",
            "current_history": {"interval": "1m", "closed_only": True, "count": 250, "order": "oldest_first",
                "columns": ["close_minute_relative_to_cutoff", "open_index", "high_index", "low_index", "close_index", "relative_volume", "trade_count"],
                "rows": [[i - 249, *[round(100 * r[j] / last, 8) for j in (2, 3, 4, 5)],
                          round(r[6] / mean_volume, 8) if mean_volume else None, r[7]] for i, r in enumerate(history)]},
            "causal_features": {k: round(v, 8) if v is not None else None for k, v in f.items()},
            "unavailable": ["historical receipt clocks", "bid/ask quotes", "order-book depth", "funding", "real fills"]}


def select_examples(f, frozen, count=8):
    if any(f[k] is None for k in FEATURES):
        raise ValueError("Missing retrieval feature; do not substitute zero")
    matrix = np.array([[e["features"][k] for k in FEATURES] for e in frozen["examples"]], dtype=float)
    vector = np.array([f[k] for k in FEATURES], dtype=float)
    distances = np.mean(((matrix - vector) / np.array(frozen["scales"])) ** 2, axis=1)
    # Stable earliest-first tie-break. Outcome labels play no role in selection.
    ids = np.argsort(distances, kind="stable")[:count]
    return [frozen["examples"][int(i)] for i in ids]


def build_plan(rows, cfg, frozen):
    start, end = utc_ms(cfg.test_start), utc_ms(cfg.test_end_exclusive)
    candidates = list(range(start, end - HORIZON + 1, HORIZON))
    if cfg.sample_target > len(candidates):
        raise ValueError("Sample target exceeds nonoverlapping test cutoffs")
    # Equally spaced indices span the WHOLE test interval; never select by outcome.
    indices = [0] if cfg.sample_target == 1 else [i * (len(candidates) - 1) // (cfg.sample_target - 1) for i in range(cfg.sample_target)]
    plan = []
    for number, idx in enumerate(indices, 1):
        cutoff = candidates[idx]
        h = window(rows, cutoff); f = features(h)
        missing = any(f[k] is None for k in FEATURES)
        examples = [] if missing else select_examples(f, frozen, cfg.examples)
        state = current_state(h, f)
        b = {**state, "development_examples": [{"causal_features": e["features"],
             "next_5m_return_bps": e["outcome"]["return_bps"], "next_5m_direction": e["outcome"]["direction"],
             "next_5m_range": e["outcome"]["bucket"]} for e in examples],
             "example_policy": "Eight nearest earlier-development episodes by fixed standardized feature distance; not selected by outcome"}
        probabilities = ({k: (1 + sum(e["outcome"]["bucket"] == k for e in examples)) / (len(examples) + 7) for k in BUCKETS}
                         if examples else None)
        signs = [1 if e["outcome"]["direction"] == "UP" else -1 if e["outcome"]["direction"] == "DOWN" else 0 for e in examples]
        requests = {} if missing else {arm: {"model": cfg.model, "state": canonical(s), "questions": questions()} for arm, s in (("A", state), ("B", b))}
        plan.append({"number": number, "cutoff_unix_ms": cutoff, "day": datetime.fromtimestamp(cutoff / 1000, timezone.utc).date().isoformat(),
                     "history_first_unix_ms": h[0][0], "history_last_close_unix_ms": h[-1][1],
                     "example_cutoffs_unix_ms": [e["cutoff_unix_ms"] for e in examples],
                     "invalid_reason": "Missing volume-ratio retrieval feature" if missing else None,
                     "requests": requests, "request_hashes": {a: digest(p) for a, p in requests.items()},
                     "controls": {"always_UP": 1, "always_DOWN": -1, "momentum": int(np.sign(f["return_5m_bps"])),
                                  "August_neighbours": (1 if sum(signs) >= 0 else -1) if examples else None},
                     "neighbour_probabilities": probabilities})
    return plan


def specification():
    return {"protocol": PROTOCOL, "venue": VENUE, "model": MODEL, "questions": questions(),
            "split": "Earlier development then untouched chronological test; five-minute purge before test. Reference library, scalers, questions and target freeze before model calls.",
            "arms": {"A": "250 completed normalized candles and causal indicators", "B": "Identical A plus eight nearest August feature/outcome examples"},
            "selection": "500 equally spaced cutoffs across the entire held-out interval, on a five-minute UTC grid. No selection by prices, outcomes or results; invalid cases remain in the target.",
            "label": "Last completed one-minute trade close at cutoff vs close at cutoff+5m; exact flats separate. This is not midpoint or executable return.",
            "features": "Close returns 1/5/15/60m in bp; population SD of one-minute returns over 30/60m; RSI14 Wilder and MACD12/26/9 SMA seeds on 250 closes; 5m average volume divided by 60m average (null for zero); 5m high-low range divided by last close in bp.",
            "retrieval": "Eight smallest mean squared standardized feature distances, scales fitted ONLY to development examples; stable chronological tie-break. All eleven features equally weighted. No learned thresholds or September label feedback.",
            "runtime": "Maximum two requests/sec, two concurrent arms per cutoff, one attempt each, no five-minute waits; rate-limit pauses recorded, no automatic retries. Explicit Start/Resume only.",
            "costs": "API token expense separately allocated once per arm. Candle-close $1000 price exposure before costs plus clearly hypothetical 11bp/20bp round-trip cost sensitivities. Dollar displays assume 1 USDT=1 USD; no historical FX conversion. Executable fully-net P&L is unavailable without quotes/fills/funding.",
            "contamination": "Only causal prefixes sent, no current test label, no absolute dates/prices. Cannot certify that historical periods were absent from provider pretraining. Archived final bars do not prove original real-time receipt availability.",
            "sources": {"archives": "https://github.com/binance/binance-public-data", "typesafe": "https://docs.typesafe.ai/api",
                        "state": "https://docs.typesafe.ai/concepts/state", "models": "https://docs.typesafe.ai/models"}}
