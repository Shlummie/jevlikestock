"""Causal public-feed views for protocol 9; older market reducers are untouched."""
from collections import deque
import copy
import math
import statistics
from .candles import CandleIndicators, COLUMNS
from .config import digest
from .market import parse_book, walk


def finite(value, minimum=None):
    if isinstance(value, bool):
        raise ValueError("Boolean market number")
    x = float(value)
    if not math.isfinite(x) or (minimum is not None and x < minimum):
        raise ValueError("Invalid market number")
    return x


def envelope(message, raw_text, at, wall, mono, epoch, feed):
    """Receipt clocks are captured by the transport, before processing/serialization."""
    channel, data = message.get("channel"), message.get("data")
    rows = data if isinstance(data, list) else [data] if isinstance(data, dict) else []
    stamps, keys = [], []
    for row in rows:
        if not isinstance(row, dict):
            continue
        stamps.append(row.get("time", row.get("T")))
        if channel == "trades" and all(k in row for k in ("time", "coin", "tid")):
            keys.append(f"trade:{row['time']}:{row['coin']}:{row['tid']}")
        elif channel == "candle":
            keys.append(f"candle:{row.get('s')}:{row.get('i')}:{row.get('t')}:{digest(row)}")
        else:
            keys.append(f"{feed}:{channel}:{digest(row)}")
    return {"message": copy.deepcopy(message), "raw_text": raw_text,
            "receipt_at": at, "receipt_wall": wall, "receipt_mono": mono,
            "receipt_unix_ms": round(wall * 1000), "connection_epoch": epoch,
            "feed": feed, "exchange_timestamps_ms": stamps, "dedupe_keys": keys}


class Candles:
    def __init__(self, cfg):
        self.cfg = cfg
        self.versions = {}
        self.last_error = "Waiting for 250 closed and received one-minute candles"

    def ingest(self, rows, receipt):
        if not isinstance(rows, list):
            self.last_error = "Invalid candle frame"
            return False
        accepted = False
        for raw in rows:
            try:
                if raw.get("s") != "BTC" or raw.get("i") != "1m":
                    raise ValueError("Candle symbol or interval mismatch")
                t, end = raw["t"], raw["T"]
                if (not isinstance(t, int) or isinstance(t, bool) or not isinstance(end, int)
                        or isinstance(end, bool) or t % 60000 or end != t + 59999):
                    raise ValueError("Invalid candle interval")
                # An unfinished receipt is never promoted when the clock advances.
                if end + 1 > receipt["wall"] * 1000:
                    continue
                o, h, low, c = (finite(raw[k], 1e-100) for k in ("o", "h", "l", "c"))
                volume = finite(raw["v"], 0)
                count = raw["n"]
                if not low <= min(o, c) <= max(o, c) <= h:
                    raise ValueError("Invalid candle OHLC")
                if not isinstance(count, int) or isinstance(count, bool) or count < 0:
                    raise ValueError("Invalid candle trade count")
                row = {"s": "BTC", "i": "1m", "t": t, "T": end,
                       "o": o, "h": h, "l": low, "c": c, "v": volume, "n": count}
                versions = self.versions.setdefault(t, [])
                if not versions or versions[-1]["row"] != row:
                    versions.append({"row": row, **receipt})
                accepted = True
            except (KeyError, ValueError, TypeError, OverflowError):
                self.last_error = "Malformed closed candle; affected window must rebuild"
                # Invalidate this timestamp at this receipt, preserving earlier as-of views.
                if isinstance(raw, dict) and isinstance(raw.get("t"), int):
                    self.versions.setdefault(raw["t"], []).append({"row": None, **receipt})
        if self.versions:
            cutoff = max(self.versions) - 260 * 60000
            self.versions = {t: v for t, v in self.versions.items() if t >= cutoff}
        return accepted

    def snapshot(self, at, wall, seq):
        rows, provenance = [], []
        for t in sorted(self.versions):
            eligible = [v for v in self.versions[t] if v["at"] <= at and v["wall"] <= wall and v["seq"] <= seq]
            if eligible:
                v = eligible[-1]
                if v["row"] is not None and v["row"]["T"] + 1 <= wall * 1000:
                    rows.append(v["row"])
                    provenance.append({k: v[k] for k in ("id", "at", "wall", "mono", "epoch", "seq")})
        rows, provenance = rows[-250:], provenance[-250:]
        # Reuse the frozen, tested RSI/MACD and OHLCV math, without sharing legacy state.
        cache = CandleIndicators(self.cfg, "Hyperliquid candleSnapshot + public candle subscription")
        if len(rows) != 250 or not cache.ingest(rows, at, wall):
            return {"status": "unavailable", "reason": cache.full_error or self.last_error,
                    "received_closed_bars": len(rows)}, None, None
        values = cache.snapshot(at, wall)
        history = cache.history_snapshot(at, wall)
        if history is None:
            return values, None, None
        # The indicator cache was evaluated now, but candles retain their ORIGINAL receipts.
        last_received = max(p["wall"] for p in provenance)
        values["received_unix_ms"] = round(last_received * 1000)
        history["received_unix_ms"] = round(last_received * 1000)
        return values, history, {"columns": ["input_id", "receipt_at_s", "receipt_wall_s", "receipt_monotonic_s", "connection_epoch", "processing_sequence"],
                                "rows": [[p[k] for k in ("id", "at", "wall", "mono", "epoch", "seq")] for p in provenance]}


def quote_ref(q):
    return {k: q[k] for k in ("id", "at", "wall", "mono", "seq", "epoch", "feed", "exchange_ms", "levels", "mid")}


def quote_fresh(q, at, wall, cfg, max_age=None):
    age = cfg.max_book_age_s if max_age is None else max_age
    return bool(q and q["at"] <= at and q["wall"] <= wall and
                0 <= at - q["at"] <= age + 1e-9 and
                -cfg.clock_skew_allowance_s <= wall - q["exchange_ms"] / 1000 <= cfg.max_exchange_lag_s)


def depth(q, n):
    if not q or min(len(q["book"].bids), len(q["book"].asks)) < n:
        return {"levels_per_side": n, "status": "insufficient_levels", "bid_notional_usd": None,
                "ask_notional_usd": None, "imbalance": None}
    bids = sum(p * s for p, s in q["book"].bids[:n])
    asks = sum(p * s for p, s in q["book"].asks[:n])
    return {"levels_per_side": n, "status": "ready", "bid_notional_usd": bids,
            "ask_notional_usd": asks, "imbalance": (bids - asks) / (bids + asks) if bids + asks else None}


class DiagnosticMarket:
    def __init__(self, cfg):
        self.cfg = cfg
        self.books = {"fast": deque(), "depth20": deque()}
        self.trades = deque()
        self.contexts = deque()
        self.candles = Candles(cfg)
        self.seen = {}
        self.seen_queue = deque()
        self.trade_epoch = None
        self.trade_coverage_since = None
        self.fast_connected = False
        self.last_fast_at = None
        self.gaps = self.duplicates = self.invalid = self.bootstrap_trades = 0

    def reset(self):
        self.books = {"fast": deque(), "depth20": deque()}
        self.trades.clear()
        self.contexts.clear()
        self.trade_epoch = self.trade_coverage_since = self.last_fast_at = None
        self.fast_connected = False
        self.candles = Candles(self.cfg)

    def gap(self, feed="fast"):
        self.gaps += 1
        if feed == "fast":
            self.fast_connected = False
            self.trade_coverage_since = None
        # Archived quotes remain as-of evidence; do not erase an endpoint candidate.

    def ingest(self, env, seq, event_id):
        msg = env["message"]
        at, wall, mono = env["receipt_at"], env["receipt_wall"], env["receipt_mono"]
        epoch, feed = env["connection_epoch"], env["feed"]
        receipt = {"at": at, "wall": wall, "mono": mono, "epoch": epoch, "seq": seq, "id": event_id}
        channel, data = msg.get("channel"), msg.get("data")
        try:
            if channel == "candle":
                self.candles.ingest(data if isinstance(data, list) else [data], receipt)
            elif channel == "l2Book" and feed in self.books:
                b = parse_book(data, at, wall, seq)
                key = f"{feed}:book:{digest(data)}"
                if not self._new(key, at):
                    return None
                if not b.fresh(at, wall, self.cfg):
                    raise ValueError("Unacceptable exchange timestamp")
                history = self.books[feed]
                if history and b.exchange_ms <= history[-1]["exchange_ms"]:
                    raise ValueError("Book exchange timestamp did not advance")
                if feed == "fast":
                    if self.last_fast_at is not None and at - self.last_fast_at > self.cfg.gap_s:
                        self.gap()
                        self.trade_coverage_since = None
                    self.fast_connected = True
                    self.last_fast_at = at
                q = {**receipt, "book": b, "feed": feed, "exchange_ms": b.exchange_ms,
                     "levels": [len(b.bids), len(b.asks)], "mid": b.mid}
                history.append(q)
                # One predecessor beyond 60s is needed for as-of windows.
                while len(history) > 1 and history[1]["at"] < at - 70:
                    history.popleft()
                return q
            elif channel == "trades" and feed == "fast":
                # Public WsTrade[] does not document isSnapshot. Conservatively
                # discard the first entire array of EACH epoch, even if timestamps
                # look current, then dedupe it against future updates.
                bootstrap = epoch != self.trade_epoch
                if bootstrap:
                    self.trade_epoch = epoch
                    self.trade_coverage_since = at
                if not isinstance(data, list):
                    raise ValueError("Expected WsTrade array")
                for raw in data:
                    t, tid = raw["time"], raw["tid"]
                    if (raw.get("coin") != "BTC" or not isinstance(t, int) or isinstance(t, bool)
                            or not isinstance(tid, int) or isinstance(tid, bool)):
                        raise ValueError("Invalid documented trade identity")
                    key = f"trade:{t}:BTC:{tid}"
                    if not self._new(key, at):
                        continue
                    if bootstrap or msg.get("isSnapshot") is True:
                        self.bootstrap_trades += 1
                        continue
                    if not -self.cfg.clock_skew_allowance_s <= wall - t / 1000 <= self.cfg.gap_s:
                        continue
                    if self.trade_coverage_since is None:
                        self.trade_coverage_since = at
                    px, qty = finite(raw["px"], 1e-100), finite(raw["sz"], 1e-100)
                    self.trades.append({**receipt, "exchange_ms": t, "px": px, "qty": qty,
                                        "side_code": str(raw.get("side", "UNKNOWN")), "dedupe_key": key})
                while self.trades and self.trades[0]["at"] < at - 310:
                    self.trades.popleft()
            elif channel == "activeAssetCtx" and data.get("coin") == "BTC":
                ctx = data["ctx"]
                values = {}
                for field, output, lower in (("openInterest", "open_interest_btc", 0),
                        ("funding", "funding_rate_per_hour", None), ("markPx", "mark_usd", 1e-100),
                        ("oraclePx", "oracle_usd", 1e-100)):
                    values[output] = finite(ctx[field], lower) if ctx.get(field) is not None else None
                self.contexts.append({**receipt, **values})
                while len(self.contexts) > 1 and self.contexts[1]["at"] < at - 1000:
                    self.contexts.popleft()
        except (ValueError, KeyError, TypeError, IndexError, OverflowError):
            self.invalid += 1
            if channel == "trades":
                self.trade_coverage_since = None
        return None

    def _new(self, key, at):
        if key in self.seen:
            self.duplicates += 1
            return False
        self.seen[key] = at
        self.seen_queue.append((at, key))
        while self.seen_queue and self.seen_queue[0][0] < at - 1800:
            _, old = self.seen_queue.popleft()
            self.seen.pop(old, None)
        return True

    def eligible_books(self, feed, at, wall, seq):
        return [q for q in self.books[feed] if q["at"] <= at and q["wall"] <= wall and q["seq"] <= seq]

    def latest(self, at, wall, seq, feed="fast", age=None):
        rows = self.eligible_books(feed, at, wall, seq)
        return rows[-1] if rows and quote_fresh(rows[-1], at, wall, self.cfg, age) else None

    def flow(self, window, at, wall, seq):
        since = self.trade_coverage_since
        fast = self.latest(at, wall, seq, age=self.cfg.gap_s)
        coverage = max(0.0, min(1.0, (at - since) / window)) if since is not None and fast and self.fast_connected else 0.0
        # No stream promises delivery completeness. This is observed subscription
        # coverage, separately labelled from the presence/absence of executions.
        rows = [t for t in self.trades if at - window < t["at"] <= at and t["wall"] <= wall
                and t["seq"] <= seq and (wall - window) * 1000 < t["exchange_ms"] <= wall * 1000]
        quantity = sum(t["qty"] for t in rows)
        notional = sum(t["px"] * t["qty"] for t in rows)
        ready = coverage >= 1 - 1e-9
        codes = {}
        for t in rows:
            code = codes.setdefault(t["side_code"], {"count": 0, "notional_usd": 0.0, "volume_btc": 0.0})
            code["count"] += 1
            code["notional_usd"] += t["px"] * t["qty"]
            code["volume_btc"] += t["qty"]
        return {"window_s": window, "status": "ready" if ready else "incomplete_coverage",
            "observed_subscription_coverage": coverage, "no_trades_observed": ready and len(rows) == 0,
            "trade_count": len(rows) if ready else None, "notional_usd": notional if ready else None,
            "volume_btc": quantity if ready else None, "vwap_usd": notional / quantity if ready and quantity else None,
            "raw_side_codes": codes if ready else None, "observed_partial_count": len(rows),
            "taker_buy_notional_usd": None, "taker_sell_notional_usd": None, "signed_imbalance": None,
            "side_semantics": "unverified; raw codes have no aggressor interpretation",
            "trade_input_ids": sorted({r["id"] for r in rows}),
            "trade_dedupe_keys": [r["dedupe_key"] for r in rows]}

    def history_summary(self, feed, n, window, at, wall, seq):
        rows = self.eligible_books(feed, at, wall, seq)
        start, cap = at - window, self.cfg.gap_s if feed == "fast" else self.cfg.depth_history_gap_s
        area = covered = 0.0
        for i, q in enumerate(rows):
            right = min(at, q["at"] + cap, rows[i + 1]["at"] if i + 1 < len(rows) else at)
            left = max(start, q["at"])
            d = depth(q, n)
            if right > left and d["imbalance"] is not None:
                covered += right - left
                area += d["imbalance"] * (right - left)
        before = [q for q in rows if q["at"] <= start and start - q["at"] <= cap]
        last = rows[-1] if rows and at - rows[-1]["at"] <= cap else None
        a, b = depth(before[-1] if before else None, n), depth(last, n)
        coverage = min(1.0, covered / window)
        full = coverage >= 1 - 1e-9
        return {"feed": feed, "levels_per_side": n, "window_s": window,
            "coverage": coverage, "status": "ready" if full else "incomplete_coverage",
            "time_weighted_mean_imbalance": area / covered if full and covered else None,
            "imbalance_change": b["imbalance"] - a["imbalance"] if full and a["imbalance"] is not None and b["imbalance"] is not None else None}

    def context(self, at, wall, seq):
        rows = [r for r in self.contexts if r["at"] <= at and r["wall"] <= wall and r["seq"] <= seq]
        latest = rows[-1] if rows and at - rows[-1]["at"] <= self.cfg.context_max_age_s else None
        result = {k: latest.get(k) if latest else None for k in
                  ("open_interest_btc", "funding_rate_per_hour", "mark_usd", "oracle_usd")}
        result.update(status="ready" if latest and all(v is not None for v in result.values()) else "partial" if latest else "unavailable_or_stale",
            field_status={k: "ready" if v is not None else "missing_or_stale" for k, v in result.items()},
            mark_oracle_basis_bps=10000 * (result["mark_usd"] / result["oracle_usd"] - 1)
                if result["mark_usd"] and result["oracle_usd"] else None,
            mark_oracle_basis_definition="10000*(mark_usd/oracle_usd-1)")
        for h in (300, 900):
            eligible = [r for r in rows if r["at"] <= at - h and at - h - r["at"] <= self.cfg.context_max_age_s]
            start = eligible[-1] if eligible else None
            path = [r for r in rows if start and r["at"] >= start["at"]]
            continuous = all(b["at"] - a["at"] <= self.cfg.context_max_age_s and a["epoch"] == b["epoch"] for a, b in zip(path, path[1:]))
            result[f"open_interest_change_{h}s_pct"] = 100 * (result["open_interest_btc"] / start["open_interest_btc"] - 1) if (
                latest and start and continuous and start["open_interest_btc"] and result["open_interest_btc"] is not None) else None
        result["provenance"] = {k: latest[k] for k in ("id", "at", "wall", "mono", "epoch", "seq")} if latest else None
        return result

    def extras(self, at, wall, seq):
        books = {}
        for feed, n in (("fast", 5), ("depth20", 20)):
            q = self.latest(at, wall, seq, feed)
            d = depth(q, n)
            hypothetical = {}
            for side in ("BUY", "SELL"):
                # Fixed USD intended at current mid, labelled as such. This is
                # no forecast and is never sent in the initial comparison.
                f = walk(q["book"], side, 1000 / q["mid"], 0) if q else None
                hypothetical[side] = {"intended_notional_usd": 1000,
                    "quantity_btc": 1000 / q["mid"] if q else None,
                    "vwap_usd": f["book_vwap"] if f else None,
                    "status": "ready" if f else "insufficient_depth" if q else "missing_or_stale_quote"}
            books[feed] = {"current": d, "quote": quote_ref(q) if q else None,
                "spread_bps": (q["book"].asks[0][0] - q["book"].bids[0][0]) / q["mid"] * 10000 if q else None,
                "history": [self.history_summary(feed, n, h, at, wall, seq) for h in (15, 60)],
                "hypothetical_1000_usd": hypothetical}
        return {"excluded_from_both_model_arms": True, "trade_flow": {
            str(h): self.flow(h, at, wall, seq) for h in (15, 60, 300)},
            "book_history": books, "perpetual_context": self.context(at, wall, seq)}

    def freeze(self, at, wall, seq):
        q = self.latest(at, wall, seq)
        indicators, candles, provenance = self.candles.snapshot(at, wall, seq)
        if not q or min(q["levels"]) < 5:
            return None, "Missing fresh unaggregated top-5 book"
        if not candles:
            return None, indicators.get("reason", "Incomplete candle history")
        history = self.eligible_books("fast", at, wall, seq)
        returns = {}
        for h in (1, 5, 10, 30, 60):
            old = [b for b in history if b["at"] <= at - h and at - h - b["at"] <= self.cfg.gap_s]
            if not old:
                return None, "Incomplete received midpoint history"
            returns[str(h)] = (q["mid"] / old[-1]["mid"] - 1) * 10000
        b, d = q["book"], depth(q, 5)
        flow = self.flow(30, at, wall, seq)
        raw_codes = flow["raw_side_codes"]
        raw_difference = (raw_codes.get("B", {}).get("volume_btc", 0) - raw_codes.get("A", {}).get("volume_btc", 0)) if raw_codes is not None else None
        compact = {"instrument": "Hyperliquid BTC perpetual, paper only", "snapshot_unix_ms": round(wall * 1000),
            "last_exchange_ms": b.exchange_ms, "observed_exchange_minus_receipt_clock_s": b.exchange_ms / 1000 - b.wall,
            "clock_skew_allowance_s": self.cfg.clock_skew_allowance_s, "last_processing_sequence": seq,
            "forecast_deadlines_unix_ms": {"300": round(wall * 1000) + 300000},
            "units": "Prices USD/BTC; size BTC; volumes USD or BTC as named; returns basis points (1bp=0.01%); times Unix milliseconds or seconds as named.",
            "bid_usd": b.bids[0][0], "ask_usd": b.asks[0][0], "mid_usd": b.mid,
            "spread_bps": (b.asks[0][0] - b.bids[0][0]) / b.mid * 10000,
            "depth_bid_usd": d["bid_notional_usd"], "depth_ask_usd": d["ask_notional_usd"],
            "depth_imbalance": d["imbalance"], "book_depth_scope": "Unaggregated top 5 levels per side; not full-book depth",
            "top_5_bids_price_size": copy.deepcopy(b.bids[:5]), "top_5_asks_price_size": copy.deepcopy(b.asks[:5]),
            "returns_bps": returns, "volume_30s_btc": flow["volume_btc"], "volume_30s_usd": flow["notional_usd"],
            "signed_flow_30s_btc": None, "side_code_B_minus_A_volume_btc": raw_difference,
            "flow_semantics": "Unverified aggressor semantics: signed aggressor flow unavailable; B-minus-A is only a raw side-code tally.",
            "volume_30s_status": flow["status"], "volume_30s_coverage": flow["observed_subscription_coverage"],
            "technical_indicators": indicators}
        closes = candles["rows"]
        compact["completed_candle_close_returns"] = {str(n): {
            "return_bps": (closes[-1][5] / closes[-1 - n][5] - 1) * 10000,
            "start_close_unix_ms": closes[-1 - n][1] + 1, "end_close_unix_ms": closes[-1][1] + 1,
            "end_close_age_s": wall - (closes[-1][1] + 1) / 1000,
            "definition": "completed 1m candle close return; not current midpoint return"} for n in (3, 5)}
        for window in (30, 60):
            prices = []
            for offset in range(window, -1, -1):
                anchor = at - offset
                old = [b for b in history if b["at"] <= anchor and anchor - b["at"] <= self.cfg.gap_s]
                prices.append(old[-1]["mid"] if old else None)
            changes = [(y / x - 1) * 10000 for x, y in zip(prices, prices[1:]) if x is not None and y is not None]
            coverage = len(changes) / window
            if coverage < .95:
                return None, "Less than 95% received volatility history"
            compact[f"volatility_{window}s_1s_returns_bps"] = statistics.pstdev(changes)
            compact[f"volatility_{window}s_coverage"] = coverage
        evidence = {"book": quote_ref(q), "candles": provenance,
                    "compact_flow": flow, "extras": self.extras(at, wall, seq)}
        return {"compact": compact, "candles": candles, "evidence": evidence}, None
