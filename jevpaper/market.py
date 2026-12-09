from __future__ import annotations
from collections import deque
from dataclasses import dataclass, asdict
import math
import statistics
from .config import HORIZONS, digest


def positive(v):
    x = float(v)
    if not math.isfinite(x) or x <= 0:
        raise ValueError("Expected positive finite market value")
    return x


@dataclass
class Book:
    exchange_ms: int
    wall: float
    at: float
    seq: int
    bids: list
    asks: list

    @property
    def mid(self):
        return (self.bids[0][0] + self.asks[0][0]) / 2

    def fresh(self, now, wall, cfg):
        lag = wall - self.exchange_ms / 1000
        return 0 <= now - self.at <= cfg.max_book_age_s and -cfg.clock_skew_allowance_s <= lag <= cfg.max_exchange_lag_s


def parse_book(data, at, wall, seq):
    if data.get("coin") != "BTC":
        raise ValueError("Unexpected instrument")
    bids, asks = [[[positive(x["px"]), positive(x["sz"])] for x in side] for side in data["levels"]]
    if not bids or not asks or bids[0][0] >= asks[0][0]:
        raise ValueError("Empty or crossed book")
    if bids != sorted(bids, reverse=True) or asks != sorted(asks):
        raise ValueError("Unsorted snapshot levels")
    return Book(int(data["time"]), wall, at, seq, bids, asks)


def walk(book, side, qty, slippage_bps):
    """Cross the spread once; return None when the published depth is insufficient."""
    if qty <= 0 or not math.isfinite(qty):
        return None
    remaining, value = qty, 0.0
    levels = book.asks if side == "BUY" else book.bids
    for price, size in levels:
        take = min(size, remaining)
        value += take * price
        remaining -= take
        if remaining < 1e-10:
            break
    if remaining >= 1e-10:
        return None
    base = value / qty
    price = base * (1 + (1 if side == "BUY" else -1) * slippage_bps / 10000)
    return {"price": price, "book_vwap": base,
            "slippage_attribution_usd": abs(price - base) * qty,
            "crossing_attribution_usd": abs(base - book.mid) * qty}


class Market:
    def __init__(self, cfg):
        self.cfg = cfg
        self.books = deque()
        self.trades = deque()
        self.contexts = deque()
        self.seen = set()
        self.seen_queue = deque()
        self.book = None
        self.bbo = None
        self.connected = False
        self.gaps = 0
        self.duplicates = 0
        self.invalid = 0
        self.out_of_order = 0
        self.warm_since = None
        self.last_trade_exchange_ms = 0
        self.trade_side_verified = False

    def reset_history(self):
        self.books.clear()
        self.trades.clear()
        self.book = None
        self.bbo = None
        self.warm_since = None

    def gap(self):
        self.gaps += 1
        self.connected = False
        self.reset_history()

    def check_gap(self, at):
        if self.book and at - self.book.at > self.cfg.gap_s:
            self.gap()

    def ingest(self, msg, at, wall, seq):
        self.check_gap(at)
        channel, data = msg.get("channel"), msg.get("data")
        if channel not in ("l2Book", "trades", "bbo", "activeAssetCtx"):
            return None
        try:
            if channel == "l2Book":
                b = parse_book(data, at, wall, seq)
                event_key = "book:" + digest(data)
                if not self._new(event_key):
                    return None
                if not b.fresh(at, wall, self.cfg):
                    self.invalid += 1
                    return None
                if self.book and b.exchange_ms <= self.book.exchange_ms:
                    self.out_of_order += 1
                    return None
                if self.book and (at - self.book.at > self.cfg.gap_s or
                                  (b.exchange_ms - self.book.exchange_ms) / 1000 > self.cfg.gap_s):
                    self.gap()
                if self.warm_since is None:
                    self.warm_since = at
                self.book = b
                self.books.append(b)
                self.connected = True
                while self.books and self.books[0].at < at - 125:
                    self.books.popleft()
                return b
            if channel == "trades":
                for t in data:
                    if t.get("coin") != "BTC" or t.get("side") not in ("A", "B"):
                        raise ValueError("Unknown trade-side code")
                    exchange_ms = int(t["time"])
                    key = f"trade:BTC:{exchange_ms}:{t['tid']}"
                    if not self._new(key):
                        continue
                    if exchange_ms > (wall + self.cfg.clock_skew_allowance_s) * 1000:
                        self.invalid += 1
                        continue
                    # Ignore initial historical trade bursts older than the clean warmup.
                    if wall - exchange_ms / 1000 > self.cfg.gap_s:
                        continue
                    if exchange_ms < self.last_trade_exchange_ms:
                        self.out_of_order += 1
                        continue
                    self.last_trade_exchange_ms = exchange_ms
                    self.trades.append({"at": at, "wall": wall, "exchange_ms": exchange_ms,
                                        "qty": positive(t["sz"]), "px": positive(t["px"]),
                                        "side": t["side"], "seq": seq})
                while self.trades and self.trades[0]["at"] < at - 125:
                    self.trades.popleft()
            elif channel == "bbo":
                if data.get("coin") == "BTC":
                    self.bbo = {"data": data, "at": at, "wall": wall, "seq": seq}
            elif channel == "activeAssetCtx" and data.get("coin") == "BTC":
                ctx = data["ctx"]
                rate = float(ctx["funding"])
                if not math.isfinite(rate):
                    raise ValueError("Invalid funding estimate")
                self.contexts.append({"at": at, "wall": wall, "seq": seq,
                                      "oracle": positive(ctx["oraclePx"]), "rate": rate})
                while self.contexts and self.contexts[0]["wall"] < wall - 7200:
                    self.contexts.popleft()
        except (ValueError, TypeError, KeyError, IndexError, OverflowError):
            self.invalid += 1
        return None

    def _new(self, key):
        if key in self.seen:
            self.duplicates += 1
            return False
        self.seen.add(key)
        self.seen_queue.append(key)
        if len(self.seen_queue) > 100000:
            self.seen.discard(self.seen_queue.popleft())
        return True

    def ready(self, at, wall):
        return bool(self.book and self.connected and self.book.fresh(at, wall, self.cfg) and
                    self.warm_since is not None and at - self.warm_since >= self.cfg.warmup_s)

    def features(self, at, wall, equity, latency, processing_seq=None):
        """AS-OF join uses receipt time, exchange time AND processing sequence."""
        eligible = [b for b in self.books if b.at <= at and b.wall <= wall and
                    b.exchange_ms <= (wall + self.cfg.clock_skew_allowance_s) * 1000]
        if not eligible or not self.ready(at, wall):
            return None
        b = eligible[-1]
        returns = {}
        for h in HORIZONS:
            past = [x for x in eligible if x.at <= at - h]
            if not past or at - h - past[-1].at > self.cfg.gap_s:
                return None
            returns[str(h)] = (b.mid / past[-1].mid - 1) * 10000
        recent = [t for t in self.trades if at - 30 < t["at"] <= at and
                  t["wall"] <= wall and t["exchange_ms"] <= b.exchange_ms and t["seq"] <= (processing_seq or b.seq)]
        q = sum(t["qty"] for t in recent)
        signed = sum(t["qty"] * (1 if t["side"] == "B" else -1) for t in recent)
        bids = sum(px * qty for px, qty in b.bids)
        asks = sum(px * qty for px, qty in b.asks)
        # Quantity is fixed at snapshot time, rounded down to the public BTC size precision.
        budget = min(self.cfg.target_notional_usd, max(0, equity))
        quantity = math.floor(budget / b.mid / (1 + (self.cfg.fee_bps + self.cfg.adverse_slippage_bps) / 10000)
                              * 10 ** self.cfg.size_decimals) / 10 ** self.cfg.size_decimals
        buy = walk(b, "BUY", quantity, self.cfg.adverse_slippage_bps)
        sell = walk(b, "SELL", quantity, self.cfg.adverse_slippage_bps)
        one_second = []
        for offset in range(30, -1, -1):
            old = [x for x in eligible if x.at <= at - offset]
            if old:
                one_second.append(old[-1].mid)
        changes = [(y / x - 1) * 10000 for x, y in zip(one_second, one_second[1:])]
        ctxs = [c for c in self.contexts if c["at"] <= at and c["wall"] <= wall]
        ctx = ctxs[-1] if ctxs and at - ctxs[-1]["at"] < 60 else None
        return {
            "instrument": "Hyperliquid BTC perpetual, paper only",
            "snapshot_unix_ms": round(wall * 1000), "last_exchange_ms": b.exchange_ms,
            "observed_exchange_minus_receipt_clock_s": b.exchange_ms / 1000 - b.wall,
            "clock_skew_allowance_s": self.cfg.clock_skew_allowance_s,
            "last_processing_sequence": processing_seq or b.seq,
            "forecast_deadlines_unix_ms": {str(h): round((wall + h) * 1000) for h in HORIZONS},
            "units": "Prices USD/BTC; size BTC; volumes USD or BTC as named; returns/costs basis points (1bp=0.01%); times Unix milliseconds or seconds as named.",
            "bid_usd": b.bids[0][0], "ask_usd": b.asks[0][0], "mid_usd": b.mid,
            "spread_bps": (b.asks[0][0] - b.bids[0][0]) / b.mid * 10000,
            "depth_bid_usd": bids, "depth_ask_usd": asks,
            "depth_imbalance": (bids - asks) / (bids + asks),
            "top_5_bids_price_size": b.bids[:5], "top_5_asks_price_size": b.asks[:5],
            "returns_bps": returns, "volume_30s_btc": q,
            "volume_30s_usd": sum(t["px"] * t["qty"] for t in recent),
            "signed_flow_30s_btc": signed if self.trade_side_verified else None,
            "side_code_B_minus_A_volume_btc": signed,
            "flow_semantics": "B buy-aggressor minus A sell-aggressor; verified against public crossed fills" if self.trade_side_verified else "Unverified aggressor semantics: signed aggressor flow unavailable; B-minus-A is only a raw side-code tally.",
            "volatility_30s_1s_returns_bps": statistics.pstdev(changes) if changes else None,
            "proposed_notional_usd": budget, "proposed_size_btc": quantity,
            "entry_fee_bps": self.cfg.fee_bps, "exit_fee_bps": self.cfg.fee_bps,
            "estimated_entry_fee_usd": budget * self.cfg.fee_bps / 10000,
            "estimated_exit_fee_usd_at_current_notional": budget * self.cfg.fee_bps / 10000,
            "estimated_buy_crossing_depth_cost_usd": buy["crossing_attribution_usd"] if buy else None,
            "estimated_sell_crossing_depth_cost_usd": sell["crossing_attribution_usd"] if sell else None,
            "adverse_slippage_bps_per_side_assumption": self.cfg.adverse_slippage_bps,
            "current_roundtrip_spread_depth_bps": ((buy["book_vwap"] - sell["book_vwap"]) / b.mid * 10000) if buy and sell else None,
            "entry_and_exit_depth_available": bool(buy and sell),
            "funding_estimate_hourly_rate": ctx["rate"] if ctx else None,
            "funding_oracle_usd": ctx["oracle"] if ctx else None,
            "estimated_funding_payment_usd_if_crossing_next_hour_long": quantity * ctx["oracle"] * ctx["rate"] if ctx else None,
            "next_funding_unix_ms": (int(wall) // 3600 + 1) * 3600000,
            "funding_note": "Positive rate: longs pay shorts. Estimate can change; settlement uses historical hourly rate and oracle value, not midpoint.",
            "recent_api_latency_s": latency,
            "order_delay_s_per_side_assumption": self.cfg.order_delay_s,
            "timing_limit": "Public L2 snapshots are throttled, approximately 0.5s or slower; 1s decisions often expire before a usable entry."
        }
