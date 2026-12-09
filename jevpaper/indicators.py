"""Causal indicators from received, completed Hyperliquid one-minute candles."""
from __future__ import annotations
import copy
import math

BAR_MS = 60000


def ema(values, period):
    """SMA seed followed by the standard 2/(period+1) exponential update."""
    out = [None] * len(values)
    if len(values) < period:
        return out
    value = sum(values[:period]) / period
    out[period - 1] = value
    alpha = 2 / (period + 1)
    for i in range(period, len(values)):
        value += alpha * (values[i] - value)
        out[i] = value
    return out


def rsi(values, period):
    """Wilder smoothing; an entirely flat series is explicitly neutral (50)."""
    moves = [b - a for a, b in zip(values, values[1:])]
    if len(moves) < period:
        return None
    gain = sum(max(x, 0) for x in moves[:period]) / period
    loss = sum(max(-x, 0) for x in moves[:period]) / period
    for change in moves[period:]:
        gain = (gain * (period - 1) + max(change, 0)) / period
        loss = (loss * (period - 1) + max(-change, 0)) / period
    if gain == loss == 0:
        return 50.0
    return 100.0 if loss == 0 else 100 - 100 / (1 + gain / loss)


class Indicators:
    def __init__(self, config, source="Hyperliquid BTC perpetual public candleSnapshot"):
        self.cfg, self.source = config, source
        self.rows = []
        self.values = None
        self.received_at = self.received_wall = None
        self.last_error = "Waiting for completed 1m candle history"

    def ingest(self, rows, at, wall):
        """Only closed bars received by this event may enter the fixed history window."""
        try:
            if not isinstance(rows, list) or len(rows) > 1000:
                raise ValueError("Invalid candle history response")
            parsed = {}
            for row in rows:
                if not isinstance(row, dict):
                    raise ValueError("Invalid candle row")
                if row.get("s") != "BTC" or row.get("i") != "1m":
                    raise ValueError("Candle symbol or interval mismatch")
                start, end = row["t"], row["T"]
                if (not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int)
                        or start % BAR_MS or end != start + BAR_MS - 1):
                    raise ValueError("Invalid candle boundary")
                if end + 1 > wall * 1000:
                    continue  # Never promote an unfinished bar later without a fresh receipt.
                close = float(row["c"])
                if not math.isfinite(close) or close <= 0:
                    raise ValueError("Invalid candle close")
                if start in parsed and parsed[start]["c"] != close:
                    raise ValueError("Conflicting duplicate candles")
                parsed[start] = {"t": start, "T": end, "c": close, "s": "BTC", "i": "1m"}
            ordered = [parsed[k] for k in sorted(parsed)][-self.cfg.indicator_history_bars:]
            if len(ordered) < self.cfg.indicator_history_bars:
                raise ValueError(f"Need {self.cfg.indicator_history_bars} completed 1m candles")
            if any(b["t"] - a["t"] != BAR_MS for a, b in zip(ordered, ordered[1:])):
                raise ValueError("Gap in 1m candle history")
            if self.rows and ordered[-1]["T"] < self.rows[-1]["T"]:
                raise ValueError("Older candle history cannot replace newer history")
            closes = [r["c"] for r in ordered]
            fast, slow = ema(closes, self.cfg.macd_fast_period), ema(closes, self.cfg.macd_slow_period)
            lines = [f - s for f, s in zip(fast, slow) if f is not None and s is not None]
            signal = ema(lines, self.cfg.macd_signal_period)
            value, prev = lines[-1], lines[-2]
            hist, previous_hist = value - signal[-1], prev - signal[-2]
            values = {
                "rsi": {"period": self.cfg.rsi_period, "method": "Wilder; SMA seed; flat series=50",
                        "value": rsi(closes, self.cfg.rsi_period), "previous": rsi(closes[:-1], self.cfg.rsi_period)},
                "macd": {"fast_period": self.cfg.macd_fast_period, "slow_period": self.cfg.macd_slow_period,
                         "signal_period": self.cfg.macd_signal_period, "method": "EMA with SMA seeds",
                         "line_usd": value, "signal_usd": signal[-1], "histogram_usd": hist,
                         "previous_histogram_usd": previous_hist,
                         "line_bps_of_close": value / closes[-1] * 10000,
                         "histogram_bps_of_close": hist / closes[-1] * 10000,
                         "signal_cross": "bullish" if previous_hist <= 0 < hist else
                                         "bearish" if previous_hist >= 0 > hist else "none"}}
            if any(isinstance(v, float) and not math.isfinite(v) for group in values.values() for v in group.values()):
                raise ValueError("Indicator calculation is not finite")
            self.values = values
            self.rows = ordered
            self.received_at, self.received_wall = at, wall
            self.last_error = ""
            return True
        except (ValueError, KeyError, TypeError, IndexError, OverflowError) as exc:
            self.last_error = str(exc)
            return False

    def snapshot(self, at, wall):
        result = {"source": self.source, "interval": "1m", "closed_bars_only": True,
                  "history_bars": len(self.rows), "required_history_bars": self.cfg.indicator_history_bars,
                  "history_policy": "Recompute on the latest fixed window of consecutive closed candles",
                  "rsi": None, "macd": None, "status": "unavailable",
                  "reason": self.last_error or "Indicator history unavailable as of this snapshot"}
        if not self.rows or self.received_at > at or self.received_wall > wall:
            return result
        closed = (self.rows[-1]["T"] + 1) / 1000
        age = wall - closed
        result.update(last_closed_bar_unix_ms=self.rows[-1]["T"], bar_close_age_s=age,
                      received_unix_ms=round(self.received_wall * 1000), last_close_usd=self.rows[-1]["c"])
        if age < 0 or age > self.cfg.indicator_max_age_s:
            result.update(status="stale", reason="Completed 1m candle is stale; waiting for public history refresh")
            return result
        result.update(copy.deepcopy(self.values), status="ready", reason="")
        return result
