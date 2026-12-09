"""Complete, received-only OHLCV history for the full-candle protocol."""
import copy
import math
from .indicators import BAR_MS, Indicators

COLUMNS = ["open_time_unix_ms", "close_time_unix_ms", "open_usd", "high_usd",
           "low_usd", "close_usd", "volume_btc", "trade_count"]


class CandleIndicators(Indicators):
    def __init__(self, config, source="Hyperliquid BTC perpetual public candleSnapshot"):
        super().__init__(config, source)
        self.full_rows = []
        self.full_error = "Waiting for 250 completed OHLCV candles"

    def ingest(self, rows, at, wall):
        try:
            if not isinstance(rows, list) or len(rows) > 1000:
                raise ValueError("Invalid full candle history response")
            parsed = {}
            for row in rows:
                if not isinstance(row, dict) or row.get("s") != "BTC" or row.get("i") != "1m":
                    raise ValueError("Full candle symbol or interval mismatch")
                start, end = row["t"], row["T"]
                if (not isinstance(start, int) or isinstance(start, bool) or not isinstance(end, int)
                        or isinstance(end, bool) or start % BAR_MS or end != start + BAR_MS - 1):
                    raise ValueError("Invalid full candle boundary")
                if end + 1 > wall * 1000:
                    continue
                if any(isinstance(row[k], bool) for k in ("o", "h", "l", "c", "v")):
                    raise ValueError("Invalid boolean candle value")
                opened, high, low, close, volume = (float(row[k]) for k in ("o", "h", "l", "c", "v"))
                if (not all(math.isfinite(x) and x > 0 for x in (opened, high, low, close))
                        or not low <= min(opened, close) <= max(opened, close) <= high):
                    raise ValueError("Invalid candle OHLC range")
                if not math.isfinite(volume) or volume < 0:
                    raise ValueError("Invalid candle volume")
                trades = row["n"]
                if not isinstance(trades, int) or isinstance(trades, bool) or trades < 0:
                    raise ValueError("Invalid candle trade count")
                value = [start, end, opened, high, low, close, volume, trades]
                if start in parsed and parsed[start] != value:
                    raise ValueError("Conflicting full candle records")
                parsed[start] = value
            ordered = [parsed[k] for k in sorted(parsed)][-self.cfg.indicator_history_bars:]
            if len(ordered) != self.cfg.indicator_history_bars:
                raise ValueError("Need 250 complete OHLCV candles")
            if any(b[0] - a[0] != BAR_MS for a, b in zip(ordered, ordered[1:])):
                raise ValueError("Gap in complete OHLCV candle history")
            if not super().ingest(rows, at, wall):
                raise ValueError(self.last_error)
            self.full_rows = ordered
            self.full_error = ""
            return True
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            self.full_error = self.last_error = str(exc)
            return False

    def snapshot(self, at, wall):
        result = super().snapshot(at, wall)
        result["full_ohlcv_bars"] = len(self.full_rows)
        if self.full_error:
            result.update(status="unavailable", reason=self.full_error)
        return result

    def history_snapshot(self, at, wall):
        status = self.snapshot(at, wall)
        if status["status"] != "ready":
            return None
        return {"source": self.source, "symbol": "BTC", "interval": "1m", "closed_only": True,
                "order": "oldest_to_newest", "count": len(self.full_rows), "columns": list(COLUMNS),
                "received_unix_ms": status["received_unix_ms"], "latest_close_age_s": status["bar_close_age_s"],
                "rows": copy.deepcopy(self.full_rows)}
