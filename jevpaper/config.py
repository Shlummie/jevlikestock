from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HORIZONS = (1, 5, 10, 30, 60)
LABELS = ("LONG", "SHORT", "NO_TRADE")
DIRECTION_LABELS = ("UP", "DOWN")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@dataclass(frozen=True)
class Config:
    model: str = "jev-latest"
    starting_equity_usd: float = 10000
    target_notional_usd: float = 1000
    horizons_s: tuple[int, ...] = HORIZONS
    warmup_s: int = 60
    indicator_interval: str = "1m"
    indicator_history_bars: int = 250
    indicator_max_age_s: float = 75
    rsi_period: int = 14
    macd_fast_period: int = 12
    macd_slow_period: int = 26
    macd_signal_period: int = 9
    cadence_s: float = 1
    fee_bps: float = 4.5
    adverse_slippage_bps: float = 1
    order_delay_s: float = .25
    max_book_age_s: float = 2
    max_exchange_lag_s: float = 3
    clock_skew_allowance_s: float = 2
    book_fast: bool = True
    max_entry_age_s: float = 3
    minimum_holding_s: float = .05
    entry_wait_s: float = 2
    gap_s: float = 3
    request_timeout_s: float = 4
    max_attempts: int = 2
    request_cap: int = 3600
    dollar_cap: float | None = None
    request_cost_reserve_usd: float = .01
    input_usd_per_million: float | None = .042
    output_usd_per_million: float | None = 0
    pricing_source: str = "https://typesafe.ai/blog/introducing-system-one-models-and-jev"
    pricing_checked: str = "2026-09-16"
    stop_grace_s: float = 8
    size_decimals: int = 5
    database: str = "data/jevpaper.sqlite3"
    port: int = 8501

    def __post_init__(self):
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        for name, v in asdict(self).items():
            if isinstance(v, (int, float)) and (not math.isfinite(v) or v < 0):
                raise ValueError(f"Invalid nonnegative configuration field: {name}")
        if tuple(self.horizons_s) != HORIZONS or self.warmup_s < 60:
            raise ValueError("Paper experiments cover 1/5/10/30/60s; history must be at least 60s")
        if self.minimum_holding_s >= min(HORIZONS):
            raise ValueError("Minimum remaining holding time must be below the shortest horizon")
        periods = (self.rsi_period, self.macd_fast_period, self.macd_slow_period,
                   self.macd_signal_period, self.indicator_history_bars)
        if any(not isinstance(p, int) or isinstance(p, bool) or p < 2 for p in periods):
            raise ValueError("Indicator periods must be integers of at least two bars")
        if (self.indicator_interval != "1m" or self.macd_fast_period >= self.macd_slow_period
                or not max(self.rsi_period + 2, self.macd_slow_period + self.macd_signal_period) <= self.indicator_history_bars <= 500
                or not 60 <= self.indicator_max_age_s <= 120):
            raise ValueError("Indicators require 1m bars, fast < slow, enough history, and a 60-120s freshness limit")
        if not self.model or not self.request_cap or self.max_attempts not in (1, 2, 3):
            raise ValueError("Model, request cap, or bounded attempt count is invalid")
        if min(self.cadence_s, self.max_book_age_s, self.gap_s, self.starting_equity_usd) <= 0:
            raise ValueError("Cadence, freshness and equity must be positive")
        if self.dollar_cap is not None and not self.pricing_known:
            raise ValueError("Dollar caps require configured pricing; use request_cap otherwise")

    @property
    def pricing_known(self):
        return (self.input_usd_per_million is not None and
                self.output_usd_per_million is not None and bool(self.pricing_source))

    def public(self):
        return asdict(self)


def load_config(path=ROOT / "config.json"):
    return Config(**json.loads(Path(path).read_text(encoding="utf-8-sig")))


def code_hash():
    h = hashlib.sha256()
    for path in sorted((ROOT / "jevpaper").glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()
