"""Frozen protocol 9: one paired candle ablation, with shadow endpoint ranges."""
from dataclasses import dataclass, asdict, fields
import copy
import math
from decimal import Decimal, localcontext
from .config import Config, canonical, digest
from .jev import number, usage_from

PROTOCOL = "jev-btc-300s-candle-ab-v1"
MODEL = "jev-1.13.0"
ARMS = ("A", "B")
CONTROLS = ("cash", "always_UP", "always_DOWN", "momentum")
BUCKETS = ("DOWN_LARGE", "DOWN_MEDIUM", "DOWN_SMALL", "SIDEWAYS", "UP_SMALL", "UP_MEDIUM", "UP_LARGE")


def questions():
    # This complete map is the user's prescribed wording, including the original
    # compact five-minute question. Do not substitute another legacy question.
    return {
        "direction_300s": {
            "criteria": {"DOWN": "The midpoint is more likely to fall.", "UP": "The midpoint is more likely to rise."},
            "instructions": "Using only this received BTC snapshot, which direction is more likely for the midpoint over the next 300 seconds, from mid_usd at snapshot_unix_ms to forecast_deadlines_unix_ms.300? Use the trailing returns, book, volume, volatility and technical indicators. This is a directional forecast before costs; retain uncertainty in the probabilities.",
            "type": "choice"},
        "return_bucket_300s": {
            "type": "choice",
            "instructions": "Using only information available in this BTC perpetual snapshot, forecast the midpoint return at forecast_deadlines_unix_ms.300, exactly 300 seconds after snapshot_unix_ms. Define r = 10000 * (midpoint_at_deadline / mid_usd - 1), in basis points. Estimate probabilities for the mutually exclusive endpoint-return ranges below. This is the return at the deadline, not the maximum excursion or first barrier touched. Use available price history, volume, volatility, trade flow and book history; missing or unverified fields are unknown, not zero. Forecast the price outcome before trading costs, not a trading action. SIDEWAYS means a small realized move, not uncertainty; express uncertainty across the outcome probabilities.",
            "criteria": dict(zip(BUCKETS, (
                "r < -30 basis points.", "-30 <= r < -15 basis points.", "-15 <= r < -5 basis points.",
                "-5 <= r <= 5 basis points.", "5 < r <= 15 basis points.", "15 < r <= 30 basis points.",
                "r > 30 basis points.")))}}


def bucket(r):
    if not number(r):
        raise ValueError("Endpoint return must be finite basis points")
    return ("DOWN_LARGE" if r < -30 else "DOWN_MEDIUM" if r < -15 else
            "DOWN_SMALL" if r < -5 else "SIDEWAYS" if r <= 5 else
            "UP_SMALL" if r <= 15 else "UP_MEDIUM" if r <= 30 else "UP_LARGE")


def endpoint_return(start, end):
    if not all(number(x) and x > 0 for x in (start, end)):
        raise ValueError("Midpoints must be positive USD/BTC")
    # Respect fixed bin boundaries for decimal exchange prices; binary division
    # otherwise turns an exact -15bp move into e.g. -15.000000000000568bp.
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(10000) * (Decimal(str(end)) / Decimal(str(start)) - 1))


@dataclass(frozen=True)
class DiagnosticConfig(Config):
    model: str = MODEL
    protocol_id: str = PROTOCOL
    horizons_s: tuple = (300,)
    cadence_s: float = 300
    sample_target: int = 500
    max_attempts: int = 1
    request_cap: int = 1000
    dollar_cap: float | None = None
    endpoint_max_age_s: float = 1
    schedule_lateness_s: float = 1
    execution_buffer_s: float = 8
    depth_history_gap_s: float = 15
    context_max_age_s: float = 60
    # Keep the compact state's original fast/top-5 book. Collect unaggregated
    # slow/top-20 on a second public subscription, excluded from both model arms.
    book_fast: bool = True
    fee_assumption_version: str = "legacy-paper-taker-4.5bp-slippage-1bp-v1"
    fee_source: str = "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees"

    def __post_init__(self):
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        base = {f.name: getattr(self, f.name) for f in fields(Config)}
        base["horizons_s"] = (1, 5, 10, 30, 60)
        Config(**base)
        frozen = {"model": MODEL, "protocol_id": PROTOCOL, "horizons_s": (300,), "cadence_s": 300,
            "warmup_s": 60, "max_attempts": 1, "max_entry_age_s": 3, "order_delay_s": .25,
            "entry_wait_s": 2, "max_book_age_s": 2, "endpoint_max_age_s": 1, "gap_s": 3,
            "max_exchange_lag_s": 3, "clock_skew_allowance_s": 2, "request_timeout_s": 4,
            "fee_bps": 4.5, "adverse_slippage_bps": 1, "target_notional_usd": 1000,
            "starting_equity_usd": 10000, "size_decimals": 5, "indicator_history_bars": 250,
            "indicator_interval": "1m", "indicator_max_age_s": 75, "rsi_period": 14,
            "macd_fast_period": 12, "macd_slow_period": 26, "macd_signal_period": 9,
            "execution_buffer_s": 8, "schedule_lateness_s": 1, "depth_history_gap_s": 15,
            "context_max_age_s": 60, "book_fast": True, "dollar_cap": None,
            "fee_assumption_version": "legacy-paper-taker-4.5bp-slippage-1bp-v1",
            "fee_source": "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees"}
        if any(getattr(self, k) != v for k, v in frozen.items()):
            raise ValueError("Changing frozen diagnostic definitions requires a new protocol")
        if (not isinstance(self.sample_target, int) or isinstance(self.sample_target, bool)
                or not 1 <= self.sample_target <= 10000 or self.request_cap != 2 * self.sample_target):
            raise ValueError("Predeclare 1-10000 scheduled snapshots and exactly two attempts per snapshot")


def configure(base, sample_target=500):
    return DiagnosticConfig(sample_target=sample_target, request_cap=2 * sample_target,
        **{k: getattr(base, k) for k in ("database", "port", "input_usd_per_million",
            "output_usd_per_million", "pricing_source", "pricing_checked")})


def pair_payloads(cfg, compact, candles):
    a = copy.deepcopy(compact)
    if (set(a.get("forecast_deadlines_unix_ms", {})) != {"300"}
            or a["forecast_deadlines_unix_ms"]["300"] != a["snapshot_unix_ms"] + 300000):
        raise ValueError("Snapshot deadline must be exactly snapshot + 300000ms")
    if any(k in a for k in ("candles_1m", "book_history", "trade_flow", "perpetual_context", "pnl", "memory")):
        raise ValueError("Initial compact arm contains an excluded feature")
    b = {**copy.deepcopy(a), "candles_1m": copy.deepcopy(candles)}
    return {arm: {"model": cfg.model, "state": canonical(state), "questions": questions()}
            for arm, state in (("A", a), ("B", b))}


def validate(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), str):
        raise ValueError("Missing resolved model identifier")
    answers = raw.get("answers")
    if not isinstance(answers, dict):
        raise ValueError("Missing typed answers")
    result = {}

    def answer(key, q):
        a = copy.deepcopy(answers.get(key))
        p = a.get("probabilities") if isinstance(a, dict) else None
        if (not isinstance(a, dict) or a.get("type") != "choice" or not isinstance(p, dict)
                or set(p) != set(q["criteria"]) or a.get("choice") not in p
                or not all(number(v) and 0 <= v <= 1 for v in p.values())):
            raise ValueError("Invalid Choice distribution: " + key)
        # Older responses round to 2 decimals. Preserve the original in raw;
        # normalize only for proper scores, recording the exact original sum.
        rounded = all(abs(v * 100 - round(v * 100)) < 1e-8 for v in p.values())
        total = sum(p.values())
        tolerance = .005 * len(p) + 1e-9 if rounded else .0001
        if total <= 0 or abs(total - 1) > tolerance or p[a["choice"]] + 1e-9 < max(p.values()):
            raise ValueError("Invalid Choice probability sum or maximum: " + key)
        if not number(a.get("confidence")) or not 0 <= a["confidence"] <= 1:
            raise ValueError("Invalid Choice confidence")
        a["probability_sum_as_returned"] = total
        a["scoring_probabilities"] = {k: v / total for k, v in p.items()}
        return a

    result["direction_300s"] = answer("direction_300s", questions()["direction_300s"])
    try:
        result["return_bucket_300s"] = answer("return_bucket_300s", questions()["return_bucket_300s"])
    except (ValueError, TypeError, KeyError) as exc:
        # A malformed secondary answer cannot gate an otherwise valid primary
        # direction. It is a separately counted missing shadow score.
        result["return_bucket_300s"] = None
        result["shadow_error"] = str(exc)
    return result


def specification():
    return {"protocol_id": PROTOCOL, "reducer_version": 9, "model": MODEL, "questions": questions(),
        "arms": {"A": "Frozen existing compact feature set with explicit missing-data status",
                 "B": "Byte-identical A state plus candles_1m: exactly 250 fully closed received OHLCV rows"},
        "schedule": "500 scheduled snapshots by default; 60s warmup per explicit session segment, then every 300s; skipped and invalid slots consume target; no automatic extension. Paused intervals are not scheduled.",
        "endpoint": "Latest accepted fast/top-5 book already received at or before t0+300; receipt age <=1s, exchange lag <=3s with <=2s forward clock allowance. Unknown if absent. First fresh later fast quote within 8s is a separate sensitivity result.",
        "execution": "Fixed intended $1000 at 1x, BTC size floored to 5 decimals at snapshot midpoint. First accepted book after ready+0.25s, from fast/5 or slow/20 with receipt age <=2s. Entry expires ready+2s. Response age >3s makes that arm ineligible. Exit first available fresh book at or after original t0+300+0.25s, no price filter. One position per system per timing scenario.",
        "controls": "Cash; always UP; always DOWN; original sign of 5-minute completed-candle close return (zero abstains). Operational control readiness=actual frozen-state processing time, never earlier than t0; model readiness=own response. Common readiness=max(A,B responses), both valid and timely. Scenarios are alternative comparisons, never summed.",
        "fees": "Frozen paper assumption 4.5bp per side; not verified account pricing. Spread/depth and 1bp adverse slippage per side are embedded in fills and never deducted twice.",
        "funding": "Each crossed UTC hour: signed BTC size * received pre-hour oracle * historical hourly rate. Oracle age <=60s; missing rate/oracle leaves net result unknown. Context is never added to these model arms.",
        "api_cost": "Actual usage times frozen estimated token prices, once globally per request; each arm bears its own request including the shadow question, invalid/no-trade/late calls. Same cost referenced separately in each alternative timing scenario, not added across scenarios. Missing usage stays unknown. Missing/invalid shadow answers do not gate a valid primary direction.",
        "trade_identity": "Hyperliquid (block time, coin, tid); tid alone and price/size are not unique. Discard and dedupe entire first trade frame in each connection epoch; do not count bootstrap as new flow.",
        "signed_flow": "Unverified in this version: archive raw side codes; signed quantities and imbalance remain null. No inference from B/A names.",
        "book_history": "Unaggregated fast/top5 and slow/top20 collected separately; depth=sum(price*BTC size), imbalance=(bidDepth-askDepth)/(bidDepth+askDepth). Receipt-time, piecewise-constant time weighting over 15/60s, capped by feed-specific gap limit (3s/15s). Incomplete windows return null with coverage. Top20 is not full-book depth.",
        "trade_windows": "15/60/300s receipt-time windows, only exchange events within that same trailing wall-time window and received before cutoff. Count, sum(px*sz), VWAP=sum(px*sz)/sum(sz); VWAP null if zero quantity. Full observed subscription coverage with zero trades is zero count/notional, missing coverage is null.",
        "perpetual_context": "Current OI (BTC), funding rate (fraction/hour), mark/oracle (USD/BTC). OI change=100*(OI_now/OI_before-1), only 5/15m real continuous received history; basis=10000*(mark/oracle-1). Optional extras excluded from A and B.",
        "flat_policy": "Exact start==endpoint is FLAT, separately counted and not assigned UP/DOWN or removed from total scheduled counts. Binary accuracy denominator=nonflat known forecasts, explicit alongside flats and missing.",
        "base_rate": "Frozen before campaign, only prior LIVE development intervals; endpoint re-scored with the 1s primary policy; chronological 300s thinning per source session; Laplace add-one across 7 fixed bins. No prior observations means unavailable, never fitted on diagnostic results.",
        "uncertainty": "Descriptive paired effects with UTC-day and explicit-session segment block bootstrap (seed 913, 2000 resamples), at least 5 nonempty blocks per reported interval; otherwise insufficient coverage. Nonoverlap does not imply independence.",
        "sources": {"typesafe_api": "https://docs.typesafe.ai/api", "choice": "https://docs.typesafe.ai/primitives/choice",
            "state": "https://docs.typesafe.ai/concepts/state", "models": "https://docs.typesafe.ai/models",
            "cookbook": "https://docs.typesafe.ai/cookbooks/parallel_questions",
            "subscriptions": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/websocket/subscriptions",
            "info": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint",
            "perpetuals": "https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals",
            "funding": "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/funding",
            "fees": "https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees"}}
