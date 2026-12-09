"""Frozen ten-minute protocol and its three shared TypeSafe Choice questions."""
from dataclasses import dataclass, fields
import copy
import math
from .config import Config, canonical
from .jev import number, usage_from

PROTOCOL = "jev-btc-confidence-leverage-10m-v1"
HORIZONS = (60, 180, 300)
FILTERS = ("all", "c080")
SIZING = ("fixed_1x", "fixed_5x", "fixed_10x", "confidence_1_5_10x")


def calendar(h):
    return tuple(t for t in range(65, 600, h + 5) if t + h + 8 <= 600)


def variants():
    return {f"{family}_{h}s_{gate}_{size}": {"horizon": h, "filter": gate, "sizing": size,
            "family": family, "model_dependent": family == "jev" or gate == "c080"}
            for family in ("jev", "momentum") for h in HORIZONS for gate in FILTERS
            for size in (SIZING if family == "jev" else ("fixed_1x",))}


def leverage(size, confidence):
    if size == "confidence_1_5_10x":
        return 10 if confidence >= .9 else 5 if confidence >= .8 else 1
    return {"fixed_1x": 1, "fixed_5x": 5, "fixed_10x": 10}[size]


@dataclass(frozen=True)
class ExperimentConfig(Config):
    horizons_s: tuple = HORIZONS
    cadence_s: float = 5
    max_attempts: int = 1
    request_cap: int = 120
    dollar_cap: float = .25
    duration_s: int = 600
    collateral_usd: float = 1000
    mark_timeout_s: float = 10
    retire_drawdown_fraction: float = .2
    protocol_id: str = PROTOCOL

    def __post_init__(self):
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        legacy = {f.name: getattr(self, f.name) for f in fields(Config)}
        legacy["horizons_s"] = (1, 5, 10, 30, 60)
        Config(**legacy)
        fixed = {"horizons_s": HORIZONS, "cadence_s": 5, "max_attempts": 1, "request_cap": 120,
                 "duration_s": 600, "collateral_usd": 1000, "warmup_s": 60, "dollar_cap": .25,
                 "fee_bps": 4.5, "adverse_slippage_bps": 1, "order_delay_s": .25,
                 "request_timeout_s": 4, "request_cost_reserve_usd": .01, "protocol_id": PROTOCOL,
                 "mark_timeout_s": 10, "retire_drawdown_fraction": .2,
                 "starting_equity_usd": 10000, "target_notional_usd": 1000, "max_book_age_s": 2,
                 "max_exchange_lag_s": 3, "clock_skew_allowance_s": 2, "max_entry_age_s": 3,
                 "entry_wait_s": 2, "gap_s": 3, "stop_grace_s": 8, "indicator_max_age_s": 75,
                 "indicator_history_bars": 250, "rsi_period": 14, "macd_fast_period": 12,
                 "macd_slow_period": 26, "macd_signal_period": 9, "book_fast": True}
        if any(getattr(self, k) != v for k, v in fixed.items()):
            raise ValueError("Changing a frozen experiment rule requires a new protocol identity")


def configure(base):
    # Legacy configuration remains intact. Only local storage/port and explicit
    # provider pricing are inherited; experiment rules are fixed by this protocol.
    return ExperimentConfig(**{k: getattr(base, k) for k in ("database", "port", "input_usd_per_million",
        "output_usd_per_million", "pricing_source", "pricing_checked")})


def questions():
    return {f"direction_{h}s": {"type": "choice", "instructions":
        f"Using only this received snapshot, make a forced UP or DOWN directional forecast for the BTC perpetual midpoint over a {h}-second horizon. "
        f"Compare its expected level at forecast_deadlines_unix_ms.{h} to mid_usd at snapshot_unix_ms. "
        "Use the received book, trailing returns, volume, volatility and technical_indicators.rsi and technical_indicators.macd; their periods and ages are supplied. "
        "Choose the more plausible direction even with weak evidence or a small expected move. This question forecasts raw direction. "
        "Do not require the move to cover trading or API costs and do not judge profitability. "
        "If the two directions are exactly tied, choose UP while retaining the uncertainty in the probabilities.",
        "criteria": {"UP": f"An upward midpoint move by the {h}-second deadline is the better directional forecast; also the declared exact-tie choice.",
                     "DOWN": f"A downward midpoint move by the {h}-second deadline is the better directional forecast."}}
        for h in HORIZONS}


def payload(cfg, snapshot):
    # Opportunity calendars and risk/account state stay in code, outside inference.
    state = {k: v for k, v in snapshot.items() if not k.startswith("_")}
    return {"model": cfg.model, "state": canonical(state), "questions": questions()}


def validate(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), str) or not raw["model"]:
        raise ValueError("Missing returned model identifier")
    answers = raw.get("answers")
    if not isinstance(answers, dict) or set(answers) != {f"direction_{h}s" for h in HORIZONS}:
        raise ValueError("Expected exactly three direction answers: 60, 180, 300 seconds")
    for key, a in answers.items():
        if not isinstance(a, dict) or a.get("type") != "choice" or a.get("choice") not in ("UP", "DOWN"):
            raise ValueError("Invalid Choice answer: " + key)
        p = a.get("probabilities")
        if not isinstance(p, dict) or set(p) != {"UP", "DOWN"} or not all(number(v) and 0 <= v <= 1 for v in p.values()):
            raise ValueError("Invalid probabilities: " + key)
        rounded = all(abs(v * 100 - round(v * 100)) < 1e-8 for v in p.values())
        if abs(sum(p.values()) - 1) > (.010000001 if rounded else .0001):
            raise ValueError("Invalid distribution: " + key)
        if p[a["choice"]] + 1e-8 < max(p.values()):
            raise ValueError("Choice is not a probability maximum: " + key)
        if p["UP"] == p["DOWN"] and a["choice"] != "UP":
            raise ValueError("Exact tie must use the frozen UP tie-break")
        if not number(a.get("confidence")) or not 0 <= a["confidence"] <= 1:
            raise ValueError("Invalid raw confidence: " + key)
    if "usage" in raw and usage_from(raw) is None:
        raise ValueError("Malformed numeric usage")
    return copy.deepcopy(answers)


def fixture_answer(index):
    confidence = (.65, .85, .95)[index % 3]
    choice = "UP" if index % 2 == 0 else "DOWN"
    return {"model": "DEMO FIXTURE - ten-minute protocol", "answers": {
        f"direction_{h}s": {"type": "choice", "choice": choice, "confidence": confidence,
            "probabilities": {label: .9 if label == choice else .1 for label in ("UP", "DOWN")}}
        for h in HORIZONS}, "usage": {"input_tokens": 1800, "output_tokens": 0}}
