"""Frozen four-rule protocol; judgments are separate from execution rules."""
from dataclasses import dataclass, fields
import copy
import math
from .config import canonical
from .experiment import ExperimentConfig, HORIZONS, PROTOCOL as OLD_PROTOCOL
from .jev import number, usage_from

PROTOCOL = "jev-btc-four-rules-10m-v1"
FAMILIES = {
    "selective": "Selective entry",
    "signal_exit": "Selective + signal exit",
    "breakout": "Breakout continuation",
    "reversal": "Overreaction reversal",
}


@dataclass(frozen=True)
class RulesConfig(ExperimentConfig):
    protocol_id: str = PROTOCOL
    target_fraction: float = .003
    stop_fraction: float = .0015
    target_probability: float = .70
    volume_multiple: float = 1.5
    reversal_fraction: float = .003
    extreme_quiet_s: int = 10
    exit_confirmations: int = 2
    last_model_slot_s: int = 585

    def __post_init__(self):
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        base = {f.name: getattr(self, f.name) for f in fields(ExperimentConfig)}
        base["protocol_id"] = OLD_PROTOCOL
        ExperimentConfig(**base)
        frozen = {"protocol_id": PROTOCOL, "target_fraction": .003, "stop_fraction": .0015,
                  "target_probability": .7, "volume_multiple": 1.5, "reversal_fraction": .003,
                  "extreme_quiet_s": 10, "exit_confirmations": 2, "last_model_slot_s": 585}
        if any(getattr(self, k) != v for k, v in frozen.items()):
            raise ValueError("Changing a frozen rule requires a new protocol identity")


def configure(base):
    return RulesConfig(**{k: getattr(base, k) for k in ("database", "port", "input_usd_per_million",
        "output_usd_per_million", "pricing_source", "pricing_checked")})


def variants():
    return {f"{family}_{h}s": {"family": family, "horizon": h, "sizing": "fixed_1x",
            "model_dependent": family != "breakout"}
            for family in FAMILIES for h in HORIZONS}


def questions():
    result = {}
    for h in HORIZONS:
        for side in ("LONG", "SHORT"):
            result[f"target_{side.lower()}_{h}s"] = {"type": "choice", "instructions":
                f"Using this received BTC snapshot, forecast the first midpoint barrier outcome for a hypothetical {side} held for at most {h} seconds from snapshot_unix_ms. "
                f"The starting midpoint is mid_usd, the favorable target is a 0.30% move in the {side} direction and the adverse stop is 0.15% in the opposite direction. "
                f"The original deadline is forecast_deadlines_unix_ms.{h}. Consider the received book, returns, volume, volatility and technical indicators. "
                "Return probabilities for these mutually exclusive first-touch events. This forecasts gross price barriers, before fees, spread and slippage. "
                "NEITHER means neither barrier is touched within the horizon. A later target after the stop is STOP_FIRST. Do not use confidence as a substitute for event probability.",
                "criteria": {"TARGET_FIRST": "The favorable 0.30% barrier is touched before the adverse 0.15% barrier and no later than the original deadline.",
                             "STOP_FIRST": "The adverse 0.15% barrier is touched first, no later than the original deadline.",
                             "NEITHER": "Neither barrier is touched by the original deadline."}}
        result[f"direction_{h}s"] = {"type": "choice", "instructions":
            f"Using only this received BTC snapshot, which direction is more likely for the midpoint over the next {h} seconds, from mid_usd at snapshot_unix_ms to forecast_deadlines_unix_ms.{h}? "
            "Use the trailing returns, book, volume, volatility and technical indicators. This is a directional forecast before costs; retain uncertainty in the probabilities.",
            "criteria": {"UP": "The midpoint is more likely to rise.", "DOWN": "The midpoint is more likely to fall."}}
        result[f"exit_{h}s"] = {"type": "choice", "instructions":
            f"Evaluate only the actual open position in signal_positions.{h}. If it is null, choose NO_POSITION. "
            "Otherwise compare closing it at the currently executable quote, including the new exit fee and slippage, with continuing this SAME position until its existing target, stop, or ORIGINAL deadline. "
            "Use its direction, remaining seconds, target/stop prices, executable close value and fresh market evidence. Choose EXIT when closing now has the better expected incremental outcome; choose HOLD when continuation is at least as good. "
            "Entry fees and already incurred losses are sunk costs. Do not require a recovery to break-even or extend its original horizon. NO_POSITION is invalid for an existing position.",
            "criteria": {"HOLD": "Continuing the existing bracket and remaining original horizon has at least as good an expected incremental outcome as closing now.",
                         "EXIT": "Closing now has the better expected incremental outcome after future execution costs.",
                         "NO_POSITION": "The referenced position is null; there is no position to assess."}}
    return result


def payload(cfg, snapshot):
    return {"model": cfg.model, "state": canonical({k: v for k, v in snapshot.items() if not k.startswith("_")}),
            "questions": questions()}


def validate(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), str) or not raw["model"]:
        raise ValueError("Missing returned model identifier")
    answers, expected = raw.get("answers"), questions()
    if not isinstance(answers, dict) or set(answers) != set(expected):
        raise ValueError("Expected all twelve target, direction and exit answers")
    for key, answer in answers.items():
        labels = set(expected[key]["criteria"])
        if not isinstance(answer, dict) or answer.get("type") != "choice" or answer.get("choice") not in labels:
            raise ValueError("Invalid Choice answer: " + key)
        probs = answer.get("probabilities")
        if not isinstance(probs, dict) or set(probs) != labels or not all(number(v) and 0 <= v <= 1 for v in probs.values()):
            raise ValueError("Invalid probabilities: " + key)
        rounded = all(abs(v * 100 - round(v * 100)) < 1e-8 for v in probs.values())
        if abs(sum(probs.values()) - 1) > (.015000001 if rounded else .0001):
            raise ValueError("Invalid probability distribution: " + key)
        if probs[answer["choice"]] + 1e-8 < max(probs.values()):
            raise ValueError("Choice is not a probability maximum: " + key)
        if not number(answer.get("confidence")) or not 0 <= answer["confidence"] <= 1:
            raise ValueError("Invalid raw confidence: " + key)
    if "usage" in raw and usage_from(raw) is None:
        raise ValueError("Malformed numeric usage")
    return copy.deepcopy(answers)


def strict_choice(answer):
    if not answer:
        return None
    p = answer["probabilities"]
    winners = [k for k, v in p.items() if v == max(p.values())]
    return winners[0] if len(winners) == 1 else None


def feature_rules(market, now, wall, candle_ranges, cfg):
    """Only receipts already present at this snapshot; no exchange-time lookahead."""
    b = market.book
    books = [x for x in market.books if x.at <= now and x.wall <= wall and x.seq <= b.seq]
    prior5 = [x for x in books if x.at <= now - 5 and now - 5 - x.at <= cfg.gap_s]
    prior60 = [x for x in books if x.at <= now - 60 and now - 60 - x.at <= cfg.gap_s]
    candles = [c for c in candle_ranges if c["T"] + 1 <= wall * 1000][-3:]
    valid_bars = (len(candles) == 3 and wall - (candles[-1]["T"] + 1) / 1000 <= cfg.indicator_max_age_s
                  and all(y["t"] - x["t"] == 60000 for x, y in zip(candles, candles[1:])))
    volume = [0.0, 0.0]
    for t in market.trades:
        if t["at"] <= now and t["wall"] <= wall and t["seq"] <= b.seq and t["exchange_ms"] <= b.exchange_ms:
            if now - 30 < t["at"] <= now:
                volume[0] += t["qty"]
            elif now - 60 < t["at"] <= now - 30:
                volume[1] += t["qty"]
    high = max(c["h"] for c in candles) if valid_bars else None
    low = min(c["l"] for c in candles) if valid_bars else None
    breakout = None
    if valid_bars and prior5 and volume[1] > 0 and volume[0] >= cfg.volume_multiple * volume[1]:
        breakout = "LONG" if prior5[-1].mid <= high < b.mid else "SHORT" if b.mid < low <= prior5[-1].mid else None
    move = (b.mid / prior60[-1].mid - 1) if prior60 else None
    reversal, extreme, quiet = None, None, None
    trailing = [x for x in books if now - 60 <= x.at <= now]
    if move is not None and abs(move) >= cfg.reversal_fraction and trailing:
        extreme = (max if move > 0 else min)(x.mid for x in trailing)
        attained = next(x.at for x in trailing if x.mid == extreme)
        quiet = now - attained
        if quiet >= cfg.extreme_quiet_s:
            reversal = "SHORT" if move > 0 else "LONG"
    return {"completed_3m_range_high": high, "completed_3m_range_low": low,
            "range_candle_end_ms": candles[-1]["T"] + 1 if valid_bars else None,
            "volume_recent_30s_btc": volume[0], "volume_previous_30s_btc": volume[1],
            "volume_ratio": volume[0] / volume[1] if volume[1] else None,
            "breakout_direction": breakout, "return_60s_bps": None if move is None else move * 10000,
            "extreme_60s_mid": extreme, "seconds_without_new_extreme": quiet, "reversal_direction": reversal}


def candle_fixture(wall, bars=250):
    from .fixture import candle_fixture as original
    return [{**c, "h": float(c["c"]) * 1.0001, "l": float(c["c"]) * .9999} for c in original(wall, bars)]


def fixture_answer(index, snapshot):
    answers = {}
    for key, q in questions().items():
        if key.startswith("target_"):
            choice = "TARGET_FIRST" if ("long" in key) == (index % 2 == 0) else "STOP_FIRST"
            probs = {k: .76 if k == choice else .12 for k in q["criteria"]}
        elif key.startswith("direction_"):
            choice = "UP" if index % 2 == 0 else "DOWN"
            probs = {k: .8 if k == choice else .2 for k in q["criteria"]}
        else:
            h = key.split("_")[1][:-1]
            choice = ("EXIT" if index % 4 in (2, 3) else "HOLD") if snapshot.get("signal_positions", {}).get(h) else "NO_POSITION"
            probs = {k: .8 if k == choice else .1 for k in q["criteria"]}
        answers[key] = {"type": "choice", "choice": choice, "confidence": .8, "probabilities": probs}
    return {"model": "DEMO FIXTURE - four rules", "answers": answers, "usage": {"input_tokens": 5000, "output_tokens": 0}}


def specification():
    return {"protocol_id": PROTOCOL, "reducer_version": 6, "duration_s": 600, "warmup_s": 60,
        "horizons_s": list(HORIZONS), "families": FAMILIES, "accounts": 12, "cash_controls": 1,
        "entry_slots": "Every 5 seconds from 65; snapshot time + horizon + 8 seconds must fit within 600 seconds.",
        "model_slots": list(range(60, 586, 5)), "last_entry_slots": {str(h): 590 - h for h in HORIZONS},
        "rules": {"selective": "One and only one side has raw TARGET_FIRST probability >= 0.70.",
            "signal_exit": "Same paired entry; additionally exit on two consecutive 5-second EXIT judgments for the same position. Ties, invalid responses and skipped slots reset confirmation.",
            "breakout": "Cross the previous three completed 1m candles' high/low from the midpoint 5 seconds earlier, with recent 30s volume >= 1.5 times the preceding 30s (which must be positive).",
            "reversal": "Absolute 60s midpoint move >= 0.30%, no new trailing extreme for >= 10s, and strict Jev directional preference for fading that move."},
        "execution": "Fixed $1000 intended notional, 1x, one position/account. Target +0.30% and stop -0.15% from filled-entry midpoint. 250ms delayed orders use future full executable depth; barriers do not guarantee fill price. Original snapshot horizon is never extended.",
        "pairing": "Both selective accounts must be flat and eligible before a shared entry. An early-exit account waits for its partner. Actual entry fills are checked before paired P&L comparison.",
        "forecast_scoring": "Targets and stops anchored to snapshot midpoint. Earliest observed fresh-book touch by original horizon; missing paths are unknown. Overlapping forecasts are not independent samples.",
        "costs": "4.5bps fee/side, 1bp adverse slippage/side, actual book crossing/depth and public funding. Full shared API stream expense per model-dependent standalone comparison; once in actual spend. Breakout and cash allocate zero API expense.",
        "breakout_timing": "Deterministic entry evaluated at snapshot receipt, independent of model response; model-dependent entries include actual inference latency.",
        "carry": "Balances and uncertainty carry only across this protocol and same feed. No automatic repeat.",
        "questions": questions()}
