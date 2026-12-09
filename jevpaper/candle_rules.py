"""Jev rules with all 250 completed one-minute OHLCV candles in every request."""
from dataclasses import dataclass, fields
from . import jev_rules as previous
from .config import canonical
from .jev_rules import FAMILIES, HORIZONS, variants, validate

PROTOCOL = "jev-btc-jev-rules-250-candles-10m-v1"


@dataclass(frozen=True)
class CandleRulesConfig(previous.JevRulesConfig):
    protocol_id: str = PROTOCOL

    def __post_init__(self):
        if self.protocol_id != PROTOCOL:
            raise ValueError("Changing a frozen rule requires a new protocol identity")
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        base = {f.name: getattr(self, f.name) for f in fields(previous.JevRulesConfig)}
        base["protocol_id"] = previous.PROTOCOL
        previous.JevRulesConfig(**base)


def configure(base):
    return CandleRulesConfig(**{k: getattr(base, k) for k in ("database", "port", "input_usd_per_million",
        "output_usd_per_million", "pricing_source", "pricing_checked")})


def questions():
    result = previous.questions()
    for q in result.values():
        q["instructions"] += (" Also use `candles_1m.rows`: all 250 completed one-minute OHLCV candles, "
                              "oldest first, with field meanings in `candles_1m.columns`. No unfinished or future candle is included.")
    return result


def payload(cfg, snapshot):
    return {"model": cfg.model, "state": canonical({k: v for k, v in snapshot.items() if not k.startswith("_")}),
            "questions": questions()}


def candle_fixture(wall, bars=250):
    source = previous.candle_fixture(wall, bars + 1)
    result = []
    for prior, row in zip(source, source[1:]):
        opened, close = prior["c"], row["c"]
        result.append({**row, "o": opened, "h": max(row["h"], opened), "l": min(row["l"], opened),
                       "v": 1.0 + row["t"] // 60000 % 7, "n": 100 + row["t"] // 60000 % 50})
    return result


def fixture_answer(index, snapshot):
    result = previous.fixture_answer(index, snapshot)
    result["model"] = "DEMO FIXTURE - Jev with 250 candles"
    return result


def specification():
    result = previous.specification()
    result.update(protocol_id=PROTOCOL, reducer_version=8, questions=questions())
    result["state"] = ("Every request includes candles_1m with exactly 250 consecutive received, completed "
                       "one-minute OHLCV candles and trade counts, oldest first. Numeric rows use explicit column names. "
                       "Existing market summaries, RSI/MACD and position state remain included. Invalid or stale history blocks calls.")
    result["carry"] = "Balances and uncertainty carry by account and feed from this protocol, Jev-rules v1, or its four-rule predecessor. No automatic repeat."
    return result
