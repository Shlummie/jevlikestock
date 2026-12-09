"""Three Jev-dependent rule families; the four-rule protocol stays replayable."""
from dataclasses import dataclass, fields
from . import rules as archived
from .rules import HORIZONS, candle_fixture, payload, questions, validate

PROTOCOL = "jev-btc-jev-rules-10m-v1"
FAMILIES = {name: label for name, label in archived.FAMILIES.items() if name != "breakout"}


@dataclass(frozen=True)
class JevRulesConfig(archived.RulesConfig):
    protocol_id: str = PROTOCOL

    def __post_init__(self):
        if self.protocol_id != PROTOCOL:
            raise ValueError("Changing a frozen rule requires a new protocol identity")
        object.__setattr__(self, "horizons_s", tuple(self.horizons_s))
        previous = {f.name: getattr(self, f.name) for f in fields(archived.RulesConfig)}
        previous["protocol_id"] = archived.PROTOCOL
        archived.RulesConfig(**previous)


def configure(base):
    return JevRulesConfig(**{k: getattr(base, k) for k in ("database", "port", "input_usd_per_million",
        "output_usd_per_million", "pricing_source", "pricing_checked")})


def variants():
    return {f"{family}_{h}s": {"family": family, "horizon": h, "sizing": "fixed_1x", "model_dependent": True}
            for family in FAMILIES for h in HORIZONS}


def fixture_answer(index, snapshot):
    result = archived.fixture_answer(index, snapshot)
    result["model"] = "DEMO FIXTURE - Jev rules"
    return result


def specification():
    result = archived.specification()
    result.update(protocol_id=PROTOCOL, reducer_version=7, families=dict(FAMILIES), accounts=9)
    result["rules"] = {k: v for k, v in result["rules"].items() if k in FAMILIES}
    result.pop("breakout_timing")
    result["costs"] = result["costs"].replace("Breakout and cash allocate zero API expense.", "Cash allocates zero API expense.")
    result["entry_timing"] = "All trading accounts require a valid Jev response; no entries at request dispatch."
    result["state"] = "The same market summaries and twelve questions, with the retired breakout_direction signal omitted."
    result["carry"] = "Balances and uncertainty carry by account and feed from this protocol or its four-rule predecessor. Retired accounts are excluded. No automatic repeat."
    return result
