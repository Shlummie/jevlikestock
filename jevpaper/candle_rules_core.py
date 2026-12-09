"""Version 8 adds complete OHLCV history without changing the trading rules."""
from . import candle_rules
from .candles import CandleIndicators
from .config import digest
from .jev_rules_core import JevRulesCore


class CandleRulesCore(JevRulesCore):
    reducer_version = 8

    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None, carry=None):
        super().__init__(config, session_id, mode, source, balances, carry)
        self.indicators = CandleIndicators(config, self.indicators.source)
        self.prompt_identity = digest(candle_rules.questions())

    def make_snapshot(self):
        snapshot = super().make_snapshot()
        if snapshot is not None:
            candles = self.indicators.history_snapshot(self.now, self.wall)
            if candles is None:
                return None
            snapshot["candles_1m"] = candles
        return snapshot

    def view(self):
        view = super().view()
        view.update(reducer_version=8, protocol_id=candle_rules.PROTOCOL)
        return view
