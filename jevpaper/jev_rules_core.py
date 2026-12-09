"""Version 7: remove independent breakout entries, retain the Jev rule behavior."""
from . import jev_rules
from .core_v1 import Core as LifecycleCore
from .rules_core import RulesCore


class JevRulesCore(RulesCore):
    reducer_version = 7

    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None, carry=None):
        super().__init__(config, session_id, mode, source, balances, carry)
        self.variants = jev_rules.variants()
        self.portfolios = {name: self.portfolios[name] for name in [*self.variants, "cash"]}

    def make_snapshot(self):
        snapshot = super().make_snapshot()
        if snapshot is not None:
            snapshot["rule_features"].pop("breakout_direction", None)
        return snapshot

    def _request(self, data):
        if data["id"] in self.requests:
            return
        LifecycleCore._request(self, data)
        slot = self.requests[data["id"]]["snapshot"].get("_scheduled_elapsed_s")
        if self.last_request_slot is None or slot != self.last_request_slot + self.cfg.cadence_s:
            self.exit_streaks.clear()
        self.last_request_slot = slot

    def view(self):
        view = super().view()
        view.update(reducer_version=7, protocol_id=jev_rules.PROTOCOL)
        return view
