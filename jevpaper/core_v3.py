"""Five paper experiments with causal RSI/MACD. Older reducers remain frozen."""
from __future__ import annotations
import copy
import math
import statistics
from .config_v3 import HORIZONS
from .core_v1 import Core as LifecycleCore
from .jev_v3 import usage_from, validate
from .simulator import Portfolio
from .indicators import Indicators


def account_name(horizon, strategy="jev"):
    return f"{strategy}_{horizon}s"


class Core(LifecycleCore):
    reducer_version = 3

    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None):
        super().__init__(config, session_id, mode, source, balances)
        names = [account_name(h, strategy) for strategy in ("jev", "momentum") for h in HORIZONS]
        self.portfolios = {name: Portfolio(name, (balances or {}).get(name, config.starting_equity_usd))
                           for name in names + ["buy_hold", "cash"]}
        self.horizon_reasons = {str(h): "Collecting fresh history" for h in HORIZONS}
        self.horizon_expired = {str(h): 0 for h in HORIZONS}
        self.rounded_responses = 0
        self.indicators = Indicators(config, "DEMO FIXTURE synthetic 1m candles" if source == "DEMO FIXTURE"
                                     else "Hyperliquid BTC perpetual public candleSnapshot")

    def apply(self, event):
        if event["id"] not in self.seen and event["at"] >= self.now and event["kind"] == "candle_history":
            self.indicators.ingest(event["data"].get("candles"), event["at"], event["wall"])
        return super().apply(event)

    def available(self):
        reason = super().available()
        if reason:
            return reason
        indicators = self.indicators.snapshot(self.now, self.wall)
        if indicators["status"] != "ready":
            return indicators["reason"]
        return None

    def allocated_api_cost(self, name):
        # Equal allocation is a convention: usage is returned per batch.
        return self.api_cost / len(HORIZONS) if name.startswith("jev_") else 0.0

    def make_snapshot(self):
        indicators = self.indicators.snapshot(self.now, self.wall)
        if indicators["status"] != "ready":
            return None
        equities = [p.equity() - self.allocated_api_cost(n) for n, p in self.portfolios.items() if n.startswith("jev_")]
        latency = statistics.median(self.latencies[-60:]) if self.latencies else None
        snapshot = self.market.features(self.now, self.wall, max(equities), latency, self.seq)
        if snapshot:
            snapshot["paper_horizons_s"] = list(HORIZONS)
            snapshot["minimum_remaining_exposure_s"] = self.cfg.minimum_holding_s
            snapshot["technical_indicators"] = indicators
        return snapshot

    def _intent(self, name, choice, req, horizon):
        p = self.portfolios[name]
        if choice == "NO_TRADE":
            return "Jev selected NO_TRADE" if name.startswith("jev_") else "Momentum is zero"
        if p.position:
            return "Already holding; choice recorded without stacking or extending the deadline"
        if p.pending:
            return "An entry is already pending"
        snapshot = req["snapshot"]
        budget = min(self.cfg.target_notional_usd, max(0, p.equity() - self.allocated_api_cost(name)))
        qty = math.floor(budget / snapshot["mid_usd"] /
                         (1 + (self.cfg.fee_bps + self.cfg.adverse_slippage_bps) / 10000) *
                         10 ** self.cfg.size_decimals) / 10 ** self.cfg.size_decimals
        submitted = p.intent(f"{req['group_id']}:{name}", choice, qty, self.now, self.wall,
                             req["t0"] + horizon, req["t0_wall"] + horizon, self.cfg, self.emit)
        return "Waiting for a fresh book after order arrival" if submitted else "Insufficient available paper equity"

    def _response(self, data):
        req = self.requests.get(data["request_id"])
        if not req or req["response"] is not None:
            return
        req["response"] = copy.deepcopy(data)
        latency = self.now - req["start_at"]
        self.latencies.append(latency)
        raw = data.get("raw")
        usage = usage_from(raw)
        cost = 0.0 if self.source == "DEMO FIXTURE" else None
        if self.source != "DEMO FIXTURE":
            if usage:
                self.input_tokens += usage["input_tokens"]
                self.output_tokens += usage["output_tokens"]
                if self.cfg.pricing_known:
                    cost = (usage["input_tokens"] * self.cfg.input_usd_per_million +
                            usage["output_tokens"] * self.cfg.output_usd_per_million) / 1e6
            if cost is None:
                self.unknown_usage_calls += 1
        if cost is not None:
            self.api_cost += cost
        self.emit("api_cost", req["id"], {"request_id": req["id"], "usage": usage, "cost_usd": cost,
                  "cost_status": "fixture: no billing" if self.source == "DEMO FIXTURE" else
                  "estimated at published configurable price" if cost is not None else "unknown",
                  "allocation": "20% to each Jev horizon, including NO_TRADE and holding calls; benchmarks pay no API cost",
                  "allocation_per_horizon_usd": cost / len(HORIZONS) if cost is not None else None})
        self.emit("api_response", req["id"], {**data, "latency_s": latency,
                  "start_at": req["start_at"], "start_wall": req["start_wall"],
                  "end_at": self.now, "end_wall": self.wall, "requested_model": self.cfg.model})
        error, answers = None, {}
        if data.get("http_status") != 200:
            error = data.get("error") or "Unsuccessful HTTP response"
            self.errors += 1
            if data.get("http_status") in (401, 403):
                self.auth_failed = True
        else:
            try:
                answers = validate(raw)
                self.returned_models.add(raw["model"])
                if any(abs(sum(a["probabilities"].values()) - 1) > 1e-4 for a in answers.values()):
                    self.rounded_responses += 1
            except (ValueError, TypeError) as exc:
                error = str(exc)
                self.errors += 1
        common_reason = error or self.available()
        if self.paused:
            common_reason = common_reason or "New entries paused; existing exits remain active"
        timings, outcomes = {}, {}
        any_eligible = False
        for h in HORIZONS:
            key, deadline = str(h), req["t0"] + h
            timings[key] = "expired" if self.now >= deadline else "received before deadline"
            reason = common_reason
            if self.now >= deadline:
                reason = reason or "Expired: response arrived after this horizon's original deadline"
                self.horizon_expired[key] += 1
            elif self.now - req["t0"] > self.cfg.max_entry_age_s:
                reason = reason or "Stale snapshot: maximum entry age exceeded"
                self.horizon_expired[key] += 1
            elif self.now + self.cfg.order_delay_s + self.cfg.minimum_holding_s >= deadline:
                reason = reason or "Insufficient time for entry delay before this horizon's deadline"
                self.horizon_expired[key] += 1
            action = answers.get(f"action_{h}s", {}).get("choice")
            if not reason:
                any_eligible = True
                reason = self._intent(account_name(h), action, req, h)
                ret = req["snapshot"]["returns_bps"][key]
                momentum = "LONG" if ret > 0 else "SHORT" if ret < 0 else "NO_TRADE"
                self._intent(account_name(h, "momentum"), momentum, req, h)
            outcomes[key] = {"choice": action, "reason": reason, "deadline": deadline,
                             "deadline_wall": req["t0_wall"] + h}
            self.horizon_reasons[key] = reason
        if any_eligible and not self.portfolios["buy_hold"].entered_hold:
            self._intent("buy_hold", "LONG", req, 1e30)
        self.expired = sum(self.horizon_expired.values())
        if answers:
            self.latest_answers = {f"action_{h}s": {**answers[f"action_{h}s"], "timing": timings[str(h)]} for h in HORIZONS}
        decision = {"request_id": req["id"], "group_id": req["group_id"], "t0": req["t0"],
                    "t0_wall": req["t0_wall"], "t1": self.now, "t1_wall": self.wall,
                    "actions": {h: outcome["choice"] for h, outcome in outcomes.items()},
                    "answers": answers, "horizons": timings, "paper_outcomes": outcomes,
                    "requested_model": self.cfg.model,
                    "returned_model": raw.get("model") if isinstance(raw, dict) else None}
        self.decisions.append(decision)
        self.emit("decision", req["id"], decision)
        self.last_reason = common_reason or ("Jev selected NO_TRADE on all five horizons" if
                           all(o["choice"] == "NO_TRADE" for o in outcomes.values()) else
                           "Each horizon manages its own entries and exits; see the horizon accounts")

    def _metrics(self, name, p, mid):
        return p.metrics(mid, self.now, self.allocated_api_cost(name),
                         bool(self.unknown_usage_calls) if name.startswith("jev_") else False)

    def _sample(self):
        self.last_sample = self.now
        mid = self.market.book.mid if self.market.book else None
        row = {"at": self.now, "wall": self.wall}
        for name, p in self.portfolios.items():
            eq = p.equity(mid) - self.allocated_api_cost(name)
            p.peak = max(p.peak or p.initial, eq)
            p.drawdown = max(p.drawdown, p.peak - eq)
            row[name] = eq
        self.curve.append(row)
        if mid:
            self.price_curve.append({"wall": self.wall, "mid": mid, "book_wall": self.market.book.wall,
                                     "fresh": self.market.book.fresh(self.now, self.wall, self.cfg)})
        self.emit("portfolio", self.current_id, {"equity": row,
                  "portfolios": {name: {"position": p.position, "pending": p.pending,
                                  "metrics": self._metrics(name, p, mid)} for name, p in self.portfolios.items()}})

    def view(self):
        view = super().view()
        mid = self.market.book.mid if self.market.book else None
        view["portfolios"] = {n: {"position": p.position, "pending": p.pending,
                                  "metrics": self._metrics(n, p, mid)} for n, p in self.portfolios.items()}
        view.update(reducer_version=3, horizon_reasons=copy.deepcopy(self.horizon_reasons),
                    horizon_expired=copy.deepcopy(self.horizon_expired), rounded_responses=self.rounded_responses,
                    technical_indicators=self.indicators.snapshot(self.now, self.wall),
                    api_allocation="20% per Jev horizon; allocation convention for shared batch usage")
        return view
