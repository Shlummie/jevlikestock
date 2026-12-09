"""Deterministic event reducer shared by live operation, fixture, restart and replay."""
from __future__ import annotations
import copy
import statistics
from .config_v1 import Config, HORIZONS, digest
from .jev_v3 import payload, questions
from .validation_v1 import usage_from, validate
from .market import Market
from .simulator_v1 import Portfolio


class Core:
    reducer_version = 1
    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None):
        self.cfg = config
        self.session_id = session_id
        self.mode, self.source = mode, source
        self.market = Market(config)
        self.portfolios = {name: Portfolio(name, (balances or {}).get(name, config.starting_equity_usd))
                           for name in ("jev", "momentum", "buy_hold", "cash")}
        self.status = "running"
        self.paused = False
        self.stop_at = None
        self.seen = set()
        self.seq = 0
        self.now = self.wall = 0.0
        self.requests = {}
        self.decisions = []
        self.fills = []
        self.last_snapshot = None
        self.latest_answers = {}
        self.returned_models = set()
        self.api_cost = 0.0
        self.unknown_usage_calls = 0
        self.input_tokens = self.output_tokens = 0
        self.request_count = self.skipped = self.expired = self.errors = 0
        self.latencies = []
        self.call_times = []
        self.last_reason = "Collecting 60 seconds of fresh public history"
        self.rates = {}
        self.curve = []
        self.price_curve = []
        self.last_sample = -1e9
        self.auth_failed = False
        self.outputs = []
        self.current_id = ""
        self.config_identity = digest(config.public())
        self.prompt_identity = digest(questions())

    def emit(self, kind, identity, data):
        row = {"id": f"{self.session_id}:{kind}:{identity}", "kind": kind,
               "at": self.now, "wall": self.wall, "data": copy.deepcopy(data)}
        self.outputs.append(row)
        if kind == "fill":
            self.fills.append(row["data"])

    def apply(self, event):
        if event["id"] in self.seen:
            return []
        if event["at"] < self.now:
            raise ValueError("Local processing time cannot move backwards")
        self.seen.add(event["id"])
        self.current_id = event["id"]
        self.seq += 1
        self.now, self.wall = float(event["at"]), float(event["wall"])
        self.outputs = []
        kind, data = event["kind"], event.get("data", {})
        self.market.check_gap(self.now)
        # Deadlines progress on every received input, not just GUI refreshes.
        for p in self.portfolios.values():
            p.advance(self.now, self.wall, self.cfg, self.emit)
        if kind == "market":
            b = self.market.ingest(data, self.now, self.wall, self.seq)
            if b:
                for p in self.portfolios.values():
                    p.last_mark = b.mid
                    p.on_book(b, self.now, self.wall, self.cfg, self.emit)
        elif kind == "gap":
            self.market.gap()
            self.last_reason = data.get("reason", "Feed disconnected; fresh history required")
        elif kind == "side_verified":
            self.market.trade_side_verified = bool(data.get("verified"))
        elif kind == "request_start":
            self._request(data)
        elif kind == "response":
            self._response(data)
        elif kind == "skip":
            self.skipped += data.get("count", 1)
            self.last_reason = data["reason"]
        elif kind == "funding_history":
            for item in data.get("rates", []):
                hour = int(item["time"]) // 3600000 * 3600
                self.rates[str(hour)] = {"rate": float(item["fundingRate"]), "time": int(item["time"]) / 1000}
        elif kind == "command":
            self._command(data["command"])
        elif kind == "network_error":
            self.errors += 1
            self.last_reason = data["reason"]
        for p in self.portfolios.values():
            p.settle_funding(self.rates, self.market.contexts, self.emit)
        if self.status == "stopping":
            exposed = any(p.position or p.pending for p in self.portfolios.values())
            outstanding = any(r.get("response") is None for r in self.requests.values())
            if not exposed and not outstanding:
                self.status = "stopped"
                self.last_reason = "Stopped and saved; no open paper exposure"
                self.emit("lifecycle", self.current_id + ":stop", {"status": self.status})
            elif self.now - self.stop_at >= self.cfg.stop_grace_s and not outstanding:
                self.status = "unresolved"
                self.last_reason = "Stopped and saved with unresolved exposure; use Start Session to recover with fresh data"
                self.emit("lifecycle", self.current_id + ":unresolved", {"status": self.status})
        if self.now - self.last_sample >= 1:
            self._sample()
        return self.outputs

    def _request(self, data):
        req = copy.deepcopy(data)
        req.update(start_at=self.now, start_wall=self.wall, response=None)
        self.requests[req["id"]] = req
        self.request_count += 1
        self.call_times.append(self.now)
        self.last_snapshot = req["snapshot"]
        if req.get("attempt", 1) == 1:
            self.emit("snapshot", req["group_id"], req["snapshot"])
        self.emit("api_request", req["id"], req)

    def limit_reason(self):
        if self.request_count >= self.cfg.request_cap:
            return "Session request cap reached; exits remain active"
        if self.auth_failed:
            return "Authentication rejected; correct the local key before a new session"
        if self.cfg.dollar_cap is not None:
            if self.unknown_usage_calls:
                return "Dollar limit guard: billable usage is unknown; new calls stopped"
            if self.api_cost + self.cfg.request_cost_reserve_usd > self.cfg.dollar_cap:
                return "Dollar cap reserve reached; exits remain active"
        return None

    def available(self):
        if self.status != "running":
            return "Session is not running"
        if self.limit_reason():
            return self.limit_reason()
        if not self.market.ready(self.now, self.wall):
            return "Feed stale or rebuilding 60 seconds of uninterrupted history"
        return None

    def make_snapshot(self):
        p = self.portfolios["jev"]
        recent_latency = statistics.median(self.latencies[-60:]) if self.latencies else None
        return self.market.features(self.now, self.wall, p.equity(self.market.book.mid if self.market.book else None) - self.api_cost,
                                    recent_latency, self.seq)

    def _response(self, data):
        req = self.requests.get(data["request_id"])
        if not req or req["response"] is not None:
            return
        req["response"] = copy.deepcopy(data)
        latency = self.now - req["start_at"]
        self.latencies.append(latency)
        raw = data.get("raw")
        usage = usage_from(raw)
        cost = None
        if self.source == "DEMO FIXTURE":
            cost = 0.0
        else:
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
        self.emit("api_cost", req["id"], {"request_id": req["id"], "usage": usage,
                  "cost_usd": cost, "cost_status": "fixture: no billing" if self.source == "DEMO FIXTURE" else
                  "estimated at published configurable price" if cost is not None else "unknown",
                  "allocation": "100% Jev, including all five questions, retries, NO_TRADE and holding-position research calls"})
        self.emit("api_response", req["id"], {**data, "latency_s": latency,
                  "start_at": req["start_at"], "start_wall": req["start_wall"],
                  "end_at": self.now, "end_wall": self.wall, "requested_model": self.cfg.model})
        reason = None
        answers = {}
        if data.get("http_status") != 200:
            reason = data.get("error") or "Unsuccessful HTTP response"
            self.errors += 1
            if data.get("http_status") in (401, 403):
                self.auth_failed = True
        else:
            try:
                answers = validate(raw)
                self.returned_models.add(raw["model"])
            except (ValueError, TypeError) as exc:
                reason = str(exc)
                self.errors += 1
        t0 = req["t0"]
        deadline = t0 + self.cfg.primary_horizon_s
        horizon_states = {str(h): "expired" if self.now >= t0 + h else "received before deadline" for h in HORIZONS}
        if self.now >= deadline:
            self.expired += 1
            reason = "Expired: response arrived after original snapshot deadline"
        elif self.now - t0 > self.cfg.max_entry_age_s:
            self.expired += 1
            reason = reason or "Stale snapshot: response exceeded maximum entry age"
        elif self.now + self.cfg.order_delay_s + self.cfg.minimum_holding_s >= deadline:
            reason = reason or "Insufficient time before original horizon deadline"
        reason = reason or self.available()
        if self.paused:
            reason = reason or "New entries paused; existing exits remain active"
        if answers:
            self.latest_answers = {k: {**v, "timing": horizon_states[str(h)]} for h, (k, v) in
                                   ((h, (f"action_{h}s", answers[f"action_{h}s"])) for h in HORIZONS)}
        action = answers.get("action_30s", {}).get("choice")
        snapshot = req["snapshot"]
        if not reason:
            for name in ("jev", "momentum", "buy_hold"):
                p = self.portfolios[name]
                choice = action
                if name == "momentum":
                    ret = snapshot["returns_bps"]["30"]
                    choice = "LONG" if ret > 0 else "SHORT" if ret < 0 else "NO_TRADE"
                if name == "buy_hold":
                    if p.entered_hold:
                        continue
                    choice = "LONG"
                # Each independent paper account uses the identical proposed quantity,
                # reduced only for that account's available fully collateralized equity.
                qty = snapshot["proposed_size_btc"]
                balance = p.equity(self.market.book.mid)
                if name == "jev":
                    balance -= self.api_cost
                import math
                qty = min(qty, math.floor(max(0, balance) / snapshot["mid_usd"] /
                         (1 + (self.cfg.fee_bps + self.cfg.adverse_slippage_bps) / 10000) *
                         10 ** self.cfg.size_decimals) / 10 ** self.cfg.size_decimals)
                p.intent(f"{req['group_id']}:{name}", choice, qty, self.now, self.wall,
                         deadline if name != "buy_hold" else 1e30,
                         req["t0_wall"] + 30 if name != "buy_hold" else 1e30, self.cfg, self.emit)
            jev = self.portfolios["jev"]
            reason = "Jev selected NO_TRADE" if action == "NO_TRADE" else (
                "Already holding a position; answer recorded without stacking" if jev.position else
                "Waiting for eligible fresh book after order arrival" if jev.pending else "Size unavailable")
        decision = {"request_id": req["id"], "group_id": req["group_id"], "t0": t0,
                    "t0_wall": req["t0_wall"], "t1": self.now, "t1_wall": self.wall,
                    "action": action, "answers": answers, "horizons": horizon_states,
                    "reason": reason, "requested_model": self.cfg.model,
                    "returned_model": raw.get("model") if isinstance(raw, dict) else None}
        self.decisions.append(decision)
        self.emit("decision", req["id"], decision)
        self.last_reason = reason

    def _command(self, command):
        if command == "pause":
            self.paused = True
            for p in self.portfolios.values():
                p.cancel_entry("Operator paused new entries", self.emit)
            self.last_reason = "Entries paused; research API calls and scheduled exits continue"
        elif command == "resume" and self.status == "running":
            self.paused = False
        elif command in ("flatten", "stop", "recover"):
            self.paused = True
            if command in ("stop", "recover"):
                self.status, self.stop_at = "stopping", self.now
            for p in self.portfolios.values():
                p.cancel_entry("Operator " + command, self.emit)
                p.request_exit(self.now, self.wall, self.cfg, "Operator " + command, self.emit)
        elif command == "restart":
            self.market.gap()
            self.paused = True
            self.status = "unresolved" if any(p.position for p in self.portfolios.values()) else "stopped"
            for p in self.portfolios.values():
                p.cancel_entry("Restart: stale intent cancelled", self.emit)
            for r in self.requests.values():
                if r["response"] is None:
                    self._response({"request_id": r["id"], "http_status": None, "raw": None,
                                    "raw_text": None, "error": "Interrupted request: expired, usage unknown"})
            self.last_reason = "Recovered ledger; stale decisions expired. Start Session explicitly to continue."
        self.emit("lifecycle", self.current_id, {"command": command, "status": self.status, "paused": self.paused})

    def _sample(self):
        self.last_sample = self.now
        mid = self.market.book.mid if self.market.book else None
        row = {"at": self.now, "wall": self.wall}
        for name, p in self.portfolios.items():
            eq = p.equity(mid) - (self.api_cost if name == "jev" else 0)
            p.peak = max(p.peak or p.initial, eq)
            p.drawdown = max(p.drawdown, p.peak - eq)
            row[name] = eq
        row["jev_costs_complete"] = not self.unknown_usage_calls and not any(
            not d["settled"] for d in self.portfolios["jev"].funding_due.values())
        self.curve.append(row)
        if mid:
            self.price_curve.append({"wall": self.wall, "mid": mid, "book_wall": self.market.book.wall,
                                     "fresh": self.market.book.fresh(self.now, self.wall, self.cfg)})
        self.emit("portfolio", self.current_id, {"equity": row,
                  "portfolios": {name: {"position": p.position, "pending": p.pending,
                     "metrics": p.metrics(mid, self.now, self.api_cost if name == "jev" else 0,
                                          bool(self.unknown_usage_calls) if name == "jev" else False)}
                     for name, p in self.portfolios.items()}})

    def view(self):
        mid = self.market.book.mid if self.market.book else None
        last60 = [x for x in self.call_times if self.now - 60 < x <= self.now]
        lat = sorted(self.latencies[-600:])
        return {"session_id": self.session_id, "mode": self.mode, "source": self.source,
                "status": self.status, "paused": self.paused, "now": self.now, "wall": self.wall,
                "config_hash": self.config_identity, "prompt_hash": self.prompt_identity,
                "config": self.cfg.public(), "requested_model": self.cfg.model,
                "returned_models": sorted(self.returned_models), "latest_answers": self.latest_answers,
                "last_snapshot": self.last_snapshot, "reason": self.last_reason,
                "feed_age": self.now - self.market.book.at if self.market.book else None,
                "exchange_age": self.wall - self.market.book.exchange_ms / 1000 if self.market.book else None,
                "warmup": max(0, self.now - self.market.warm_since) if self.market.warm_since is not None else 0,
                "gaps": self.market.gaps, "duplicates": self.market.duplicates,
                "invalid_events": self.market.invalid, "out_of_order": self.market.out_of_order,
                "requests": self.request_count, "skipped": self.skipped, "expired": self.expired,
                "errors": self.errors, "frequency_hz": len(last60) / min(60, max(1, self.now - 60)),
                "latency_p50": statistics.median(lat) if lat else None,
                "latency_p95": lat[min(len(lat) - 1, int(len(lat) * .95))] if lat else None,
                "tokens_in": self.input_tokens, "tokens_out": self.output_tokens,
                "api_cost": self.api_cost, "unknown_usage_calls": self.unknown_usage_calls,
                "side_verified": self.market.trade_side_verified,
                "portfolios": {n: {"position": p.position, "pending": p.pending,
                     "metrics": p.metrics(mid, self.now, self.api_cost if n == "jev" else 0,
                                          bool(self.unknown_usage_calls) if n == "jev" else False)}
                               for n, p in self.portfolios.items()},
                "curve": self.curve[-3600:], "prices": self.price_curve[-1800:],
                "decisions": self.decisions[-120:], "fills": self.fills[-1000:],
                "trades": [t for p in self.portfolios.values() for t in p.trades][-1000:]}
