"""Version 5 reducer: fixed ten-minute confidence/leverage paper experiment."""
import copy
import math
import statistics
import zlib
from .config import digest
from .core_v1 import Core as LifecycleCore
from .experiment import HORIZONS, PROTOCOL, calendar, leverage, questions, validate, variants
from .indicators import Indicators
from .jev import usage_from
from .leverage import LeveragedPortfolio, MarkFeed, parse_margin_meta


class ExperimentCore(LifecycleCore):
    reducer_version = 5

    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None, carry=None):
        super().__init__(config, session_id, mode, source, balances)
        self.prompt_identity = digest(questions())
        self.variants = variants()
        self.portfolios = {n: LeveragedPortfolio(n, (balances or {}).get(n, config.starting_equity_usd), (carry or {}).get(n))
                           for n in [*self.variants, "cash"]}
        self.indicators = Indicators(config, "DEMO FIXTURE synthetic 1m candles" if source == "DEMO FIXTURE"
                                     else "Hyperliquid BTC perpetual public candleSnapshot")
        self.marks = MarkFeed()
        self.margin_meta = None
        self.frozen_model = None
        self.fatal_reason = ""
        self.completion = "running"
        self.finish_reason = ""
        self.closing = False
        self.recovering = False
        self.opportunities = []
        self.processed_slots = set()
        self.forecasts = []
        self.forecast_pending = []
        self.rounded_responses = 0

    def allocated_api_cost(self, name):
        return self.api_cost if self.variants.get(name, {}).get("model_dependent") else 0.0

    def limit_reason(self):
        return self.fatal_reason or ("Provider pricing is unavailable" if not self.cfg.pricing_known else None) or super().limit_reason()

    def available(self):
        if self.recovering or self.now > 532:
            return "Forecast collection closed; scheduled exits remain active"
        reason = super().available()
        if reason:
            return reason
        if not self.margin_meta:
            return "Waiting for recorded BTC precision and margin tiers"
        if not self.marks.healthy(self.now, self.cfg.mark_timeout_s):
            return "Waiting for initialized, healthy public mark stream"
        values = self.indicators.snapshot(self.now, self.wall)
        return values["reason"] if values["status"] != "ready" else None

    def make_snapshot(self):
        if self.available():
            return None
        original = self.market.features(self.now, self.wall, self.cfg.starting_equity_usd, None, self.seq)
        if not original:
            return None
        allowed = {"instrument", "snapshot_unix_ms", "last_exchange_ms", "observed_exchange_minus_receipt_clock_s",
            "clock_skew_allowance_s", "last_processing_sequence", "units", "bid_usd", "ask_usd", "mid_usd",
            "spread_bps", "depth_bid_usd", "depth_ask_usd", "depth_imbalance", "top_5_bids_price_size",
            "top_5_asks_price_size", "returns_bps", "volume_30s_btc", "volume_30s_usd", "signed_flow_30s_btc",
            "side_code_B_minus_A_volume_btc", "flow_semantics"}
        result = {k: v for k, v in original.items() if k in allowed}
        result["forecast_deadlines_unix_ms"] = {str(h): round((self.wall + h) * 1000) for h in HORIZONS}
        result["technical_indicators"] = self.indicators.snapshot(self.now, self.wall)
        candles = self.indicators.rows
        result["completed_candle_close_returns"] = {str(n): {
            "return_bps": (candles[-1]["c"] / candles[-1 - n]["c"] - 1) * 10000,
            "start_close_unix_ms": candles[-1 - n]["T"] + 1,
            "end_close_unix_ms": candles[-1]["T"] + 1,
            "end_close_age_s": self.wall - (candles[-1]["T"] + 1) / 1000,
            "definition": "completed 1m candle close return; not current midpoint return"}
            for n in (3, 5)}
        for window in (30, 60):
            prices = []
            for offset in range(window, -1, -1):
                anchor = self.now - offset
                rows = [b for b in self.market.books if b.at <= anchor and b.wall <= self.wall and anchor - b.at <= 3]
                prices.append(rows[-1].mid if rows else None)
            moves = [(b / a - 1) * 10000 for a, b in zip(prices, prices[1:]) if a is not None and b is not None]
            if len(moves) / window < .95:
                return None
            result[f"volatility_{window}s_1s_returns_bps"] = statistics.pstdev(moves)
            result[f"volatility_{window}s_coverage"] = len(moves) / window
        return result

    def _flatten(self, reason):
        for p in self.portfolios.values():
            p.cancel_entry(reason, self.emit)
            p.request_exit(self.now, self.wall, self.cfg, reason, self.emit)

    def _mark_health(self):
        healthy = self.marks.healthy(self.now, self.cfg.mark_timeout_s)
        for p in self.portfolios.values():
            p.mark_healthy = healthy
            p.margin_meta = self.margin_meta
            p.api_expense = self.allocated_api_cost(p.name)
            if not healthy:
                p.cancel_entry("Public mark stream is unavailable", self.emit)
                if p.position:
                    p.mark_path_incomplete = True
                    p.request_exit(self.now, self.wall, self.cfg, "Unknown mark path; close exposure", self.emit)
        return healthy

    def apply(self, event):
        if event["id"] in self.seen:
            return []
        if event["at"] < self.now:
            raise ValueError("Local processing time cannot move backwards")
        self.seen.add(event["id"])
        self.seq += 1
        self.current_id = event["id"]
        self.now, self.wall = float(event["at"]), float(event["wall"])
        self.outputs = []
        kind, data = event["kind"], event.get("data", {})
        self.market.check_gap(self.now)
        active = self.status in ("running", "stopping")
        if active:
            for p in self.portfolios.values():
                p.advance(self.now, self.wall, self.cfg, self.emit)
            # Check health BEFORE accepting the next message, so a long silence
            # cannot hide a missing mark path merely by delivering a fresh mark.
            self._mark_health()
        if active and not self.recovering and self.now >= 592 and not self.closing:
            self.closing = True
            self.paused = True
            self._flatten("Ten-minute closing allowance")
        if active and not self.recovering and self.now >= 600:
            self._finish("Ten-minute timer reached")
            active = False
        if kind == "candle_history":
            self.indicators.ingest(data.get("candles"), self.now, self.wall)
        elif kind == "margin_metadata":
            try:
                parsed = parse_margin_meta(data["raw"])
                if self.margin_meta is not None and parsed != self.margin_meta:
                    self.fatal_reason = "BTC margin metadata changed during the frozen run"
                    self._flatten(self.fatal_reason)
                elif self.margin_meta is None:
                    self.margin_meta = parsed
                    self.emit("margin_parameters", self.current_id, parsed)
            except (ValueError, KeyError, TypeError, StopIteration):
                self.last_reason = "Invalid public BTC margin metadata"
        elif kind == "mark_reset":
            self.marks.reset()
            self._mark_health()
        elif kind == "market" and active:
            if data.get("channel") == "fastAssetCtxs":
                try:
                    mark = self.marks.ingest(data["data"], self.now)
                    self._mark_health()
                    if mark is not None:
                        for p in self.portfolios.values():
                            p.last_mark = mark
                            p.check_margin(mark, self.now, self.wall, self.cfg, self.emit)
                except (ValueError, TypeError, KeyError, zlib.error):
                    self.marks.reset()
                    self._mark_health()
            else:
                book = self.market.ingest(data, self.now, self.wall, self.seq)
                if book:
                    self._mark_health()
                    for p in self.portfolios.values():
                        p.on_book(book, self.now, self.wall, self.cfg, self.emit)
        elif kind == "gap":
            self.market.gap()
            self.last_reason = data.get("reason", "Feed gap; history rebuilding")
        elif kind == "side_verified":
            self.market.trade_side_verified = bool(data.get("verified"))
        elif kind == "request_start" and self.status == "running" and self.now <= 532:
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
            if self.status in ("running", "stopping") and p.mark_healthy:
                p.check_margin(p.last_mark, self.now, self.wall, self.cfg, self.emit)
        self._score_forecasts()
        for h in HORIZONS:
            for slot in calendar(h):
                if self.now > slot + 3 and (h, slot) not in self.processed_slots:
                    self._record_slot(h, slot, None, {}, "Scheduled opportunity missed: feed, scheduler, or response unavailable")
        if self.status == "stopping":
            outstanding = any(r.get("response") is None for r in self.requests.values())
            exposed = any(p.position or p.pending for p in self.portfolios.values())
            if (not exposed and not outstanding) or self.now - self.stop_at >= self.cfg.stop_grace_s:
                self._finish("Recovery completed" if self.recovering else "Operator stopped early")
        if self.now - self.last_sample >= 1 or self.status not in ("running", "stopping"):
            self._sample()
        return self.outputs

    def _finish(self, reason):
        for p in self.portfolios.values():
            p.cancel_entry("Run ended", self.emit)
        exposed = any(p.position or p.pending for p in self.portfolios.values())
        self.status = "unresolved" if exposed else "stopped"
        self.paused = True
        self.finish_reason = reason
        self._update_completion()
        self.last_reason = reason + ("; unresolved exposure retained" if exposed else "; paper accounts flat")
        self.emit("lifecycle", self.current_id + ":finish", {"status": self.status, "completion": self.completion,
                  "reason": self.last_reason, "timer_seconds": min(self.now, 600)})

    def _update_completion(self):
        bad = (self.now < 600 or self.unknown_usage_calls or self.fatal_reason or self.auth_failed or
               self.request_count >= self.cfg.request_cap or self.api_cost + self.cfg.request_cost_reserve_usd > self.cfg.dollar_cap or any(
            p.position or p.pending or p.mark_path_incomplete or any(not d["settled"] for d in p.funding_due.values())
            for p in self.portfolios.values()))
        self.completion = "incomplete" if bad else "completed"

    def _command(self, command):
        if command == "recover":
            self.recovering = True
            self.marks.reset()
        super()._command(command)
        if command == "restart":
            self.marks.reset()
            for p in self.portfolios.values():
                if p.position:
                    p.mark_path_incomplete = True
            self.finish_reason = "Process restart interrupted the timed experiment"
            self._update_completion()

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
                    cost = (usage["input_tokens"] * self.cfg.input_usd_per_million + usage["output_tokens"] * self.cfg.output_usd_per_million) / 1e6
            if cost is None:
                self.unknown_usage_calls += 1
        if cost is not None:
            self.api_cost += cost
        self.emit("api_cost", req["id"], {"cost_usd": cost, "usage": usage,
            "allocation": "Charged once globally; full stream cost in each model-dependent standalone comparison"})
        self.emit("api_response", req["id"], {**data, "latency_s": latency, "end_at": self.now,
                  "requested_model": self.cfg.model})
        answers, reason = {}, None
        if data.get("http_status") != 200:
            reason = data.get("error") or "Unsuccessful HTTP response"
            self.errors += 1
            self.auth_failed = data.get("http_status") in (401, 403) or self.auth_failed
        else:
            try:
                answers = validate(raw)
                self.returned_models.add(raw["model"])
                if self.frozen_model and raw["model"] != self.frozen_model:
                    self.fatal_reason = "Returned model identifier changed; new calls and entries stopped"
                    reason = self.fatal_reason
                    self._flatten(reason)
                else:
                    self.frozen_model = raw["model"]
                if any(abs(sum(a["probabilities"].values()) - 1) > .0001 for a in answers.values()):
                    self.rounded_responses += 1
            except (ValueError, TypeError) as exc:
                reason = str(exc)
                self.errors += 1
        reason = reason or self.available()
        if self.now - req["t0"] > self.cfg.max_entry_age_s:
            reason = reason or "Original snapshot exceeded the three-second entry age"
        if self.paused:
            reason = reason or "New entries paused"
        slot = req["snapshot"].get("_scheduled_elapsed_s")
        for h in HORIZONS:
            answer = answers.get(f"direction_{h}s")
            if answer and not self.fatal_reason:
                self.forecast_pending.append({"id": f"{req['id']}:{h}", "horizon": h,
                    "t0": req["t0"], "deadline": req["t0"] + h, "start_mid": req["snapshot"]["mid_usd"],
                    "choice": answer["choice"], "confidence": answer["confidence"], "scheduled_slot": slot})
            if slot in calendar(h) and (h, slot) not in self.processed_slots:
                self._record_slot(h, slot, req, answers, reason)
        if answers:
            self.latest_answers = answers
        decision = {"request_id": req["id"], "t0": req["t0"], "t1": self.now, "slot": slot,
                    "answers": answers, "reason": reason or "Forecast recorded", "returned_model": (raw or {}).get("model") if isinstance(raw, dict) else None}
        self.decisions.append(decision)
        self.emit("decision", req["id"], decision)
        self.last_reason = reason or "Shared forecasts recorded; entries follow the fixed opportunity calendar"

    def _record_slot(self, horizon, slot, req, answers, common_reason):
        self.processed_slots.add((horizon, slot))
        group = {n: v for n, v in self.variants.items() if v["horizon"] == horizon}
        busy = any(self.portfolios[n].position or self.portfolios[n].pending for n in group)
        a = answers.get(f"direction_{horizon}s", {})
        c = a.get("confidence")
        for name, variant in group.items():
            p = self.portfolios[name]
            lev = leverage(variant["sizing"], c) if c is not None else (None if variant["sizing"].startswith("confidence") else leverage(variant["sizing"], 0))
            intended = self.cfg.collateral_usd * lev if lev else None
            reason = common_reason or ("Horizon group has unresolved exposure" if busy else None)
            if p.retired:
                reason = reason or p.retire_reason or "Account retired"
            if c is None:
                reason = reason or "No valid shared forecast"
            elif variant["filter"] == "c080" and c < .8:
                reason = reason or "Raw confidence below 0.80"
            action = {"UP": "LONG", "DOWN": "SHORT"}.get(a.get("choice"))
            if req and variant["family"] == "momentum":
                ret = req["snapshot"]["returns_bps"]["60"] if horizon == 60 else req["snapshot"]["completed_candle_close_returns"][str(horizon // 60)]["return_bps"]
                action = "LONG" if ret > 0 else "SHORT" if ret < 0 else None
                if action is None:
                    reason = reason or "Zero momentum abstains"
            if req and req["t0"] + horizon + 8 > 600:
                reason = reason or "Full horizon and closing allowance do not fit"
            row = {"strategy": name, "horizon": horizon, "slot": slot, "confidence": c,
                   "target_leverage": lev, "intended_notional": intended, "entered_intent": False,
                   "order_id": None, "reason": reason, "net_trading_bps": 0.0}
            if not reason:
                p.api_expense = self.allocated_api_cost(name)
                precision = 10 ** self.margin_meta["size_decimals"]
                qty = math.floor(intended / req["snapshot"]["mid_usd"] * precision) / precision
                oid = f"{req['group_id']}:{name}"
                details = {"snapshot_at": req["t0"], "opportunity": slot, "confidence": c,
                           "intended_notional": intended, "target_leverage": lev}
                accepted = p.entry(oid, action, qty, self.now, self.wall, req["t0"] + horizon,
                                   req["t0_wall"] + horizon, self.cfg, self.emit, details)
                row.update(entered_intent=accepted, order_id=oid if accepted else None,
                    reason="Waiting for fresh executable depth" if accepted else p.retire_reason or "Entry unavailable")
            self.opportunities.append(row)
            self.emit("opportunity", f"{name}:{slot}", row)

    def _score_forecasts(self):
        waiting = []
        for f in self.forecast_pending:
            if self.now < f["deadline"]:
                waiting.append(f)
                continue
            endpoint_wall = self.wall - (self.now - f["deadline"])
            eligible = [b for b in self.market.books if b.at <= f["deadline"] and b.fresh(f["deadline"], endpoint_wall, self.cfg)]
            row = dict(f)
            if not eligible:
                row.update(outcome="unknown", signed_bps=None)
            else:
                b = eligible[-1]
                move = b.mid - f["start_mid"]
                correct = (move > 0) == (f["choice"] == "UP")
                row.update(outcome="unchanged" if move == 0 else "correct" if correct else "wrong",
                    end_mid=b.mid, endpoint_received_at=b.at,
                    signed_bps=(1 if f["choice"] == "UP" else -1) * move / f["start_mid"] * 10000)
            self.forecasts.append(row)
            self.emit("forecast_outcome", row["id"], row)
        self.forecast_pending = waiting

    def _sample(self):
        self.last_sample = self.now
        row = {"at": self.now, "wall": self.wall}
        mark = self.marks.values.get("markPx")
        for name, p in self.portfolios.items():
            equity = p.equity(mark) - self.allocated_api_cost(name)
            p.peak = max(p.peak, equity)
            p.drawdown = max(p.drawdown, p.peak - equity)
            p.run_peak = max(p.run_peak, equity)
            p.run_drawdown = max(p.run_drawdown, p.run_peak - equity)
            if name != "cash" and not p.retired and (equity <= p.peak * (1 - self.cfg.retire_drawdown_fraction)
                    or (not p.position and equity < self.cfg.collateral_usd)):
                p.retired = True
                p.retire_reason = "Cumulative drawdown limit" if equity <= p.peak * .8 else "Insufficient fixed collateral"
                p.cancel_entry(p.retire_reason, self.emit)
                if self.status in ("running", "stopping"):
                    p.request_exit(self.now, self.wall, self.cfg, p.retire_reason, self.emit)
            row[name] = equity
        self.curve.append(row)
        if self.market.book:
            b = self.market.book
            self.price_curve.append({"wall": self.wall, "mid": b.mid, "fresh": b.fresh(self.now, self.wall, self.cfg)})
        self.emit("portfolio", self.current_id, {"equity": row})
        if self.status not in ("running", "stopping"):
            self._update_completion()

    def view(self):
        view = super().view()
        mark = self.marks.values.get("markPx")
        view["portfolios"] = {n: {"position": p.position, "pending": p.pending,
            "metrics": p.metrics(mark, min(self.now, 600), self.allocated_api_cost(n),
                bool(self.unknown_usage_calls) and self.variants.get(n, {}).get("model_dependent", False))}
            for n, p in self.portfolios.items()}
        opportunities = copy.deepcopy(self.opportunities)
        for row in opportunities:
            p = self.portfolios[row["strategy"]]
            trade = next((t for t in p.trades if t["id"] == row["order_id"]), None)
            if trade:
                row["net_trading_bps"] = 10000 * trade["net_pnl"] / row["intended_notional"] if not p.mark_path_incomplete and not any(not d["settled"] for d in p.funding_due.values()) else None
                row["reason"] = trade["reason"]
            elif row["order_id"] and (p.position and p.position["id"] == row["order_id"] or p.pending and p.pending["id"] == row["order_id"]):
                row["net_trading_bps"] = None
            elif row["entered_intent"]:
                row["reason"] = "Entry did not fill within its allowed window"
        view.update(reducer_version=5, protocol_id=PROTOCOL, variants=self.variants, completion=self.completion,
            finish_reason=self.finish_reason, remaining_s=max(0, 600 - self.now),
            phase="Recovery" if self.recovering else "Finished" if self.status not in ("running", "stopping") else
                  "Closing positions" if self.now >= 592 else "Warm-up" if self.now < 60 else "Collecting",
            mark_price=mark, mark_healthy=self.marks.healthy(self.now, self.cfg.mark_timeout_s),
            mark_transport_age=None if self.marks.last_transport_at is None else self.now - self.marks.last_transport_at,
            margin_metadata=self.margin_meta, opportunities=opportunities, forecast_outcomes=self.forecasts,
            immature_forecasts=len(self.forecast_pending), technical_indicators=self.indicators.snapshot(self.now, self.wall),
            rounded_responses=self.rounded_responses, frozen_model=self.frozen_model,
            api_allocation="One global stream expense; each model-dependent account shows the full standalone expense")
        return view
