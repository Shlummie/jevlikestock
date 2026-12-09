"""Version 6 deterministic reducer. Versions 1–5 retain their original reducers."""
import copy
import math
import zlib
from bisect import bisect_right
from .config import digest
from .core_v1 import Core as LifecycleCore
from .experiment_core import ExperimentCore
from .jev import usage_from
from .leverage import LeveragedPortfolio, parse_margin_meta
from .market import walk
from .rules import HORIZONS, PROTOCOL, feature_rules, questions, strict_choice, validate, variants


class RulesPortfolio(LeveragedPortfolio):
    def __init__(self, name, initial, carry=None):
        super().__init__(name, initial, carry)
        self.book_path_incomplete = False
        self.last_book_at = None

    def advance(self, now, wall, cfg, emit):
        if self.position and self.last_book_at is not None and now - self.last_book_at > cfg.gap_s:
            if not self.book_path_incomplete:
                emit("bracket_path_gap", self.position["id"], {"strategy": self.name, "at": now})
            self.book_path_incomplete = True
            self.request_exit(now, wall, cfg, "Unknown bracket path; close exposure", emit)
        super().advance(now, wall, cfg, emit)

    def on_book(self, book, now, wall, cfg, emit):
        if book.fresh(now, wall, cfg):
            self.last_book_at = now
            if self.position and not self.pending:
                p = self.position
                move = p["sign"] * (book.mid / p["entry_mid"] - 1)
                if move >= cfg.target_fraction - 1e-12:
                    self.request_exit(now, wall, cfg, "Target +0.30% observed", emit)
                elif move <= -cfg.stop_fraction + 1e-12:
                    self.request_exit(now, wall, cfg, "Stop -0.15% observed", emit)
        super().on_book(book, now, wall, cfg, emit)
        if self.position:
            p = self.position
            p["target_mid"] = p["entry_mid"] * (1 + p["sign"] * cfg.target_fraction)
            p["stop_mid"] = p["entry_mid"] * (1 - p["sign"] * cfg.stop_fraction)

    def metrics(self, mid, duration, api_cost=0, api_unknown=False):
        result = super().metrics(mid, duration, api_cost, api_unknown)
        result["book_path_incomplete"] = self.book_path_incomplete
        if self.book_path_incomplete:
            result["fully_net_estimate"] = result["win_rate"] = result["average_net_trade"] = None
            result["cumulative_net_pnl"] = None
        return result


class RulesCore(ExperimentCore):
    reducer_version = 6

    def __init__(self, config, session_id, mode="development", source="LIVE", balances=None, carry=None):
        super().__init__(config, session_id, mode, source, balances, carry)
        self.prompt_identity = digest(questions())
        self.variants = variants()
        self.portfolios = {n: RulesPortfolio(n, (balances or {}).get(n, config.starting_equity_usd), (carry or {}).get(n))
                           for n in [*self.variants, "cash"]}
        self.candle_ranges = []
        self.exit_streaks = {}
        self.last_request_slot = None
        self._score_book_seq = -1
        self._score_books = []
        self._score_sequences = []

    def available(self):
        if self.recovering or self.now > self.cfg.last_model_slot_s + 2:
            return "Forecast collection closed; bracket exits remain active"
        reason = LifecycleCore.available(self)
        if reason:
            return reason
        if not self.margin_meta:
            return "Waiting for recorded BTC precision and margin tiers"
        if not self.marks.healthy(self.now, self.cfg.mark_timeout_s):
            return "Waiting for initialized, healthy public mark stream"
        values = self.indicators.snapshot(self.now, self.wall)
        return values["reason"] if values["status"] != "ready" else None

    def make_snapshot(self):
        snapshot = super().make_snapshot()
        if snapshot is None:
            return None
        snapshot["rule_features"] = feature_rules(self.market, self.now, self.wall, self.candle_ranges, self.cfg)
        snapshot["execution_costs"] = {"fee_bps_each_side": self.cfg.fee_bps,
            "adverse_slippage_bps_each_side": self.cfg.adverse_slippage_bps, "order_delay_s": self.cfg.order_delay_s,
            "note": "Current close quotes already include spread/depth and slippage; future execution can differ."}
        positions = {}
        for h in HORIZONS:
            p = self.portfolios[f"signal_exit_{h}s"].position
            if not p:
                positions[str(h)] = None
                continue
            quote = walk(self.market.book, "SELL" if p["sign"] == 1 else "BUY", p["qty"], self.cfg.adverse_slippage_bps)
            fee = quote["price"] * p["qty"] * self.cfg.fee_bps / 10000 if quote else None
            positions[str(h)] = {"position_id": p["id"], "direction": "LONG" if p["sign"] == 1 else "SHORT",
                "entry_mid": p["entry_mid"], "entry_fill": p["price"], "quantity_btc": p["qty"],
                "entry_fee_sunk_usd": p["entry_fee"], "remaining_seconds": max(0, p["deadline"] - self.now),
                "original_deadline_unix_ms": p["deadline_wall"] * 1000,
                "target_mid": p["target_mid"], "stop_mid": p["stop_mid"],
                "executable_close_price": quote["price"] if quote else None, "new_exit_fee_usd": fee,
                "close_net_trade_pnl_usd": p["sign"] * p["qty"] * (quote["price"] - p["price"]) - p["entry_fee"] - fee + p["funding"] if quote else None}
        snapshot["signal_positions"] = positions
        return snapshot

    def _ingest_ranges(self, rows):
        parsed = {}
        try:
            for row in rows:
                t, end = int(row["t"]), int(row["T"])
                if end + 1 > self.wall * 1000:
                    continue
                high, low, close = float(row["h"]), float(row["l"]), float(row["c"])
                if (row.get("s") != "BTC" or row.get("i") != "1m" or t % 60000 or end != t + 59999
                        or not all(math.isfinite(v) and v > 0 for v in (high, low, close)) or not low <= close <= high):
                    raise ValueError("Invalid completed candle range")
                value = {"t": t, "T": end, "h": high, "l": low}
                if t in parsed and parsed[t] != value:
                    raise ValueError("Conflicting candle ranges")
                parsed[t] = value
            result = [parsed[k] for k in sorted(parsed)][-3:]
            if len(result) != 3 or self.candle_ranges and result[-1]["T"] < self.candle_ranges[-1]["T"]:
                raise ValueError("Incomplete or older ranges")
            self.candle_ranges = result
        except (KeyError, ValueError, TypeError, OverflowError):
            self.candle_ranges = []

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
            self._mark_health()
        if active and not self.recovering and self.now >= 592 and not self.closing:
            self.closing = self.paused = True
            self._flatten("Ten-minute closing allowance")
        if active and not self.recovering and self.now >= 600:
            self._finish("Ten-minute timer reached")
            active = False
        if kind == "candle_history":
            self.indicators.ingest(data.get("candles"), self.now, self.wall)
            self._ingest_ranges(data.get("candles"))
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
            self.exit_streaks.clear()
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
            self.exit_streaks.clear()
            for f in self.forecast_pending:
                f["path_unknown"] = True
            for p in self.portfolios.values():
                p.cancel_entry("Feed gap", self.emit)
                if p.position:
                    p.book_path_incomplete = True
                    p.request_exit(self.now, self.wall, self.cfg, "Unknown bracket path; close exposure", self.emit)
            self.last_reason = data.get("reason", "Feed gap; history rebuilding")
        elif kind == "side_verified":
            self.market.trade_side_verified = bool(data.get("verified"))
        elif kind == "request_start" and self.status == "running" and self.now <= self.cfg.last_model_slot_s + 2:
            self._request(data)
        elif kind == "response":
            self._response(data)
        elif kind == "skip":
            self.skipped += data.get("count", 1)
            self.last_reason = data["reason"]
            self.exit_streaks.clear()
        elif kind == "funding_history":
            for item in data.get("rates", []):
                hour = int(item["time"]) // 3600000 * 3600
                self.rates[str(hour)] = {"rate": float(item["fundingRate"]), "time": int(item["time"]) / 1000}
        elif kind == "command":
            self._command(data["command"])
        elif kind == "network_error":
            self.errors += 1
            self.last_reason = data["reason"]
            self.exit_streaks.clear()
        for p in self.portfolios.values():
            p.settle_funding(self.rates, self.market.contexts, self.emit)
            if self.status in ("running", "stopping") and p.mark_healthy:
                p.check_margin(p.last_mark, self.now, self.wall, self.cfg, self.emit)
        self._score_forecasts()
        if self.status == "stopping":
            outstanding = any(r.get("response") is None for r in self.requests.values())
            exposed = any(p.position or p.pending for p in self.portfolios.values())
            if (not exposed and not outstanding) or self.now - self.stop_at >= self.cfg.stop_grace_s:
                self._finish("Recovery completed" if self.recovering else "Operator stopped early")
        if self.now - self.last_sample >= 1 or self.status not in ("running", "stopping"):
            self._sample()
        return self.outputs

    def _update_completion(self):
        super()._update_completion()
        if any(p.book_path_incomplete for p in self.portfolios.values()):
            self.completion = "incomplete"

    def _request(self, data):
        if data["id"] in self.requests:
            return
        LifecycleCore._request(self, data)
        req = self.requests[data["id"]]
        slot = req["snapshot"].get("_scheduled_elapsed_s")
        if self.last_request_slot is None or slot != self.last_request_slot + self.cfg.cadence_s:
            self.exit_streaks.clear()
        self.last_request_slot = slot
        for h in HORIZONS:
            self._enter([f"breakout_{h}s"], h, req, req["snapshot"]["rule_features"]["breakout_direction"], None,
                        None if req["snapshot"]["rule_features"]["breakout_direction"] else "Breakout or volume condition absent")

    def _entry_reason(self, req, h):
        if self.status != "running" or self.paused:
            return "New entries paused or run ended"
        if req["t0"] < 65 or req["t0"] + h + 8 > 600:
            return "Full horizon and closing allowance do not fit the entry window"
        if self.now - req["t0"] > self.cfg.max_entry_age_s:
            return "Original snapshot exceeded three-second entry age"
        return self.available()

    def _enter(self, names, h, req, action, probability, reason=None):
        slot = req["snapshot"].get("_scheduled_elapsed_s")
        key = (names[0], slot)
        if key in self.processed_slots:
            return
        self.processed_slots.add(key)
        reason = self._entry_reason(req, h) or reason
        accounts = [self.portfolios[n] for n in names]
        if any(p.position or p.pending for p in accounts):
            reason = reason or "Account or selective entry partner still has exposure"
        if any(p.retired or p.equity() - self.allocated_api_cost(p.name) < self.cfg.collateral_usd for p in accounts):
            reason = reason or "Account or selective partner cannot fund fixed collateral"
        if action not in ("LONG", "SHORT"):
            reason = reason or "No qualifying signal"
        rows = []
        for name, p in zip(names, accounts):
            row = {"strategy": name, "horizon": h, "slot": slot, "probability_target_first": probability,
                "target_leverage": 1, "intended_notional": self.cfg.target_notional_usd,
                "entered_intent": False, "order_id": None, "pair_id": req["group_id"] + f":{h}" if len(names) == 2 else None,
                "reason": reason, "net_trading_bps": 0.0}
            if not reason:
                precision = 10 ** self.margin_meta["size_decimals"]
                qty = math.floor(self.cfg.target_notional_usd / req["snapshot"]["mid_usd"] * precision) / precision
                oid = f"{req['group_id']}:{name}"
                p.api_expense = self.allocated_api_cost(name)
                accepted = p.entry(oid, action, qty, self.now, self.wall, req["t0"] + h, req["t0_wall"] + h,
                    self.cfg, self.emit, {"snapshot_at": req["t0"], "opportunity": slot, "confidence": probability,
                        "intended_notional": self.cfg.target_notional_usd, "target_leverage": 1})
                row.update(entered_intent=accepted, order_id=oid if accepted else None,
                           reason="Waiting for fresh executable depth" if accepted else "Entry unavailable")
            rows.append(row)
        if len(rows) == 2 and rows[0]["entered_intent"] != rows[1]["entered_intent"]:
            for p, row in zip(accounts, rows):
                p.cancel_entry("Matched entry could not be created", self.emit)
                row.update(entered_intent=False, order_id=None, reason="Matched entry could not be created")
        for row in rows:
            self.opportunities.append(row)
            self.emit("opportunity", f"{row['strategy']}:{slot}", row)

    def _response(self, data):
        req = self.requests.get(data["request_id"])
        if not req or req["response"] is not None:
            return
        req["response"] = copy.deepcopy(data)
        self.latencies.append(self.now - req["start_at"])
        raw, cost = data.get("raw"), 0.0 if self.source == "DEMO FIXTURE" else None
        usage = usage_from(raw)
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
            "allocation": "Once globally; full stream cost per model-dependent standalone comparison"})
        self.emit("api_response", req["id"], {**data, "latency_s": self.latencies[-1], "end_at": self.now, "requested_model": self.cfg.model})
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
                    self.fatal_reason = reason = "Returned model identifier changed; calls and entries stopped"
                    self._flatten(reason)
                else:
                    self.frozen_model = raw["model"]
                if any(abs(sum(a["probabilities"].values()) - 1) > .0001 for a in answers.values()):
                    self.rounded_responses += 1
            except (ValueError, TypeError) as exc:
                reason = str(exc)
                self.errors += 1
        usable = not reason and self.now - req["t0"] <= self.cfg.max_entry_age_s and not self.available()
        if not usable:
            self.exit_streaks.clear()
        for h in HORIZONS:
            if answers and not reason:
                self._forecast(req, h, answers)
            self._signal_exit(req, h, answers.get(f"exit_{h}s"), usable)
            target = {side: answers.get(f"target_{side.lower()}_{h}s", {}).get("probabilities", {}).get("TARGET_FIRST", 0)
                      for side in ("LONG", "SHORT")}
            eligible = [side for side, prob in target.items() if prob >= self.cfg.target_probability]
            side = eligible[0] if len(eligible) == 1 else None
            selective_reason = reason or (None if side else "No unique side at 70% target-first probability")
            self._enter([f"selective_{h}s", f"signal_exit_{h}s"], h, req, side, target.get(side), selective_reason)
            reversal = req["snapshot"]["rule_features"]["reversal_direction"]
            direction = {"UP": "LONG", "DOWN": "SHORT"}.get(strict_choice(answers.get(f"direction_{h}s")))
            self._enter([f"reversal_{h}s"], h, req, reversal if direction == reversal else None, None,
                        reason or (None if reversal and direction == reversal else "Move, quiet extreme or reversal forecast condition absent"))
        if answers:
            self.latest_answers = answers
        decision = {"request_id": req["id"], "t0": req["t0"], "t1": self.now,
            "slot": req["snapshot"].get("_scheduled_elapsed_s"), "answers": answers,
            "reason": reason or ("Rules evaluated" if usable else "Response unavailable for fresh decisions")}
        self.decisions.append(decision)
        self.emit("decision", req["id"], decision)
        self.last_reason = decision["reason"]

    def _signal_exit(self, req, h, answer, usable):
        name = f"signal_exit_{h}s"
        p = self.portfolios[name]
        context = req["snapshot"].get("signal_positions", {}).get(str(h))
        slot = req["snapshot"].get("_scheduled_elapsed_s")
        good = (usable and p.position and not p.pending and context and context["position_id"] == p.position["id"]
                and strict_choice(answer) == "EXIT" and isinstance(slot, (int, float)))
        if not good:
            self.exit_streaks.pop(name, None)
            return
        prior = self.exit_streaks.get(name, {})
        count = prior.get("count", 0) + 1 if prior.get("position_id") == p.position["id"] and prior.get("slot") == slot - self.cfg.cadence_s else 1
        self.exit_streaks[name] = {"count": count, "slot": slot, "position_id": p.position["id"]}
        self.emit("exit_confirmation", f"{req['id']}:{h}", {"strategy": name, **self.exit_streaks[name]})
        if count >= self.cfg.exit_confirmations:
            p.request_exit(self.now, self.wall, self.cfg, "Jev EXIT on two consecutive updates", self.emit)
            self.exit_streaks.pop(name, None)

    def _forecast(self, req, h, answers):
        for side in ("LONG", "SHORT"):
            a = answers[f"target_{side.lower()}_{h}s"]
            self.forecast_pending.append({"id": f"{req['id']}:{h}:{side}", "horizon": h, "direction": side,
                "t0": req["t0"], "deadline": req["t0"] + h, "start_mid": req["snapshot"]["mid_usd"],
                "probabilities": a["probabilities"], "choice": a["choice"], "probability_target_first": a["probabilities"]["TARGET_FIRST"],
                "last_observation_at": req["t0"], "last_book_seq": req["snapshot"]["last_processing_sequence"],
                "path_unknown": False, "scheduled_slot": req["snapshot"].get("_scheduled_elapsed_s")})

    def _score_forecasts(self):
        # Cache the received-book index once per book. The public trade stream can
        # be much faster than L2; never rescan the full 125s history per forecast
        # for every unrelated trade/mark message.
        latest_seq = self.market.book.seq if self.market.book else -1
        if latest_seq != self._score_book_seq:
            self._score_books = list(self.market.books)
            self._score_sequences = [b.seq for b in self._score_books]
            self._score_book_seq = latest_seq
        waiting = []
        for f in self.forecast_pending:
            outcome, touched = None, None
            start = bisect_right(self._score_sequences, f["last_book_seq"])
            for b in self._score_books[start:]:
                if b.at < f["t0"] or b.at > f["deadline"]:
                    continue
                f["last_book_seq"] = b.seq
                if not b.fresh(b.at, b.wall, self.cfg):
                    continue
                if b.at - f["last_observation_at"] > self.cfg.gap_s:
                    f["path_unknown"] = True
                f["last_observation_at"] = b.at
                move = (1 if f["direction"] == "LONG" else -1) * (b.mid / f["start_mid"] - 1)
                outcome = "TARGET_FIRST" if move >= self.cfg.target_fraction - 1e-12 else "STOP_FIRST" if move <= -self.cfg.stop_fraction + 1e-12 else None
                if outcome:
                    touched = b.at
                    break
            if min(self.now, f["deadline"]) - f["last_observation_at"] > self.cfg.gap_s:
                f["path_unknown"] = True
            if not outcome and self.now < f["deadline"]:
                waiting.append(f)
                continue
            outcome = "UNKNOWN" if f["path_unknown"] else outcome or "NEITHER"
            row = {**f, "outcome": outcome, "observed_touch_at": touched,
                "target_brier": None if outcome == "UNKNOWN" else (f["probability_target_first"] - (1 if outcome == "TARGET_FIRST" else 0)) ** 2}
            self.forecasts.append(row)
            self.emit("forecast_outcome", row["id"], row)
        self.forecast_pending = waiting

    def view(self):
        view = super().view()
        for row in view["opportunities"]:
            if self.portfolios[row["strategy"]].book_path_incomplete:
                row["net_trading_bps"] = None
        pairs = []
        for h in HORIZONS:
            a, b = self.portfolios[f"selective_{h}s"], self.portfolios[f"signal_exit_{h}s"]
            for ta in a.trades:
                group = ta["id"].rsplit(":", 1)[0]
                tb = next((t for t in b.trades if t["id"].rsplit(":", 1)[0] == group), None)
                matched = bool(tb and all(ta[k] == tb[k] for k in ("entry_at", "entry_price", "qty", "direction", "deadline")))
                unknown = a.book_path_incomplete or b.book_path_incomplete or a.mark_path_incomplete or b.mark_path_incomplete or any(not d["settled"] for p in (a, b) for d in p.funding_due.values())
                pairs.append({"horizon": h, "pair_id": group, "matched_entry": matched,
                    "selective_net_usd": ta["net_pnl"], "signal_exit_net_usd": tb["net_pnl"] if tb else None,
                    "early_exit_difference_usd": tb["net_pnl"] - ta["net_pnl"] if matched and not unknown else None,
                    "signal_exit_reason": tb["reason"] if tb else "Partner not yet closed"})
        view.update(reducer_version=6, protocol_id=PROTOCOL, paired_comparisons=pairs, exit_confirmations=copy.deepcopy(self.exit_streaks),
                    rule_features=self.last_snapshot.get("rule_features", {}) if self.last_snapshot else {})
        return view
