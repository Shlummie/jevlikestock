"""Append-only, deterministic reducer for paired 300-second paper diagnostics."""
import copy
import math
from .config import digest
from .diagnostic import ARMS, CONTROLS, PROTOCOL, questions, pair_payloads, validate, bucket, endpoint_return
from .diagnostic_market import DiagnosticMarket, quote_ref, quote_fresh
from .jev import usage_from
from .market import walk


class DiagnosticCore:
    reducer_version = 9

    def __init__(self, config, session_id, mode="evaluation", source="LIVE", balances=None, carry=None, baseline=None):
        self.cfg, self.session_id, self.mode, self.source = config, session_id, mode, source
        self.config_identity, self.prompt_identity = digest(config.public()), digest(questions())
        self.baseline = copy.deepcopy(baseline or {"status": "unavailable", "count": 0, "probabilities": None})
        self.market = DiagnosticMarket(config)
        self.status, self.reason = "stopped", "Ready; explicit Start is required"
        self.now = self.wall = 0.0
        self.seq = self.segment = 0
        self.seen = set()
        self.outputs = []
        self.slots, self.requests, self.tickets = [], {}, {}
        self.portfolios = {}  # Independent per-slot records; never legacy balances/leverage.
        self.decisions, self.fills = [], []
        self.returned_models = set()
        self.request_count = self.api_cost = self.tokens_in = self.tokens_out = self.unknown_usage_calls = 0
        self.fatal_reason = ""
        self.next_slot_at = self.next_slot_wall = self.drain_until = None
        self.allow_frozen_dispatch = False
        self.rates = {}
        self._stats_cache = None
        self._view_second = None

    def emit(self, kind, identity, data):
        self.outputs.append({"id": f"{self.current_id}:{kind}:{identity}", "kind": kind,
                             "at": self.now, "wall": self.wall, "data": copy.deepcopy(data)})

    def apply(self, event):
        if event["id"] in self.seen:
            return []
        if event["at"] < self.now:
            raise ValueError("Processing time cannot move backwards")
        self.seen.add(event["id"])
        self.seq += 1
        self.current_id = event["id"]
        self.now, self.wall = float(event["at"]), float(event["wall"])
        self.outputs = []
        kind, data = event["kind"], event.get("data", {})
        # Freeze a passed cutoff before applying a later receipt, including its
        # gap/coverage effects. An earlier receipt queued for processing can still
        # be ingested first. Restart ends the prior segment without backfilling
        # scheduled observations during application downtime.
        if (self.status == "running" and self.next_slot_at is not None and self.now > self.next_slot_at
                and not (kind == "command" and data.get("command") == "restart")
                and (kind != "diagnostic_feed" or data.get("receipt_at", self.now) > self.next_slot_at)):
            self._schedule(processing_seq=self.seq - 1)
        if kind == "command":
            self._command(data["command"])
        elif kind == "diagnostic_feed" and self.status in ("running", "stopping"):
            # All provenance clocks originate in the collector. Reject impossible
            # future receipts rather than clamp them into an earlier snapshot.
            if data["receipt_at"] > self.now or data["receipt_wall"] > self.wall:
                self.market.invalid += 1
                self.emit("data_rejected", self.seq, {"reason": "Receipt after processing cutoff"})
            else:
                q = self.market.ingest(data, self.seq, event["id"])
                if q:
                    self._on_quote(q)
        elif kind == "diagnostic_gap":
            self.market.gap(data.get("feed", "fast"))
            self.emit("data_gap", self.seq, data)
        elif kind == "diagnostic_request_start":
            self._dispatch(data)
        elif kind == "diagnostic_response":
            self._response(data)
        elif kind == "diagnostic_funding_history":
            for row in data.get("rates", []):
                try:
                    t, r = int(row["time"]), float(row["fundingRate"])
                    if t <= 0 or t > data["receipt_wall"] * 1000 or not math.isfinite(r) or abs(r) > .04:
                        continue
                    # Public fundingHistory examples timestamp settlement a few
                    # milliseconds after the hour. Preserve it; key by UTC hour.
                    self.rates[(t // 3600000) * 3600] = {"rate": r, "receipt_id": event["id"],
                        "receipt_wall": data["receipt_wall"], "time": t}
                except (ValueError, TypeError, KeyError):
                    continue
        self._advance()
        return self.outputs

    def _command(self, command):
        if command == "start" and self.status == "stopped":
            if self.fatal_reason or len(self.slots) >= self.cfg.sample_target:
                self.reason = self.fatal_reason or "Fixed scheduled target already reached"
                return
            if any(t["status"] == "open" for t in self.tickets.values()):
                self.reason = "Unresolved paper exposure: use Collect to resolve before resuming"
                return
            self.market.reset()
            self.segment += 1
            self.status, self.reason = "running", "Warming up public history; schedule is fixed"
            # The first cutoff of a new segment cannot overlap the previous one.
            self.next_slot_at = max(self.now + self.cfg.warmup_s,
                                    self.slots[-1]["t0"] + 300 if self.slots else 0)
            self.next_slot_wall = self.wall + self.next_slot_at - self.now
            self.drain_until = None
            self.allow_frozen_dispatch = True
            self.emit("session_segment", self.segment, {"segment": self.segment, "start_wall": self.wall,
                "first_cutoff_at": self.next_slot_at, "first_cutoff_wall": self.next_slot_wall,
                "remaining_scheduled_target": self.cfg.sample_target - len(self.slots)})
        elif command == "stop" and self.status in ("running", "stopping"):
            self._stop("Operator stopped new inference", allow_dispatch=False)
        elif command == "restart":
            # Restart is NEVER implicit permission to continue paid calls. Exact
            # old receipts remain replay evidence; disconnected time has no feed.
            self.allow_frozen_dispatch = False
            self.next_slot_at = self.next_slot_wall = None
            for req in self.requests.values():
                if req["response"] is None:
                    self._missing_request(req, "Application interrupted; response unknown")
            for t in self.tickets.values():
                if t["status"] in ("pending_entry", "awaiting_model", "awaiting_pair"):
                    t.update(status="ineligible", reason="Application interrupted")
            self.status, self.reason = "stopped", "Restart recovered records; explicit Start required"
            self.market.gap()
            self.emit("lifecycle", "restart", {"status": self.status, "reason": self.reason})
            self._stats_cache = None
        elif command == "recover" and self.status == "stopped":
            self.status, self.reason = "stopping", "Collecting public quotes to resolve prior paper exposure; no new inference"
            self.market.reset()
            self.allow_frozen_dispatch = False
            self.drain_until = self.now + 308
            self.emit("lifecycle", "recover", {"status": self.status, "drain_until": self.drain_until, "reason": self.reason})

    def _stop(self, reason, allow_dispatch=False):
        self.status, self.reason = "stopping", reason
        self.allow_frozen_dispatch = allow_dispatch
        self.next_slot_at = self.next_slot_wall = None
        last_deadline = max((s["deadline"] for s in self.slots), default=self.now)
        # Repeated Stop cannot move an already fixed drain end farther away.
        if self.drain_until is None:
            self.drain_until = max(self.now, last_deadline) + self.cfg.execution_buffer_s
        if not allow_dispatch:
            for req in self.requests.values():
                if req["dispatched_at"] is None and req["response"] is None:
                    self._missing_request(req, reason)
            for ticket in self.tickets.values():
                if ticket["status"] in ("pending_entry", "awaiting_pair"):
                    ticket.update(status="ineligible", reason=reason)
        self.emit("lifecycle", "stop", {"status": self.status, "reason": reason,
                                         "drain_until": self.drain_until, "fixed_target": self.cfg.sample_target})

    def _schedule(self, processing_seq=None):
        while (self.status == "running" and self.next_slot_at is not None and self.now >= self.next_slot_at
               and len(self.slots) < self.cfg.sample_target):
            t0, t0_wall = self.next_slot_at, self.next_slot_wall
            self.next_slot_at += 300
            self.next_slot_wall += 300
            slot_id = f"{self.session_id}:{len(self.slots) + 1}"
            lag = self.now - t0
            frozen, reason = (None, "Scheduled cutoff missed: processing lag exceeded 1 second") if lag > self.cfg.schedule_lateness_s else self.market.freeze(t0, t0_wall, self.seq if processing_seq is None else processing_seq)
            slot = {"id": slot_id, "number": len(self.slots) + 1, "segment": self.segment,
                "t0": t0, "t0_wall": t0_wall, "deadline": t0 + 300, "deadline_wall": t0_wall + 300,
                "schedule_lag_s": lag, "frozen_processed_at": self.now, "status": "valid_snapshot" if frozen else "invalid_snapshot",
                "invalid_reason": reason, "snapshot": frozen, "requests": {}, "primary": None,
                "sensitivity": None, "candidate": frozen["evidence"]["book"] if frozen else None,
                "common_resolved": False, "model_mismatch": False}
            self.slots.append(slot)
            for timing in ("operational", "common"):
                for system in (*ARMS, *CONTROLS):
                    key = f"{slot_id}:{timing}:{system}"
                    self.tickets[key] = {"id": key, "slot_id": slot_id, "slot_number": slot["number"],
                        "segment": self.segment, "timing": timing, "system": system, "sign": None,
                        "status": "awaiting_model" if frozen and timing == "operational" and system in ARMS else
                                  "awaiting_pair" if frozen else "ineligible",
                        "reason": reason, "quantity_btc": None, "intended_notional_usd": 1000, "leverage": 1,
                        "ready_at": None, "entry_arrival_at": None, "exit_arrival_at": t0 + 300.25,
                        "entry": None, "exit": None, "funding": {}, "funding_cost_usd": 0.0,
                        "funding_complete": True, "net_paper_usd": None}
            if frozen:
                payloads = pair_payloads(self.cfg, frozen["compact"], frozen["candles"])
                for arm in ARMS:
                    rid = f"{slot_id}:{arm}"
                    req = {"id": rid, "slot_id": slot_id, "arm": arm, "payload": payloads[arm],
                        "payload_hash": digest(payloads[arm]), "t0": t0, "t0_wall": t0_wall,
                        "dispatched_at": None, "dispatch_wall": None, "response": None,
                        "answers": None, "eligible": False, "reason": "Awaiting dispatch", "api_cost_usd": 0.0,
                        "usage": None, "resolved_model": None, "response_at": None, "response_wall": None,
                        "response_latency_s": None, "snapshot_response_age_s": None}
                    slot["requests"][arm] = rid
                    self.requests[rid] = req
                for system in CONTROLS:
                    self._ready_ticket(slot, "operational", system, self.now)
                self.emit("snapshot_pair", slot_id, {"slot_id": slot_id, "cutoff_at": t0, "cutoff_wall": t0_wall,
                    "deadline_at": t0 + 300, "snapshot": frozen,
                    "payload_hashes": {a: self.requests[slot["requests"][a]]["payload_hash"] for a in ARMS}})
            self.emit("scheduled_slot", slot_id, {k: v for k, v in slot.items() if k not in ("snapshot", "candidate")})
            self._stats_cache = None
            if len(self.slots) == self.cfg.sample_target:
                self._stop("Fixed scheduled target reached; final horizon is draining", allow_dispatch=True)

    def pending_dispatch(self):
        if not self.allow_frozen_dispatch or self.status not in ("running", "stopping"):
            return []
        return [copy.deepcopy(r) for r in self.requests.values() if r["dispatched_at"] is None and r["response"] is None]

    def _dispatch(self, data):
        req = self.requests.get(data.get("request_id"))
        if not req or req["dispatched_at"] is not None or req["response"] is not None:
            return
        if (not self.allow_frozen_dispatch or data.get("payload_hash") != req["payload_hash"]
                or self.now - req["t0"] > self.cfg.max_entry_age_s):
            self._missing_request(req, "Dispatch rejected: stopped, expired cutoff, or frozen payload hash mismatch")
            return
        req.update(dispatched_at=self.now, dispatch_wall=self.wall, dispatch_mono=data.get("dispatch_mono"),
                   reason="Awaiting provider response")
        self.request_count += 1
        self.emit("api_request", req["id"], copy.deepcopy(req))
        self._stats_cache = None

    def _missing_request(self, req, reason):
        if req["response"] is not None:
            return
        req.update(response={"missing": True}, reason=reason)
        if req["dispatched_at"] is not None:
            req["api_cost_usd"] = None
            self.unknown_usage_calls += 1
        ticket = self.tickets[f"{req['slot_id']}:operational:{req['arm']}"]
        ticket.update(status="ineligible", reason=reason)
        self.emit("missing_response", req["id"], {"request_id": req["id"], "reason": reason,
            "dispatched": req["dispatched_at"] is not None, "api_cost_usd": req["api_cost_usd"]})
        self._stats_cache = None

    def _response(self, data):
        req = self.requests.get(data.get("request_id"))
        if not req or req["dispatched_at"] is None or req["response"] is not None:
            return
        # Transport arrival is preserved even if the reducer is briefly delayed.
        at = data.get("response_at", self.now)
        wall = data.get("response_wall", self.wall)
        if not req["dispatched_at"] <= at <= self.now or wall > self.wall:
            self._missing_request(req, "Impossible response receipt clock")
            return
        raw = data.get("raw")
        req.update(response=copy.deepcopy(data), response_at=at, response_wall=wall,
            response_latency_s=at - req["dispatched_at"], snapshot_response_age_s=at - req["t0"],
            resolved_model=raw.get("model") if isinstance(raw, dict) else None)
        usage = usage_from(raw)
        req["usage"] = usage
        cost = None
        if usage and self.cfg.pricing_known:
            cost = (usage["input_tokens"] * self.cfg.input_usd_per_million + usage["output_tokens"] * self.cfg.output_usd_per_million) / 1e6
            self.tokens_in += usage["input_tokens"]
            self.tokens_out += usage["output_tokens"]
            self.api_cost += cost
        else:
            self.unknown_usage_calls += 1
        req["api_cost_usd"] = cost
        reason = None
        if data.get("http_status") != 200:
            reason = data.get("error") or "HTTP request failed"
        else:
            try:
                req["answers"] = validate(raw)
            except (ValueError, TypeError, KeyError) as exc:
                reason = str(exc)
            if req["resolved_model"] != self.cfg.model:
                self.fatal_reason = "Resolved model differs from pinned jev-1.13.0; comparison stopped"
                reason = self.fatal_reason
                slot = self._slot(req["slot_id"])
                slot["model_mismatch"] = True
                self._stop(self.fatal_reason, allow_dispatch=False)
        if req["resolved_model"]:
            self.returned_models.add(req["resolved_model"])
        req["eligible"] = (reason is None and req["snapshot_response_age_s"] <= self.cfg.max_entry_age_s
                           and self.allow_frozen_dispatch and not self.fatal_reason)
        req["reason"] = reason or ("Response age exceeds 3s; forecast retained, trade ineligible"
            if req["snapshot_response_age_s"] > self.cfg.max_entry_age_s else
            "New entries stopped" if not self.allow_frozen_dispatch else "Eligible fixed-size direction forecast")
        slot = self._slot(req["slot_id"])
        if req["eligible"]:
            self._ready_ticket(slot, "operational", req["arm"], at)
        else:
            self.tickets[f"{slot['id']}:operational:{req['arm']}"].update(status="ineligible", reason=req["reason"])
        self.emit("api_response", req["id"], {**copy.deepcopy(data), "resolved_model": req["resolved_model"],
            "response_latency_s": req["response_latency_s"], "snapshot_response_age_s": req["snapshot_response_age_s"],
            "eligible": req["eligible"], "reason": req["reason"], "usage": usage, "api_cost_usd": cost,
            "cost_allocation": "Once globally; this arm only. Shadow question included. Timing scenarios are alternatives."})
        self.decisions.append({"request_id": req["id"], "slot_id": req["slot_id"], "arm": req["arm"],
            "resolved_model": req["resolved_model"], "answers": copy.deepcopy(req["answers"]), "reason": req["reason"]})
        self._stats_cache = None

    def _slot(self, sid):
        return next(s for s in self.slots if s["id"] == sid)

    def _resolve_common(self, slot):
        if slot["common_resolved"] or not slot["snapshot"]:
            return
        reqs = [self.requests[slot["requests"][a]] for a in ARMS]
        if any(r["response"] is None for r in reqs):
            return
        slot["common_resolved"] = True
        if all(r["eligible"] for r in reqs) and not slot["model_mismatch"]:
            ready = max(r["response_at"] for r in reqs)
            for system in (*ARMS, *CONTROLS):
                self._ready_ticket(slot, "common", system, ready)
        else:
            for system in (*ARMS, *CONTROLS):
                self.tickets[f"{slot['id']}:common:{system}"].update(status="ineligible", reason="Paired valid, timely responses unavailable")
        self.emit("common_readiness", slot["id"], {"slot_id": slot["id"],
            "eligible": all(r["eligible"] for r in reqs) and not slot["model_mismatch"],
            "response_at": {r["arm"]: r["response_at"] for r in reqs}})
        self._stats_cache = None

    def _ready_ticket(self, slot, timing, system, ready_at):
        ticket = self.tickets[f"{slot['id']}:{timing}:{system}"]
        if system in ARMS:
            req = self.requests[slot["requests"][system]]
            sign = 1 if req["answers"]["direction_300s"]["choice"] == "UP" else -1
        elif system == "cash":
            sign = 0
        elif system == "momentum":
            r = slot["snapshot"]["compact"]["completed_candle_close_returns"]["5"]["return_bps"]
            sign = 1 if r > 0 else -1 if r < 0 else 0
        else:
            sign = 1 if system == "always_UP" else -1
        qty = math.floor(1000 / slot["snapshot"]["compact"]["mid_usd"] * 10 ** self.cfg.size_decimals) / 10 ** self.cfg.size_decimals
        ticket.update(sign=sign, ready_at=ready_at, entry_arrival_at=ready_at + self.cfg.order_delay_s,
            entry_expires_at=ready_at + self.cfg.entry_wait_s, quantity_btc=qty,
            ready_wall=slot["t0_wall"] + ready_at - slot["t0"], status="pending_entry" if sign else "cash",
            reason="Waiting for received executable depth" if sign else "Cash control" if system == "cash" else "Zero momentum abstains",
            net_paper_usd=0.0 if not sign else None)
        self.emit("paper_intent", ticket["id"], ticket)

    def _on_quote(self, q):
        for slot in self.slots:
            if not slot["snapshot"] or (slot["primary"] is not None and slot["sensitivity"] is not None):
                continue
            if q["feed"] == "fast":
                if q["at"] <= slot["deadline"] and q["wall"] <= slot["deadline_wall"] and slot["primary"] is None:
                    slot["candidate"] = quote_ref(q)
                if (slot["sensitivity"] is None and slot["deadline"] < q["at"] <= slot["deadline"] + self.cfg.execution_buffer_s
                        and quote_fresh(q, q["at"], q["wall"], self.cfg, self.cfg.endpoint_max_age_s)):
                    self._label(slot, q, sensitivity=True)
        if not quote_fresh(q, self.now, self.wall, self.cfg):
            return
        for ticket in self.tickets.values():
            if ticket["status"] == "pending_entry" and ticket["entry_arrival_at"] <= q["at"] <= ticket["entry_expires_at"]:
                # This is one 1x account per scenario/system. Delayed exits cannot
                # silently create overlapping leverage in the next cohort.
                if any(t["id"] != ticket["id"] and t["status"] == "open" and t["timing"] == ticket["timing"]
                       and t["system"] == ticket["system"] for t in self.tickets.values()):
                    ticket["reason"] = "Prior cohort still has paper exposure"
                    continue
                self._fill(ticket, q, entry=True)
            if ticket["status"] == "open" and q["at"] >= ticket["exit_arrival_at"]:
                self._fill(ticket, q, entry=False)

    def _fill(self, ticket, q, entry):
        sign = ticket["sign"] if entry else -ticket["sign"]
        fill = walk(q["book"], "BUY" if sign > 0 else "SELL", ticket["quantity_btc"], self.cfg.adverse_slippage_bps)
        if fill is None:
            ticket["reason"] = "Insufficient published depth; awaiting an executable quote"
            return
        fill.update(quote=quote_ref(q), filled_at=q["at"], filled_wall=q["wall"],
            quote_receipt_age_s=self.now - q["at"], quote_exchange_age_s=q["wall"] - q["exchange_ms"] / 1000,
            order_arrival_at=ticket["entry_arrival_at"] if entry else ticket["exit_arrival_at"],
            fee_usd=abs(fill["price"] * ticket["quantity_btc"]) * self.cfg.fee_bps / 10000,
            fee_assumption_version=self.cfg.fee_assumption_version)
        ticket["entry" if entry else "exit"] = fill
        ticket.update(status="open" if entry else "closed", reason="Original snapshot deadline exit pending" if entry else "Delayed executable trade closed")
        self.fills.append({"ticket_id": ticket["id"], "leg": "entry" if entry else "exit", **copy.deepcopy(fill)})
        self.emit("paper_fill", f"{ticket['id']}:{'entry' if entry else 'exit'}", self.fills[-1])
        self._stats_cache = None

    def _label(self, slot, q, sensitivity=False):
        key = "sensitivity" if sensitivity else "primary"
        mid = q["mid"]
        start = slot["snapshot"]["compact"]["mid_usd"]
        r = endpoint_return(start, mid)
        label = {"status": "known", "quote": quote_ref(q), "start_mid_usd": start,
            "end_mid_usd": mid, "return_bps": r, "direction": "UP" if mid > start else "DOWN" if mid < start else "FLAT",
            "bucket": bucket(r), "quote_age_at_deadline_s": slot["deadline"] - q["at"] if not sensitivity else None,
            "delay_after_deadline_s": q["at"] - slot["deadline"] if sensitivity else None}
        slot[key] = label
        self.emit("endpoint_sensitivity" if sensitivity else "endpoint_primary", slot["id"], {"slot_id": slot["id"], **label})
        self._stats_cache = None

    def _funding(self, ticket):
        if ticket["entry"] is None:
            return
        end_wall = ticket["exit"]["filled_wall"] if ticket["exit"] else self.wall
        start_wall = ticket["entry"]["filled_wall"]
        hour = (int(start_wall) // 3600 + 1) * 3600
        while hour <= end_wall:
            key = str(hour)
            if key not in ticket["funding"]:
                # Oracle must already have been received by the funding hour.
                rows = [r for r in self.market.contexts if r["wall"] <= hour and hour - r["wall"] <= 60 and r["oracle_usd"]]
                oracle = rows[-1] if rows else None
                ticket["funding"][key] = {"hour": hour, "oracle_usd": oracle["oracle_usd"] if oracle else None,
                    "oracle_input_id": oracle["id"] if oracle else None, "settled": False, "cost_usd": None}
            due = ticket["funding"][key]
            rate = self.rates.get(hour)
            if not due["settled"] and due["oracle_usd"] is not None and rate:
                due.update(settled=True, rate=rate["rate"], rate_input_id=rate["receipt_id"],
                           cost_usd=ticket["sign"] * ticket["quantity_btc"] * due["oracle_usd"] * rate["rate"])
                self.emit("paper_funding", f"{ticket['id']}:{key}", {"ticket_id": ticket["id"], **due})
                self._stats_cache = None
            hour += 3600
        ticket["funding_complete"] = all(d["settled"] for d in ticket["funding"].values())
        ticket["funding_cost_usd"] = sum(d["cost_usd"] for d in ticket["funding"].values()) if ticket["funding_complete"] else None
        if ticket["exit"]:
            # Crossing and slippage are already embedded in entry/exit prices.
            ticket["gross_fill_pnl_usd"] = ticket["sign"] * ticket["quantity_btc"] * (ticket["exit"]["price"] - ticket["entry"]["price"])
            ticket["fees_usd"] = ticket["entry"]["fee_usd"] + ticket["exit"]["fee_usd"]
            ticket["spread_depth_attribution_usd"] = sum(ticket[k]["crossing_attribution_usd"] for k in ("entry", "exit"))
            ticket["slippage_attribution_usd"] = sum(ticket[k]["slippage_attribution_usd"] for k in ("entry", "exit"))
            ticket["net_paper_usd"] = ticket["gross_fill_pnl_usd"] - ticket["fees_usd"] - ticket["funding_cost_usd"] if ticket["funding_complete"] else None

    def _advance(self):
        for slot in self.slots:
            self._resolve_common(slot)
            if self.now >= slot["deadline"] and slot["primary"] is None:
                q = slot["candidate"]
                if slot["snapshot"] and quote_fresh(q, slot["deadline"], slot["deadline_wall"], self.cfg, self.cfg.endpoint_max_age_s):
                    self._label(slot, q)
                else:
                    slot["primary"] = {"status": "unknown", "reason": "No accepted fresh quote received by the original deadline" if slot["snapshot"] else slot["invalid_reason"]}
                    self.emit("endpoint_primary", slot["id"], {"slot_id": slot["id"], **slot["primary"]})
                    self._stats_cache = None
            if self.now >= slot["deadline"] + self.cfg.execution_buffer_s and slot["sensitivity"] is None:
                slot["sensitivity"] = {"status": "unknown", "reason": "No fresh post-deadline quote inside the predeclared 8s sensitivity buffer"}
        for ticket in self.tickets.values():
            if ticket["status"] == "pending_entry" and self.now > ticket["entry_expires_at"]:
                ticket.update(status="missed_entry", reason="No eligible depth before fixed entry expiry")
                self.emit("paper_entry_missed", ticket["id"], ticket)
                self._stats_cache = None
            if (ticket["status"] == "open" or (ticket["status"] == "closed" and
                    ("gross_fill_pnl_usd" not in ticket or not ticket["funding_complete"]))):
                self._funding(ticket)
        if self.status == "running":
            self._schedule()
        if self.status == "stopping" and self.drain_until is not None and self.now >= self.drain_until:
            for req in self.requests.values():
                if req["response"] is None:
                    self._missing_request(req, "Drain ended without response")
            for slot in self.slots:
                self._resolve_common(slot)
            for ticket in self.tickets.values():
                if ticket["status"] in ("awaiting_model", "awaiting_pair", "pending_entry"):
                    ticket.update(status="ineligible", reason="Drain ended without eligible entry")
            self.status, self.allow_frozen_dispatch = "stopped", False
            exposed = sum(t["status"] == "open" for t in self.tickets.values())
            self.reason = ("Fixed target collected" if len(self.slots) == self.cfg.sample_target else "Paused; remaining target is preserved") + (
                f"; {exposed} unresolved paper positions retained" if exposed else "; final horizon and buffer drained")
            self.emit("lifecycle", "drained", {"status": self.status, "reason": self.reason,
                "scheduled": len(self.slots), "target": self.cfg.sample_target, "unresolved_positions": exposed})
            self._stats_cache = None

    def report(self):
        from .diagnostic_stats import summarize
        if self._stats_cache is None:
            self._stats_cache = summarize(self)
        return copy.deepcopy(self._stats_cache)

    def view(self):
        latest = self.slots[-1] if self.slots else None
        current_arms = {a: self.requests[latest["requests"][a]] for a in ARMS} if latest and latest["requests"] else {}
        q = self.market.latest(self.now, self.wall, self.seq)
        return {"reducer_version": 9, "protocol_id": PROTOCOL, "session_id": self.session_id,
            "mode": self.mode, "source": self.source, "status": self.status, "reason": self.reason,
            "now": self.now, "wall": self.wall, "config": self.cfg.public(), "config_hash": self.config_identity,
            "prompt_hash": self.prompt_identity, "segment": self.segment, "sample_target": self.cfg.sample_target,
            "scheduled": len(self.slots), "scored": sum(s["primary"] is not None and s["primary"]["status"] == "known" for s in self.slots),
            "pending": sum(s["primary"] is None for s in self.slots),
            "unknown_endpoints": sum(s["primary"] is not None and s["primary"]["status"] == "unknown" for s in self.slots),
            "next_slot_at": self.next_slot_at, "drain_until": self.drain_until,
            "requests": self.request_count, "api_cost": self.api_cost, "unknown_usage_calls": self.unknown_usage_calls,
            "returned_models": sorted(self.returned_models), "requested_model": self.cfg.model,
            "latest_arms": copy.deepcopy(current_arms), "last_snapshot": copy.deepcopy(latest["snapshot"]) if latest else None,
            "latest_primary": copy.deepcopy(latest["primary"]) if latest else None,
            "latest_sensitivity": copy.deepcopy(latest["sensitivity"]) if latest else None,
            "feed_age": self.now - q["at"] if q else None, "latest_quote": quote_ref(q) if q else None,
            "data_quality": {"gaps": self.market.gaps, "duplicates": self.market.duplicates, "invalid": self.market.invalid,
                             "bootstrap_trades_excluded": self.market.bootstrap_trades, "side_verified": False},
            "fatal_reason": self.fatal_reason, "baseline": copy.deepcopy(self.baseline), "report": self.report(),
            "slot_table": [{k: s[k] for k in ("id", "number", "segment", "t0_wall", "deadline_wall", "schedule_lag_s", "status", "invalid_reason", "primary", "sensitivity", "model_mismatch")} for s in self.slots],
            "tickets": copy.deepcopy([t for i, t in enumerate(self.tickets.values()) if
                i >= len(self.tickets) - 60 or t["status"] in ("open", "pending_entry") or not t["funding_complete"]]),
            "ticket_display_note": "Most recent 60 rows plus all open/unsettled tickets; complete history is in the export.", "portfolios": {}}

    def export_data(self):
        return {"protocol_id": PROTOCOL, "config": self.cfg.public(), "baseline": self.baseline,
                "slots": self.slots, "requests": self.requests, "tickets": self.tickets, "report": self.report()}
