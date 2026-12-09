from __future__ import annotations
from dataclasses import asdict, dataclass, field
from .market import walk


@dataclass
class Portfolio:
    name: str
    initial: float
    realized_gross: float = 0
    fees: float = 0
    funding: float = 0
    turnover: float = 0
    slippage: float = 0
    crossing: float = 0
    position: dict | None = None
    pending: dict | None = None
    trades: list = field(default_factory=list)
    funding_due: dict = field(default_factory=dict)
    funding_estimated: bool = False
    peak: float = 0
    drawdown: float = 0
    exposure_seconds: float = 0
    last_at: float = 0
    entered_hold: bool = False
    last_mark: float | None = None

    def equity(self, mid=None):
        mid = mid if mid is not None else self.last_mark
        p = self.position
        u = p["sign"] * p["qty"] * (mid - p["price"]) if p and mid else 0
        return self.initial + self.realized_gross - self.fees + self.funding + u

    def intent(self, order_id, action, qty, now, wall, deadline, deadline_wall, cfg, emit):
        if self.position or self.pending or action == "NO_TRADE" or qty <= 0:
            return False
        self.pending = {"id": order_id, "strategy": self.name, "kind": "ENTRY",
                        "side": "BUY" if action == "LONG" else "SELL", "qty": qty,
                        "created_at": now, "created_wall": wall,
                        "arrival_at": now + cfg.order_delay_s,
                        "arrival_wall": wall + cfg.order_delay_s,
                        "deadline": deadline, "deadline_wall": deadline_wall,
                        "expires_at": min(now + cfg.entry_wait_s, deadline - cfg.minimum_holding_s),
                        "attempts": 0}
        emit("order", order_id, dict(self.pending))
        return True

    def cancel_entry(self, reason, emit):
        if self.pending and self.pending["kind"] == "ENTRY":
            emit("order_cancel", self.pending["id"] + ":cancel", {**self.pending, "reason": reason})
            self.pending = None

    def request_exit(self, now, wall, cfg, reason, emit):
        if not self.position or self.pending:
            return
        p = self.position
        order_id = p["id"] + ":exit"
        self.pending = {"id": order_id, "strategy": self.name, "kind": "EXIT",
                        "side": "SELL" if p["sign"] == 1 else "BUY", "qty": p["qty"],
                        "created_at": now, "created_wall": wall,
                        "arrival_at": now + cfg.order_delay_s,
                        "arrival_wall": wall + cfg.order_delay_s, "attempts": 0, "reason": reason}
        emit("order", order_id, dict(self.pending))

    def advance(self, now, wall, cfg, emit):
        if self.position:
            self.exposure_seconds += max(0, now - self.last_at)
        self.last_at = now
        if self.pending and self.pending["kind"] == "ENTRY" and now >= self.pending["expires_at"]:
            self.cancel_entry("Entry expired while waiting for eligible depth", emit)
        if self.position and now >= self.position["deadline"]:
            self.request_exit(now, wall, cfg, "Original snapshot horizon reached", emit)
        self._funding_until(wall, emit)

    def _expect_funding(self, boundary, p, emit):
        key = f"{p['id']}:{int(boundary)}"
        if key not in self.funding_due:
            self.funding_due[key] = {"position_id": p["id"], "wall": boundary,
                "qty": p["qty"], "sign": p.get("sign", 1 if p.get("direction") == "LONG" else -1),
                "settled": False}
            emit("funding_due", key, self.funding_due[key])

    def _funding_until(self, wall, emit):
        if self.position:
            p = self.position
            boundary = (int(p["funding_checked_wall"]) // 3600 + 1) * 3600
            while boundary <= wall:
                self._expect_funding(boundary, p, emit)
                boundary += 3600
            p["funding_checked_wall"] = max(wall, p["funding_checked_wall"])

    def on_book(self, book, now, wall, cfg, emit):
        # A reported funding timestamp may be milliseconds after the nominal hour.
        # Before any exit, record boundaries crossed on the exchange's own clock.
        self._funding_until(book.exchange_ms / 1000, emit)
        o = self.pending
        if not o or not book.fresh(now, wall, cfg):
            return
        # Receipt AND exchange generation must be after order arrival. Never reuse t0's quote.
        if book.at <= o["arrival_at"] or book.exchange_ms / 1000 < o["arrival_wall"]:
            return
        if o["kind"] == "ENTRY" and (now >= o["expires_at"] or now + cfg.minimum_holding_s >= o["deadline"]):
            self.cancel_entry("Entry deadline expired", emit)
            return
        o["attempts"] += 1
        quote = walk(book, o["side"], o["qty"], cfg.adverse_slippage_bps)
        if quote is None:
            if o["kind"] == "ENTRY":
                self.cancel_entry("Insufficient published depth", emit)
            else:
                emit("exit_retry", f"{o['id']}:{o['attempts']}", {"order_id": o["id"], "reason": "Insufficient depth; exposure retained"})
            return
        value = o["qty"] * quote["price"]
        fee = value * cfg.fee_bps / 10000
        if o["kind"] == "ENTRY" and value + fee > self.equity(book.mid) + 1e-8:
            self.cancel_entry("Insufficient paper equity for fully collateralized size and fee", emit)
            return
        fill = {**o, **quote, "filled_at": now, "filled_wall": wall,
                "exchange_ms": book.exchange_ms, "book_seq": book.seq, "fee_usd": fee}
        emit("fill", o["id"] + ":fill", fill)
        self.fees += fee
        self.turnover += value
        self.slippage += quote["slippage_attribution_usd"]
        self.crossing += quote["crossing_attribution_usd"]
        if o["kind"] == "ENTRY":
            self.position = {"id": o["id"], "sign": 1 if o["side"] == "BUY" else -1,
                             "qty": o["qty"], "price": quote["price"], "entry_fee": fee,
                             "entry_at": now, "entry_wall": wall, "deadline": o["deadline"],
                             "deadline_wall": o["deadline_wall"], "funding_checked_wall": book.exchange_ms / 1000,
                             "entry_exchange_wall": book.exchange_ms / 1000,
                             "funding": 0}
            # Confirm the current hour's actual settlement too: an entry just
            # after HH:00 can precede the exchange's first settlement block.
            self._expect_funding(book.exchange_ms // 3600000 * 3600, self.position, emit)
            if self.name == "buy_hold":
                self.entered_hold = True
        else:
            p = self.position
            gross = p["sign"] * p["qty"] * (quote["price"] - p["price"])
            self.realized_gross += gross
            trade = {"id": p["id"], "strategy": self.name, "direction": "LONG" if p["sign"] == 1 else "SHORT",
                     "qty": p["qty"], "entry_price": p["price"], "exit_price": quote["price"],
                     "entry_wall": p["entry_wall"], "exit_wall": wall,
                     "entry_exchange_wall": p["entry_exchange_wall"], "exit_exchange_wall": book.exchange_ms / 1000,
                     "gross_pnl": gross, "fees": p["entry_fee"] + fee, "funding": p["funding"],
                     "net_pnl": gross - p["entry_fee"] - fee + p["funding"]}
            self.trades.append(trade)
            emit("trade", p["id"] + ":closed", trade)
            self.position = None
        self.pending = None

    def settle_funding(self, rates, contexts, emit):
        lifetimes = list(self.trades) + ([self.position] if self.position else [])
        normalized = {k: v if isinstance(v, dict) else {"rate": v, "time": float(k)} for k, v in rates.items()}
        # Historical rates can arrive after a position closes. Reconstruct its
        # actual exposure interval from immutable fills, not current exposure.
        for p in lifetimes:
            start = p.get("entry_exchange_wall", p.get("entry_wall", 0))
            end = p.get("exit_exchange_wall", float("inf"))
            for hour, record in normalized.items():
                if start <= record["time"] < end:
                    self._expect_funding(int(hour), p, emit)
        for key, due in self.funding_due.items():
            if due["settled"]:
                continue
            record = normalized.get(str(int(due["wall"])))
            if record is None:
                continue
            settlement_time, rate = record["time"], record["rate"]
            lifetime = next((p for p in lifetimes if p["id"] == due["position_id"]), None)
            if lifetime:
                start = lifetime.get("entry_exchange_wall", lifetime.get("entry_wall", 0))
                end = lifetime.get("exit_exchange_wall", float("inf"))
                if not start <= settlement_time < end:
                    due.update(settled=True, amount=0, settlement_time=settlement_time,
                               valuation="No exposure at the published settlement timestamp")
                    emit("funding_not_owed", key + ":not-owed", {"strategy": self.name, **due})
                    continue
            # Context has no exchange timestamp. Its last receipt before the
            # settlement is a disclosed approximation of the settlement oracle.
            eligible = [c for c in contexts if c["wall"] <= settlement_time and settlement_time - c["wall"] <= 10]
            if not eligible:
                continue
            ctx = eligible[-1]
            value = -due["sign"] * due["qty"] * ctx["oracle"] * rate
            due.update(settled=True, rate=rate, oracle=ctx["oracle"], oracle_receipt_wall=ctx["wall"],
                       amount=value, settlement_time=settlement_time,
                       valuation="estimated: last public oracle observed <=10s before settlement")
            self.funding += value
            self.funding_estimated = True
            if self.position and self.position["id"] == due["position_id"]:
                self.position["funding"] += value
            for trade in self.trades:
                if trade["id"] == due["position_id"]:
                    trade["funding"] += value
                    trade["net_pnl"] += value
            emit("funding_cost", key + ":settled", {"strategy": self.name, **due})

    def metrics(self, mid, duration, api_cost=0, api_unknown=False):
        equity = self.equity(mid)
        net = equity - self.initial
        incomplete = any(not d["settled"] for d in self.funding_due.values())
        trade_nets = [t["net_pnl"] for t in self.trades]
        return {"strategy": self.name, "equity": equity, "net_trading_pnl": net,
                "realized_gross": self.realized_gross,
                "unrealized_pnl": equity - (self.initial + self.realized_gross - self.fees + self.funding),
                "fees": self.fees, "funding": self.funding,
                "funding_incomplete": incomplete, "funding_estimated": self.funding_estimated,
                "api_cost_estimate": api_cost, "fully_net_estimate": None if api_unknown or incomplete else net - api_cost,
                "drawdown_usd": self.drawdown, "exposure_pct": 100 * self.exposure_seconds / max(duration, 1),
                "turnover_usd": self.turnover, "trade_count": len(self.trades),
                "win_rate": sum(n > 0 for n in trade_nets) / len(trade_nets) if trade_nets and not incomplete else None,
                "average_net_trade": sum(trade_nets) / len(trade_nets) if trade_nets and not incomplete else None,
                "slippage_attribution": self.slippage, "crossing_attribution": self.crossing}
