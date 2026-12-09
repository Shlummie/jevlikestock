"""Isolated paper margin, using public mark observations and published depth."""
import base64
import json
import math
import zlib
from .market import walk
from .simulator import Portfolio


def parse_margin_meta(raw):
    meta = raw[0] if isinstance(raw, list) else raw
    asset = next(a for a in meta["universe"] if a["name"] == "BTC")
    decimals = asset["szDecimals"]
    table_id = asset.get("marginTableId", asset["maxLeverage"])
    table = dict(meta.get("marginTables", [])).get(table_id)
    tiers = table["marginTiers"] if table else ([{"lowerBound": 0, "maxLeverage": table_id}] if table_id < 50 else [])
    parsed = [{"lower": float(t["lowerBound"]), "max_leverage": float(t["maxLeverage"])} for t in tiers]
    if (not isinstance(decimals, int) or not 0 <= decimals <= 8 or not parsed or parsed[0]["lower"] != 0
            or any(not math.isfinite(v) or v < 0 for t in parsed for v in t.values())
            or any(t["max_leverage"] < 1 for t in parsed)
            or any(b["lower"] <= a["lower"] or b["max_leverage"] > a["max_leverage"] for a, b in zip(parsed, parsed[1:]))):
        raise ValueError("Invalid BTC margin metadata")
    return {"size_decimals": decimals, "table_id": table_id, "tiers": parsed,
            "asset_max_leverage": float(asset["maxLeverage"])}


def margin_requirements(notional, meta):
    deduction = 0.0
    rate = 1 / (2 * meta["tiers"][0]["max_leverage"])
    max_leverage = meta["tiers"][0]["max_leverage"]
    for tier in meta["tiers"][1:]:
        if notional < tier["lower"]:
            break
        new_rate = 1 / (2 * tier["max_leverage"])
        deduction += tier["lower"] * (new_rate - rate)
        rate, max_leverage = new_rate, tier["max_leverage"]
    return max_leverage, max(0, notional * rate - deduction)


class MarkFeed:
    def __init__(self):
        self.values = {}
        self.last_transport_at = None
        self.last_mark_at = None

    def reset(self):
        self.values = {}
        self.last_transport_at = self.last_mark_at = None

    def ingest(self, data, at):
        if isinstance(data, str):
            raw = base64.b64decode(data, validate=True)
            decoder = zlib.decompressobj(-15)
            decoded = decoder.decompress(raw, 8_000_001)
            if len(decoded) > 8_000_000 or decoder.unconsumed_tail or not decoder.eof:
                raise ValueError("Oversized or incomplete mark message")
            data = json.loads(decoded)
        if not isinstance(data, dict):
            raise ValueError("Invalid fastAssetCtxs message")
        btc = data.get("BTC", {})
        if not isinstance(btc, dict):
            raise ValueError("Invalid BTC mark update")
        if "markPx" in btc:
            mark = float(btc["markPx"])
            if not math.isfinite(mark) or mark <= 0:
                raise ValueError("Invalid mark")
            self.values["markPx"] = mark
            self.last_mark_at = at
        self.last_transport_at = at
        return self.values.get("markPx")

    def healthy(self, at, timeout):
        return ("markPx" in self.values and self.last_transport_at is not None
                and 0 <= at - self.last_transport_at <= timeout)


class LeveragedPortfolio(Portfolio):
    def __init__(self, name, initial, carry=None):
        super().__init__(name, initial)
        carry = carry or {}
        self.peak = max(initial, carry.get("peak", initial))
        self.drawdown = carry.get("drawdown", 0)
        self.origin = carry.get("origin", initial)
        self.retired = carry.get("retired", False)
        self.retire_reason = carry.get("retire_reason", "")
        self.liquidations = 0
        self.liquidation_adjustment = 0.0
        self.uncovered_deficit = 0.0
        self.notional_seconds = 0.0
        self.midpoint_gross = 0.0
        self.mark_path_incomplete = False
        self.history_incomplete = carry.get("history_incomplete", False)
        self.run_peak = initial
        self.run_drawdown = 0.0
        self.margin_meta = None
        self.mark_healthy = False
        self.api_expense = 0.0

    def equity(self, mid=None):
        return super().equity(mid) + self.liquidation_adjustment

    def isolated_equity(self, mark):
        p = self.position
        return (p["collateral"] - p["entry_fee"] + p["funding"] +
                p["sign"] * p["qty"] * (mark - p["price"])) if p else None

    def advance(self, now, wall, cfg, emit):
        if self.position and self.last_mark:
            self.notional_seconds += self.position["qty"] * self.last_mark * max(0, now - self.last_at)
        super().advance(now, wall, cfg, emit)

    def entry(self, order_id, action, qty, now, wall, deadline, deadline_wall, cfg, emit, details):
        if self.retired or self.equity() - self.api_expense < cfg.collateral_usd:
            self.retired = True
            self.retire_reason = self.retire_reason or "Insufficient equity for fixed isolated collateral"
            return False
        if not self.intent(order_id, action, qty, now, wall, deadline, deadline_wall, cfg, emit):
            return False
        self.pending.update(details, collateral=cfg.collateral_usd)
        # This event records the margin-specific fields alongside the inherited order.
        emit("margin_intent", order_id, dict(self.pending))
        return True

    def on_book(self, book, now, wall, cfg, emit):
        self._funding_until(book.exchange_ms / 1000, emit)
        o = self.pending
        if not o or not book.fresh(now, wall, cfg):
            return
        if book.at <= o["arrival_at"] or book.exchange_ms / 1000 < o["arrival_wall"]:
            return
        entry = o["kind"] == "ENTRY"
        if entry and (now >= o["expires_at"] or now + cfg.minimum_holding_s >= o["deadline"]):
            self.cancel_entry("Entry deadline expired", emit)
            return
        if entry and (not self.mark_healthy or not self.margin_meta or now - o["snapshot_at"] > cfg.max_entry_age_s):
            self.cancel_entry("Entry lost fresh mark, metadata, or original snapshot freshness", emit)
            return
        o["attempts"] += 1
        quote = walk(book, o["side"], o["qty"], cfg.adverse_slippage_bps)
        if quote is None:
            # Entries wait within the fixed two-second window; exits retain exposure.
            emit("depth_wait", f"{o['id']}:{o['attempts']}", {"strategy": self.name, "kind": o["kind"]})
            return
        value = o["qty"] * quote["price"]
        fee = value * cfg.fee_bps / 10000
        if entry:
            maximum, _ = margin_requirements(max(value, o["qty"] * self.last_mark), self.margin_meta)
            maximum = min(maximum, self.margin_meta["asset_max_leverage"])
            if (o["collateral"] - fee < max(value, o["qty"] * self.last_mark) / maximum
                    or self.equity() - self.api_expense < o["collateral"]):
                self.cancel_entry("Fill-time initial margin or fixed collateral unavailable", emit)
                return
        fill = {**o, **quote, "filled_at": now, "filled_wall": wall, "exchange_ms": book.exchange_ms,
                "book_seq": book.seq, "fee_usd": fee, "mid_usd": book.mid}
        emit("fill", o["id"] + ":fill", fill)
        self.fees += fee
        self.turnover += value
        self.slippage += quote["slippage_attribution_usd"]
        self.crossing += quote["crossing_attribution_usd"]
        if entry:
            self.position = {"id": o["id"], "sign": 1 if o["side"] == "BUY" else -1,
                "qty": o["qty"], "price": quote["price"], "entry_fee": fee, "entry_at": now,
                "entry_wall": wall, "entry_mid": book.mid, "entry_exchange_wall": book.exchange_ms / 1000,
                "deadline": o["deadline"], "deadline_wall": o["deadline_wall"],
                "funding_checked_wall": book.exchange_ms / 1000, "funding": 0,
                **{k: o[k] for k in ("collateral", "intended_notional", "target_leverage", "opportunity", "confidence")},
                "entry_crossing": quote["crossing_attribution_usd"], "entry_slippage": quote["slippage_attribution_usd"],
                "liquidated": False}
            self._expect_funding(book.exchange_ms // 3600000 * 3600, self.position, emit)
            self.pending = None
            self.check_margin(self.last_mark, now, wall, cfg, emit)
        else:
            self._close(quote["price"], book.mid, fee, now, wall, book.exchange_ms / 1000,
                        o.get("reason", "exit"), emit, quote)

    def _close(self, price, mid, exit_fee, now, wall, exchange_wall, reason, emit, quote=None, backstop=False):
        p = self.position
        gross = p["sign"] * p["qty"] * (price - p["price"])
        raw_net = gross - p["entry_fee"] - exit_fee + p["funding"]
        net = -p["collateral"] if backstop else max(-p["collateral"], raw_net)
        adjustment = net - raw_net
        self.liquidation_adjustment += adjustment
        self.uncovered_deficit += max(0, -p["collateral"] - raw_net)
        self.realized_gross += gross
        midpoint = p["sign"] * p["qty"] * (mid - p["entry_mid"])
        self.midpoint_gross += midpoint
        trade = {"id": p["id"], "strategy": self.name, "direction": "LONG" if p["sign"] == 1 else "SHORT",
            "qty": p["qty"], "entry_price": p["price"], "exit_price": None if backstop else price,
            "exit_valuation_mark": price if backstop else None, "entry_wall": p["entry_wall"], "exit_wall": wall,
            "entry_exchange_wall": p["entry_exchange_wall"], "exit_exchange_wall": exchange_wall,
            "entry_at": p["entry_at"], "exit_at": now, "deadline": p["deadline"],
            "gross_pnl": gross, "gross_midpoint_pnl": midpoint, "fees": p["entry_fee"] + exit_fee,
            "funding": p["funding"], "net_pnl": net, "liquidation_adjustment": adjustment,
            "crossing": p["entry_crossing"] + (quote or {}).get("crossing_attribution_usd", 0),
            "slippage": p["entry_slippage"] + (quote or {}).get("slippage_attribution_usd", 0),
            "reason": reason, "backstop_approximation": backstop, "liquidated": p["liquidated"],
            **{k: p[k] for k in ("collateral", "intended_notional", "target_leverage", "opportunity", "confidence")}}
        self.trades.append(trade)
        emit("trade", p["id"] + ":closed", trade)
        self.position = self.pending = None

    def check_margin(self, mark, now, wall, cfg, emit):
        if not self.position or not self.margin_meta or mark is None:
            return
        _, maintenance = margin_requirements(self.position["qty"] * mark, self.margin_meta)
        isolated = self.isolated_equity(mark)
        self.position.update(isolated_equity=isolated, maintenance_usd=maintenance)
        if isolated < maintenance:
            if not self.position["liquidated"]:
                self.position["liquidated"] = True
                self.liquidations += 1
                emit("liquidation", self.position["id"], {"strategy": self.name, "mark": mark,
                    "isolated_equity": isolated, "maintenance": maintenance})
            if isolated < maintenance * 2 / 3:
                # No invented exchange fill: explicit transfer/forfeiture approximation.
                self._close(mark, mark, 0, now, wall, wall, "Simulated backstop: isolated collateral forfeited", emit, backstop=True)
            else:
                self.request_exit(now, wall, cfg, "Simulated maintenance liquidation", emit)

    def settle_funding(self, rates, contexts, emit):
        super().settle_funding(rates, contexts, emit)
        # Late public settlement records can change a closed trade. Preserve the
        # declared isolated-loss cap and full-collateral backstop approximation.
        for trade in self.trades:
            raw = trade["gross_pnl"] - trade["fees"] + trade["funding"]
            desired = -trade["collateral"] if trade["backstop_approximation"] else max(-trade["collateral"], raw)
            adjustment = desired - raw
            delta = adjustment - trade["liquidation_adjustment"]
            if abs(delta) > 1e-10:
                self.liquidation_adjustment += delta
                trade.update(liquidation_adjustment=adjustment, net_pnl=desired)
                emit("isolated_funding_reconciliation", f"{trade['id']}:{trade['funding']}",
                     {"strategy": self.name, "trade_id": trade["id"], "net_pnl": desired, "adjustment": adjustment})
        self.uncovered_deficit = sum(max(0, -t["collateral"] - (t["gross_pnl"] - t["fees"] + t["funding"])) for t in self.trades)

    def metrics(self, mid, duration, api_cost=0, api_unknown=False):
        result = super().metrics(mid, duration, api_cost, api_unknown)
        incomplete = result["funding_incomplete"] or self.mark_path_incomplete
        if incomplete:
            result["fully_net_estimate"] = result["win_rate"] = result["average_net_trade"] = None
        result.update(gross_midpoint_pnl=self.midpoint_gross, liquidations=self.liquidations,
            liquidation_adjustment=self.liquidation_adjustment, uncovered_deficit_usd=self.uncovered_deficit,
            notional_time_usd_seconds=self.notional_seconds, retired=self.retired, retire_reason=self.retire_reason,
            mark_path_incomplete=self.mark_path_incomplete, cumulative_origin=self.origin,
            cumulative_net_pnl=None if self.history_incomplete else result["equity"] - api_cost - self.origin, cumulative_peak=self.peak,
            cumulative_net_worth=result["equity"] - api_cost,
            inherited_mark_path_uncertainty=self.history_incomplete,
            run_drawdown_usd=self.run_drawdown,
            unresolved_exposure=bool(self.position or self.pending),
            gross_midpoint_note="Backstop valuations use mark and do not represent executable fills")
        return result


def fixture_meta():
    return {"universe": [{"name": "BTC", "szDecimals": 5, "maxLeverage": 40, "marginTableId": 56}],
            "marginTables": [[56, {"marginTiers": [{"lowerBound": "0", "maxLeverage": 40},
                                                   {"lowerBound": "150000000", "maxLeverage": 20}]}]]}
