import asyncio
import copy
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
from concurrent.futures import ThreadPoolExecutor
import httpx
import pytest
from jevpaper.config import Config, ROOT, digest
from jevpaper.core import Core
from jevpaper.engine import ProcessLock, public_info
from jevpaper.fixture import answer, candle_fixture
from jevpaper.jev import call_once, payload, questions, validate
from jevpaper.journal import Journal
from jevpaper.market import Book, Market, parse_book, walk
from jevpaper.replay import replay, verify_session
from jevpaper.security import Redactor
from jevpaper.simulator import Portfolio

BASE = 1800000000.0  # exact hour, stable fixture clock


def bookmsg(t, mid=65000, qty=2):
    return {"channel": "l2Book", "data": {"coin": "BTC", "time": int((BASE + t) * 1000),
            "levels": [[{"px": str(mid - 1 - i), "sz": str(qty), "n": 1} for i in range(4)],
                       [{"px": str(mid + 1 + i), "sz": str(qty), "n": 1} for i in range(4)]]}}


def event(t, kind, data=None, identity=None):
    return {"id": identity or f"{kind}:{t}:{digest(data)}", "at": t, "wall": BASE + t,
            "kind": kind, "data": data or {}}


def warmed(cfg=None):
    c = Core(cfg or Config(), "test")
    for i in range(121):
        c.apply(event(i / 2, "market", bookmsg(i / 2)))
    c.apply(event(60, "candle_history", {"candles": candle_fixture(BASE + 60, c.cfg.indicator_history_bars)}))
    return c


def request(c, t=60, reqid="r", group="g", attempt=1, snapshot=None):
    snap = snapshot or c.make_snapshot()
    assert snap is not None
    c.apply(event(t, "request_start", {"id": reqid, "group_id": group, "attempt": attempt,
                  "snapshot": snap, "payload": payload(c.cfg, snap), "t0": 60, "t0_wall": BASE + 60}))
    return snap


def response(c, t=60.2, choice="LONG", reqid="r", raw=None, status=200):
    raw = raw if raw is not None else answer(0, choice)
    return c.apply(event(t, "response", {"request_id": reqid, "http_status": status,
                                       "raw": raw, "raw_text": json.dumps(raw)}))


def enter(choice="LONG", cfg=None):
    c = warmed(cfg)
    request(c)
    response(c, choice=choice)
    c.apply(event(60.6, "market", bookmsg(60.6)))
    assert c.portfolios["jev_30s"].position
    return c


def finish(c, price=65000):
    for i in range(61, 91):
        c.apply(event(i, "market", bookmsg(i, price)))
    # Original deadline 90, exit arrival 90.25. Only a later book can fill.
    c.apply(event(90.5, "market", bookmsg(90.5, price)))
    return c.portfolios["jev_30s"]


def test_questions_include_each_horizon_and_only_three_choices():
    for h in (1, 5, 10, 30, 60):
        q = questions()[f"action_{h}s"]
        assert f"{h}-second horizon" in q["instructions"]
        assert set(q["criteria"]) == {"LONG", "SHORT", "NO_TRADE"}


def test_features_are_as_of_receipt_exchange_and_sequence():
    c = warmed()
    original = c.make_snapshot()
    c.market.trades.append({"at": 61, "wall": BASE + 61, "exchange_ms": int((BASE + 59) * 1000),
                           "qty": 999, "px": 90000, "side": "B", "seq": 1})
    assert c.make_snapshot() == original
    c.market.trades.append({"at": 59, "wall": BASE + 59, "exchange_ms": int((BASE + 61) * 1000),
                           "qty": 999, "px": 90000, "side": "B", "seq": 1})
    assert c.make_snapshot() == original


def test_history_gap_resets_warmup():
    c = warmed()
    c.apply(event(64, "market", bookmsg(64)))
    assert not c.market.ready(64, BASE + 64)
    assert c.market.gaps == 1


def test_no_fill_before_response_then_order_delay():
    c = warmed()
    request(c)
    c.apply(event(60.1, "market", bookmsg(60.1)))
    assert not c.fills
    response(c, 60.2)
    c.apply(event(60.4, "market", bookmsg(60.4)))
    assert not c.fills
    c.apply(event(60.46, "market", bookmsg(60.46)))
    assert c.portfolios["jev_30s"].position["entry_at"] >= 60.45


def test_book_received_after_arrival_but_generated_before_cannot_fill():
    c = warmed()
    request(c)
    response(c)
    c.apply(event(60.5, "market", bookmsg(60.3)))
    assert not c.fills


def test_deadline_remains_snapshot_plus_30_not_response_plus_30():
    c = warmed()
    request(c)
    response(c, 62.0)
    c.apply(event(62.5, "market", bookmsg(62.5)))
    assert c.portfolios["jev_30s"].position["deadline"] == 90


@pytest.mark.parametrize("arrival", [63.1, 90, 91])
def test_expired_or_stale_answers_cannot_trade(arrival):
    c = warmed()
    request(c)
    for i in range(61, int(arrival) + 1):
        c.apply(event(i, "market", bookmsg(i)))
    response(c, arrival)
    assert not c.portfolios["jev_30s"].pending
    assert c.horizon_expired["30"] == 1
    assert c.api_cost > 0


@pytest.mark.parametrize("choice", ["LONG", "SHORT"])
def test_flat_price_roundtrip_loses_costs(choice):
    p = finish(enter(choice))
    assert len(p.trades) == 1
    assert p.trades[0]["net_pnl"] < -1
    assert p.equity() == pytest.approx(p.initial + p.realized_gross - p.fees)
    # No separate spread/slippage subtraction from the P&L equation.
    assert p.trades[0]["net_pnl"] == pytest.approx(p.realized_gross - p.fees)


@pytest.mark.parametrize("choice,price", [("LONG", 66000), ("SHORT", 64000)])
def test_long_and_short_profit_equations(choice, price):
    p = finish(enter(choice), price)
    t = p.trades[0]
    sign = 1 if choice == "LONG" else -1
    assert t["gross_pnl"] == pytest.approx(sign * t["qty"] * (t["exit_price"] - t["entry_price"]))
    assert t["net_pnl"] > 10


def test_depth_walk_and_insufficient_liquidity():
    b = Book(0, 0, 0, 1, [[99, 1], [98, 2]], [[101, 1], [102, 2]])
    assert walk(b, "BUY", 2, 0)["price"] == 101.5
    assert walk(b, "SELL", 2, 0)["price"] == 98.5
    assert walk(b, "BUY", 4, 0) is None


def test_insufficient_entry_depth_is_rejected():
    c = warmed()
    request(c)
    response(c)
    outputs = c.apply(event(60.6, "market", bookmsg(60.6, qty=.00001)))
    assert not c.portfolios["jev_30s"].position
    assert any(o["kind"] == "order_cancel" for o in outputs)


def test_failed_exit_retains_exposure_and_retries_on_next_book():
    c = enter()
    c.apply(event(90, "tick"))
    c.apply(event(90.5, "market", bookmsg(90.5, qty=.00001)))
    p = c.portfolios["jev_30s"]
    assert p.position and p.pending["kind"] == "EXIT"
    c.apply(event(91, "market", bookmsg(91)))
    assert p.position is None
    assert len(p.trades) == 1


@pytest.mark.parametrize("sign,rate,expected", [(1,.001,-65), (-1,.001,65), (1,-.001,65)])
def test_funding_sign_uses_oracle_not_mid(sign, rate, expected):
    p = Portfolio("jev", 10000)
    p.funding_due["f"] = {"position_id": "x", "wall": 3600, "qty": 1, "sign": sign, "settled": False}
    emitted = []
    p.settle_funding({"3600": rate}, [{"wall": 3599, "oracle": 65000}], lambda *a: emitted.append(a))
    assert p.funding == expected
    assert p.funding_estimated
    p.settle_funding({"3600": rate}, [{"wall": 3599, "oracle": 65000}], lambda *a: emitted.append(a))
    assert len(emitted) == 1


def test_missing_funding_is_incomplete_and_future_oracle_not_used():
    p = Portfolio("jev", 10000)
    p.funding_due["f"] = {"position_id": "x", "wall": 3600, "qty": 1, "sign": 1, "settled": False}
    p.settle_funding({"3600": .001}, [{"wall": 3601, "oracle": 65000}], lambda *a: None)
    assert p.metrics(65000, 10)["funding_incomplete"]
    assert p.metrics(65000, 10)["fully_net_estimate"] is None


def test_delayed_funding_timestamp_matches_actual_exposure_interval():
    p = Portfolio("jev", 10000)
    p.trades.append({"id": "closed", "qty": 1, "direction": "LONG", "entry_exchange_wall": 3600.02,
                     "exit_exchange_wall": 3600.2, "funding": 0, "net_pnl": 0})
    p.settle_funding({"3600": {"rate": .001, "time": 3600.091}},
                     [{"wall": 3599.8, "oracle": 65000}], lambda *a: None)
    assert p.funding == -65
    assert p.trades[0]["net_pnl"] == -65
    assert p.funding_due["closed:3600"]["settlement_time"] == 3600.091


def test_position_exited_before_reported_funding_time_does_not_pay():
    p = Portfolio("jev", 10000)
    p.trades.append({"id": "closed", "qty": 1, "direction": "LONG", "entry_exchange_wall": 3599,
                     "exit_exchange_wall": 3600.05, "funding": 0, "net_pnl": 0})
    p.funding_due["closed:3600"] = {"position_id": "closed", "wall": 3600, "qty": 1, "sign": 1, "settled": False}
    p.settle_funding({"3600": {"rate": .001, "time": 3600.091}}, [], lambda *a: None)
    assert p.funding == 0
    assert p.funding_due["closed:3600"]["settled"]
    assert not p.metrics(65000, 10)["funding_incomplete"]


def test_funding_history_preserves_milliseconds():
    c = Core(Config(), "funding")
    c.apply(event(1, "funding_history", {"rates": [{"time": 3600091, "fundingRate": .001}]}))
    assert c.rates["3600"]["time"] == 3600.091


def test_feed_clock_skew_is_explicit_but_receipt_causality_is_strict():
    m = Market(Config())
    msg = bookmsg(1)
    msg["data"]["time"] += 750
    b = m.ingest(msg, 1, BASE + 1, 1)
    assert b and b.fresh(1, BASE + 1, Config())
    assert not b.fresh(.9, BASE + 1, Config())
    msg = bookmsg(2)
    msg["data"]["time"] += 3000
    assert m.ingest(msg, 2, BASE + 2, 2) is None


def test_hour_crossing_registers_missing_funding_before_exit():
    p = Portfolio("jev", 10000)
    p.position = {"id": "p", "entry_wall": 3590, "funding_checked_wall": 3590,
                  "qty": 1, "sign": 1, "deadline": 9999}
    p.advance(20, 3601, Config(), lambda *a: None)
    assert len(p.funding_due) == 1


def test_no_trade_and_ignored_holding_calls_still_cost_money():
    c = enter()
    original_deadline = c.portfolios["jev_30s"].position["deadline"]
    before = c.api_cost
    request(c, 61, reqid="r2", group="g2")
    response(c, 61.2, "NO_TRADE", reqid="r2")
    assert c.api_cost == pytest.approx(before * 2)
    assert c.request_count == 2
    assert c.portfolios["jev_30s"].position["deadline"] == original_deadline
    assert len([f for f in c.fills if f["strategy"] == "jev_30s"]) == 1


def test_repeated_events_and_responses_cannot_duplicate_orders_or_fills():
    c = enter()
    before = len([f for f in c.fills if f["strategy"] == "jev_30s"]), c.api_cost
    response(c, 61, reqid="r")
    msg = event(61.5, "market", bookmsg(61.5))
    c.apply(msg)
    c.apply(msg)
    assert (len([f for f in c.fills if f["strategy"] == "jev_30s"]), c.api_cost) == before


def test_disconnect_does_not_invent_exit_or_reset_last_mark():
    c = enter()
    c.apply(event(61, "market", bookmsg(61, 66000)))
    before = c.portfolios["jev_30s"].equity()
    c.apply(event(62, "gap"))
    c.apply(event(95, "tick"))
    assert c.portfolios["jev_30s"].position
    assert c.portfolios["jev_30s"].equity() == before


def test_stop_cancels_entry_and_records_unresolved_position():
    c = enter()
    c.apply(event(61, "command", {"command": "stop"}))
    c.apply(event(70, "tick"))
    assert c.status == "unresolved"
    assert c.portfolios["jev_30s"].position


def test_pause_keeps_exit_management_and_resume():
    c = enter()
    c.apply(event(61, "command", {"command": "pause"}))
    assert c.paused
    p = finish(c)
    assert not p.position
    c.apply(event(91, "command", {"command": "resume"}))
    assert not c.paused


def test_retries_count_towards_cap_and_unknown_usage_blocks_dollar_cap():
    c = warmed(replace(Config(), request_cap=2, dollar_cap=1))
    snapshot = request(c)
    response(c, status=429, raw={})
    assert c.unknown_usage_calls == 1
    assert "unknown" in c.limit_reason()
    request(c, 61, reqid="r2", attempt=2, snapshot=snapshot)
    assert c.request_count == 2
    assert "cap reached" in c.limit_reason()


@pytest.mark.parametrize("mutate", [
    lambda r: r["answers"]["action_30s"].update(choice="BUY"),
    lambda r: r["answers"]["action_30s"]["probabilities"].update(LONG=float("nan")),
    lambda r: r["answers"]["action_30s"].update(confidence=1.01),
    lambda r: r["usage"].update(input_tokens=-1),
    lambda r: r.pop("model"),
    lambda r: r["answers"].pop("action_1s"),
    lambda r: r["answers"]["action_30s"]["probabilities"].update(LONG=.01),
])
def test_malformed_answers_rejected(mutate):
    raw = answer(0)
    mutate(raw)
    with pytest.raises(ValueError):
        validate(raw)


def test_missing_usage_is_unknown_not_invented_zero():
    c = warmed()
    request(c)
    raw = answer(0, "NO_TRADE")
    raw.pop("usage")
    response(c, raw=raw)
    assert c.unknown_usage_calls == 1
    assert c.view()["portfolios"]["jev_30s"]["metrics"]["fully_net_estimate"] is None


def test_momentum_uses_original_snapshot_and_same_release_time():
    c = warmed()
    snap = c.make_snapshot()
    snap["returns_bps"]["30"] = -7
    request(c, snapshot=snap)
    c.apply(event(60.1, "market", bookmsg(60.1, 68000)))
    response(c, 60.2, "LONG")
    assert c.portfolios["jev_30s"].pending["side"] == "BUY"
    assert c.portfolios["momentum_30s"].pending["side"] == "SELL"
    assert c.portfolios["momentum_30s"].pending["arrival_at"] == c.portfolios["jev_30s"].pending["arrival_at"]


def test_no_leverage_or_pyramiding():
    c = enter(cfg=replace(Config(), starting_equity_usd=1000, target_notional_usd=100000))
    p = c.portfolios["jev_30s"]
    assert p.position["price"] * p.position["qty"] + p.fees <= 1000
    assert not p.intent("extra", "LONG", 1, 61, BASE + 61, 91, BASE + 91, c.cfg, c.emit)


def test_journal_replay_export_and_restart_are_identical(tmp_path):
    cfg = Config()
    j = Journal(tmp_path / "test.sqlite")
    meta = {"id": "j", "reducer_version": 4, "config": cfg.public(), "mode": "evaluation", "source": "LIVE"}
    j.create_session(meta)
    c = Core(cfg, "j", "evaluation")
    for i in range(121):
        j.append_input(c, event(i / 2, "market", bookmsg(i / 2)))
    j.append_input(c, event(60, "candle_history", {"candles": candle_fixture(BASE + 60)}))
    snap = c.make_snapshot()
    j.append_input(c, event(60, "request_start", {"id": "r", "group_id": "g", "attempt": 1,
                 "snapshot": snap, "payload": payload(cfg, snap), "t0": 60, "t0_wall": BASE + 60}))
    raw = answer(0)
    j.append_input(c, event(60.2, "response", {"request_id": "r", "http_status": 200, "raw": raw}))
    j.append_input(c, event(60.6, "market", bookmsg(60.6)))
    restored, result = verify_session(j, "j")
    assert result["matches"]
    assert restored.view() == c.view()
    restart = event(80, "command", {"command": "restart"})
    j.append_input(c, restart)
    assert c.portfolios["jev_30s"].position
    assert not c.market.books
    assert verify_session(j, "j")[1]["matches"]
    assert j.export("j").startswith(b"PK")
    with pytest.raises(sqlite3.IntegrityError):
        j.db.execute("DELETE FROM events")
    j.close()


def test_unknown_inflight_request_after_restart_is_charged_unknown():
    c = warmed()
    request(c)
    c.apply(event(70, "command", {"command": "restart"}))
    assert c.unknown_usage_calls == 1
    assert c.requests["r"]["response"] is not None
    assert not c.portfolios["jev_30s"].pending


def test_credentials_redacted_from_http_response_journal_and_export(tmp_path):
    secret = "test-private-never-print-credential-12345"
    redactor = Redactor(secret)
    async def run():
        def handle(req):
            assert req.headers["Authorization"] == "Bearer " + secret
            return httpx.Response(401, json={"error": secret, "authorization": "Bearer " + secret})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await call_once(client, secret, {}, 1, redactor)
    result = asyncio.run(run())
    assert secret not in json.dumps(result)
    j = Journal(tmp_path / "safe.sqlite", redactor)
    j.create_session({"id": "safe", "reducer_version": 4, "config": Config().public(), "source": "LIVE", "mode": "development"})
    c = Core(Config(), "safe")
    j.append_input(c, event(0, "network_error", {"reason": secret, "authorization": "Bearer " + secret}))
    assert secret not in json.dumps(j.rows("safe"))
    import zipfile, io
    with zipfile.ZipFile(io.BytesIO(j.export("safe"))) as z:
        assert all(secret.encode() not in z.read(n) for n in z.namelist())
    j.close()


def test_http_timeout_and_malformed_body_safe():
    async def run():
        def timeout(req):
            raise httpx.ReadTimeout("sensitive detail", request=req)
        async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as client:
            r = await call_once(client, "local", {}, .1, Redactor("local"))
            assert r["error"] == "Request timeout"
            assert r["http_status"] is None
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text="not JSON"))) as client:
            r = await call_once(client, "local", {}, .1, Redactor("local"))
            assert r["raw"] is None
    asyncio.run(run())


def test_public_client_rejects_non_readonly_operation():
    async def run():
        with pytest.raises(ValueError):
            await public_info(None, {"type": "order"})
    asyncio.run(run())


def test_multiple_tabs_share_single_engine(monkeypatch):
    import jevpaper.engine as module
    created = []
    def fake_engine():
        value = object()
        created.append(value)
        return value
    monkeypatch.setattr(module, "_singleton", None)
    monkeypatch.setattr(module, "Engine", fake_engine)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: module.get_engine(), range(40)))
    assert len(created) == 1
    assert all(x is results[0] for x in results)


def test_second_process_cannot_open_same_ledger(tmp_path):
    path = tmp_path / "lock"
    a = ProcessLock(path)
    with pytest.raises(RuntimeError):
        ProcessLock(path)
    a.close()


def test_secret_paths_are_gitignored_and_sources_have_no_credentials():
    ignore = (ROOT / ".gitignore").read_text()
    assert ".env" in ignore.splitlines()
    assert ",env" in ignore.splitlines()
    assert (ROOT / ".env.example").read_text().strip() == "TYPESAFE_API_KEY="
    from jevpaper.security import read_key
    configured = read_key()
    if configured:
        paths = list((ROOT / "jevpaper").glob("*.py")) + list((ROOT / "tests").glob("*.py")) + [ROOT / "app.py", ROOT / "config.json"]
        assert all(configured not in p.read_text(encoding="utf-8") for p in paths)
