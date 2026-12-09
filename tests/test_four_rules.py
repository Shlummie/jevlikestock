"""Causal and accounting tests with deterministic prices and no provider calls."""
import copy
import io
import json
import zipfile
from dataclasses import replace
from types import SimpleNamespace
import pytest
from jevpaper.config import ROOT, digest
from jevpaper.rules import RulesConfig, HORIZONS, candle_fixture, feature_rules, fixture_answer, payload, questions, specification, validate
from jevpaper.rules_core import RulesCore, RulesPortfolio
from jevpaper.journal import Journal
from jevpaper.replay import replay, verify_session
from jevpaper.market import parse_book
from jevpaper.leverage import fixture_meta, parse_margin_meta
from test_ten_minute import Run as OldRun, BASE


class Run(OldRun):
    def __init__(self, core=None, journal=None):
        super().__init__(core or RulesCore(RulesConfig(), "rules", source="DEMO FIXTURE"), journal)

    def feed(self, at, mid=None, mark=True):
        super().feed(at, mid, mark)
        if at % 60 == 0:
            from jevpaper.candle_rules import candle_fixture as full_fixture
            self.send(at, "candle_history", {"candles": (full_fixture if self.core.reducer_version == 8 else candle_fixture)(BASE + at)})

    def until(self, at, mid=65000):
        for i in range(int(self.core.now * 2) + 1, int(at * 2) + 1):
            self.feed(i / 2, mid)

    def answer(self, at, exit_choice=None, probabilities=None, delay=.2, raw=None, status=200):
        self.until(at)
        snapshot = self.core.make_snapshot()
        assert snapshot, self.core.available()
        snapshot["_scheduled_elapsed_s"] = at
        rid = f"r{self.core.request_count}"
        from jevpaper import candle_rules
        build = candle_rules.payload if self.core.reducer_version == 8 else payload
        self.send(at, "request_start", {"id": rid, "group_id": rid, "attempt": 1,
            "snapshot": snapshot, "payload": build(self.core.cfg, snapshot), "t0": at, "t0_wall": BASE + at})
        raw = copy.deepcopy(raw) if raw else (candle_rules.fixture_answer if self.core.reducer_version == 8 else fixture_answer)(0, snapshot)
        if exit_choice:
            for h in HORIZONS:
                a = raw["answers"][f"exit_{h}s"]
                a.update(choice=exit_choice, probabilities={k: .8 if k == exit_choice else .1 for k in a["probabilities"]})
        if probabilities:
            for h in HORIZONS:
                for side, probability in probabilities.items():
                    a = raw["answers"][f"target_{side}_{h}s"]
                    p = {"TARGET_FIRST": probability, "STOP_FIRST": (1 - probability) / 2, "NEITHER": (1 - probability) / 2}
                    a.update(probabilities=p, choice=max(p, key=p.get), confidence=.99)
        self.until(at + delay)
        self.send(at + delay, "response", {"request_id": rid, "http_status": status, "raw": raw})
        return snapshot


def metadata(core):
    return {"id": core.session_id, "reducer_version": 6, "mode": core.mode, "source": core.source,
        "protocol_id": core.cfg.protocol_id, "config": core.cfg.public(), "config_hash": digest(core.cfg.public()),
        "prompt_hash": digest(questions()), "created_wall": BASE}


def test_frozen_protocol_and_twelve_documented_questions():
    cfg = RulesConfig()
    assert cfg.duration_s == 600 and cfg.max_attempts == 1
    assert len(questions()) == 12 and len(range(60, cfg.last_model_slot_s + 1, 5)) == 106
    for key in ("target_fraction", "stop_fraction", "target_probability", "last_model_slot_s", "protocol_id"):
        with pytest.raises(ValueError):
            replace(cfg, **{key: 99})
    assert json.loads((ROOT / "docs/experiment-four-rules.v1.json").read_text()) == specification()
    assert len(RulesCore(cfg, "x").portfolios) == 13
    assert "Entry fees" in questions()["exit_60s"]["instructions"]


def test_choice_contract_rounding_missing_labels_and_argmax():
    raw = fixture_answer(0, {})
    assert validate(raw) == raw["answers"]
    raw["answers"]["target_long_60s"].update(probabilities={"TARGET_FIRST": .71, "STOP_FIRST": .15, "NEITHER": .15})
    assert validate(raw)["target_long_60s"]["probabilities"]["TARGET_FIRST"] == .71
    raw["answers"]["target_long_60s"]["probabilities"]["NEITHER"] = .18
    with pytest.raises(ValueError, match="distribution"):
        validate(raw)
    raw = fixture_answer(0, {})
    del raw["answers"]["exit_180s"]
    with pytest.raises(ValueError, match="twelve"):
        validate(raw)
    raw = fixture_answer(0, {})
    raw["answers"]["direction_60s"]["choice"] = "DOWN"
    with pytest.raises(ValueError, match="maximum"):
        validate(raw)


@pytest.mark.parametrize("prob,entered", [(.699, False), (.7, True)])
def test_selective_uses_event_probability_not_raw_confidence(prob, entered):
    run = Run().warm()
    run.answer(65, probabilities={"long": prob, "short": .1})
    p = run.core.portfolios["selective_60s"]
    assert bool(p.pending) is entered
    assert bool(run.core.portfolios["signal_exit_60s"].pending) is entered
    if entered:
        run.feed(66, 65000)
        a, b = p.position, run.core.portfolios["signal_exit_60s"].position
        assert a and b and all(a[k] == b[k] for k in ("entry_at", "price", "qty", "deadline"))


def test_conflicting_sides_abstain_and_late_response_cannot_enter():
    run = Run().warm()
    run.answer(65, probabilities={"long": .7, "short": .7})
    assert not any(p.position or p.pending for p in run.core.portfolios.values())
    run.answer(70, delay=3.1)
    assert not any(p.position or p.pending for p in run.core.portfolios.values())


def test_exit_requires_two_consecutive_updates_same_position_and_preserves_deadline():
    run = Run().warm()
    run.answer(65)
    run.feed(66, 65000)
    p = run.core.portfolios["signal_exit_60s"]
    run.answer(70, exit_choice="EXIT")
    assert p.pending is None and p.position["deadline"] == 125
    run.answer(75, exit_choice="EXIT")
    assert p.pending and p.pending["reason"].startswith("Jev EXIT")
    run.feed(76, 65000)
    assert not p.position and len(p.trades) == 1
    run.answer(80)
    assert not p.pending and not p.position  # entry partner is still holding
    run.until(126)
    pairs = run.core.view()["paired_comparisons"]
    one = next(r for r in pairs if r["horizon"] == 60)
    assert one["matched_entry"] and one["early_exit_difference_usd"] is not None


@pytest.mark.parametrize("interrupt", ["HOLD", "skip", "invalid", "missing_slot", "NO_POSITION"])
def test_exit_confirmation_resets_after_non_exit_invalid_or_missing_update(interrupt):
    run = Run().warm()
    run.answer(65)
    run.feed(66, 65000)
    run.answer(70, exit_choice="EXIT")
    if interrupt == "skip":
        run.until(75)
        run.send(75, "skip", {"reason": "inflight", "count": 1})
    elif interrupt == "invalid":
        bad = fixture_answer(0, {})
        bad["answers"] = {}
        run.answer(75, raw=bad)
    elif interrupt == "missing_slot":
        run.until(75)
    else:
        run.answer(75, exit_choice=interrupt)
    run.answer(80, exit_choice="EXIT")
    assert not run.core.portfolios["signal_exit_60s"].pending
    assert run.core.exit_streaks["signal_exit_60s"]["count"] == 1


def test_pausing_entries_keeps_exit_confirmation_active():
    run = Run().warm()
    run.answer(65)
    run.feed(66, 65000)
    run.send(66, "command", {"command": "pause"})
    run.answer(70, exit_choice="EXIT")
    run.answer(75, exit_choice="EXIT")
    assert run.core.portfolios["signal_exit_60s"].pending["kind"] == "EXIT"


def book(at, mid):
    return parse_book({"coin": "BTC", "time": int((BASE + at) * 1000),
        "levels": [[{"px": mid - 1, "sz": 1}], [{"px": mid + 1, "sz": 1}]]}, at, BASE + at, int(at * 1000))


@pytest.mark.parametrize("side,move,reason", [("LONG", .003, "Target"), ("SHORT", -.003, "Target"),
    ("LONG", -.0015, "Stop"), ("SHORT", .0015, "Stop")])
def test_brackets_are_symmetric_and_use_delayed_executable_fills(side, move, reason):
    cfg = RulesConfig()
    p = RulesPortfolio("x", 10000)
    p.mark_healthy, p.margin_meta, p.last_mark = True, parse_margin_meta(fixture_meta()), 10000
    emitted = []
    emit = lambda kind, identity, row: emitted.append((kind, identity, copy.deepcopy(row)))
    assert p.entry("one", side, .1, 65, BASE + 65, 125, BASE + 125, cfg, emit,
        {"snapshot_at": 65, "opportunity": 65, "confidence": .8, "intended_notional": 1000, "target_leverage": 1})
    p.on_book(book(65.5, 10000), 65.5, BASE + 65.5, cfg, emit)
    p.on_book(book(66, 10000 * (1 + move)), 66, BASE + 66, cfg, emit)
    assert p.position and p.pending["reason"].startswith(reason) and not p.trades
    later = 10000 * (1 + move * 1.4)
    p.on_book(book(66.5, later), 66.5, BASE + 66.5, cfg, emit)
    assert not p.position and len(p.trades) == 1
    assert p.trades[0]["exit_at"] == 66.5
    assert p.trades[0]["net_pnl"] == pytest.approx(p.trades[0]["gross_pnl"] - p.trades[0]["fees"])
    assert p.trades[0]["exit_price"] != 10000 * (1 + move)


def test_gap_invalidates_bracket_result_and_hard_stop_cannot_use_late_book():
    run = Run().warm()
    run.answer(65)
    run.feed(66, 65000)
    run.feed(71, 65000)
    assert run.core.portfolios["selective_60s"].book_path_incomplete
    assert run.core.view()["portfolios"]["selective_60s"]["metrics"]["fully_net_estimate"] is None
    before = len(run.core.fills)
    run.feed(600, 66000)
    assert run.core.status == "unresolved" and len(run.core.fills) == before
    run.feed(601, 66000)
    assert len(run.core.fills) == before


def market_for_features(prices, recent=1.5, prior=1):
    books = [book(t, mid) for t, mid in enumerate(prices)]
    now = len(prices) - 1
    trades = [{"at": now - age, "wall": BASE + now - age, "exchange_ms": int((BASE + now - age) * 1000),
               "seq": int((now - age) * 1000), "qty": qty} for age, qty in ((15, recent), (45, prior))]
    ranges = [{"t": int(BASE * 1000) - n * 60000, "T": int(BASE * 1000) - (n - 1) * 60000 - 1, "h": 10010, "l": 9990} for n in (3, 2, 1)]
    return SimpleNamespace(book=books[-1], books=books, trades=trades), ranges


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_breakout_requires_cross_and_volume_with_no_future_candle_or_trade(side):
    prices = [10000] * 70 + [10040 if side == "LONG" else 9960]
    market, ranges = market_for_features(prices)
    f = feature_rules(market, 70, BASE + 70, ranges, RulesConfig())
    assert f["breakout_direction"] == side
    market.trades[0]["qty"] = 1.49
    assert feature_rules(market, 70, BASE + 70, ranges, RulesConfig())["breakout_direction"] is None
    market.trades.append({**market.trades[0], "at": 71, "wall": BASE + 71, "qty": 1000})
    assert feature_rules(market, 70, BASE + 70, ranges, RulesConfig())["breakout_direction"] is None
    market.trades[1]["qty"] = 0
    assert feature_rules(market, 70, BASE + 70, ranges, RulesConfig())["volume_ratio"] is None
    ranges.append({"t": int((BASE + 60) * 1000), "T": int((BASE + 120) * 1000) - 1, "h": 999999, "l": 1})
    assert feature_rules(market, 70, BASE + 70, ranges, RulesConfig())["completed_3m_range_high"] == 10010


@pytest.mark.parametrize("up", [True, False])
def test_reversal_requires_move_and_ten_seconds_without_new_extreme(up):
    prices = [10000] * 51 + ([10040] if up else [9960]) * 20
    market, ranges = market_for_features(prices)
    f = feature_rules(market, 70, BASE + 70, ranges, RulesConfig())
    assert f["reversal_direction"] == ("SHORT" if up else "LONG")
    assert f["seconds_without_new_extreme"] == 19
    market.books[-1] = market.book = book(70, 10041 if up else 9959)
    assert feature_rules(market, 70, BASE + 70, ranges, RulesConfig())["reversal_direction"] is None


def test_first_touch_forecasts_score_stop_before_later_target_and_missing_paths_unknown():
    run = Run().warm()
    run.answer(65)
    start = run.core.last_snapshot["mid_usd"]
    run.feed(66, start * .9984)
    one = next(f for f in run.core.forecasts if f["id"] == "r0:60:LONG")
    assert one["outcome"] == "STOP_FIRST"
    run.feed(67, start * 1.004)
    assert len([f for f in run.core.forecasts if f["id"] == "r0:60:LONG"]) == 1
    other = Run().warm()
    other.answer(65)
    other.feed(70, 66000)
    assert all(f["outcome"] == "UNKNOWN" for f in other.core.forecasts)


def test_full_ten_minute_fixture_and_export_replay(tmp_path):
    journal = Journal(tmp_path / "four.sqlite3")
    run = Run(journal=journal)
    journal.create_session(metadata(run.core))
    run.send(0, "margin_metadata", {"raw": fixture_meta()})
    for step in range(1201):
        t = step / 2
        run.feed(t, 65000)
        if 60 <= t <= 585 and t % 5 == 0:
            run.answer(t)
    assert run.core.now == 600 and run.core.status == "stopped" and run.core.completion == "completed"
    assert run.core.request_count == 106 and run.core.api_cost == 0
    assert all(not p.position and not p.pending for p in run.core.portfolios.values())
    assert all(f["filled_at"] < 600 for f in run.core.fills)
    assert all(o["slot"] + o["horizon"] + 8 <= 600 for o in run.core.opportunities if o["entered_intent"])
    assert len(run.core.portfolios["cash"].trades) == 0
    assert verify_session(journal, "rules")[1]["matches"]
    with zipfile.ZipFile(io.BytesIO(journal.export("rules"))) as z:
        assert "paired_exits.csv" in z.namelist() and "forecast_outcomes.csv" in z.namelist()
        assert json.loads(z.read("summary.json"))["completion"] == "completed"
    journal.close()


def test_paid_invalid_response_still_charged_once_and_unknown_cost_stops_calls():
    run = Run(RulesCore(RulesConfig(), "cost", source="LIVE")).warm()
    bad = fixture_answer(0, {})
    bad["answers"] = {}
    run.answer(65, raw=bad)
    assert run.core.api_cost == pytest.approx(5000 * .042 / 1e6)
    assert run.core.allocated_api_cost("selective_60s") == run.core.api_cost
    assert run.core.allocated_api_cost("breakout_60s") == 0
    raw = fixture_answer(0, {})
    raw.pop("usage")
    run.answer(70, raw=raw)
    assert run.core.unknown_usage_calls == 1 and "unknown" in run.core.limit_reason()


def test_breakout_enters_without_waiting_for_inference_and_reversal_uses_own_gate():
    run = Run().warm()
    snap = run.core.make_snapshot()
    snap["_scheduled_elapsed_s"] = 65
    snap["rule_features"].update(breakout_direction="SHORT", reversal_direction="LONG")
    run.send(65, "request_start", {"id": "custom", "group_id": "custom", "snapshot": snap,
        "payload": payload(run.core.cfg, snap), "t0": 65, "t0_wall": BASE + 65})
    assert run.core.portfolios["breakout_60s"].pending["side"] == "SELL"
    assert run.core.request_count == 1 and not run.core.decisions
    raw = fixture_answer(0, snap)
    for key, answer in raw["answers"].items():
        if key.startswith("target_"):
            answer.update(choice="NEITHER", probabilities={"TARGET_FIRST": .1, "STOP_FIRST": .1, "NEITHER": .8})
    run.send(65.2, "response", {"request_id": "custom", "http_status": 200, "raw": raw})
    assert run.core.portfolios["reversal_60s"].pending["side"] == "BUY"
    assert not run.core.portfolios["selective_60s"].pending


def test_rule_balances_carry_and_protocols_stay_separate(tmp_path, monkeypatch):
    from jevpaper.config import Config
    from jevpaper.engine import Engine
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "carry.sqlite3"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    engine = Engine(cfg, autostart=False)
    try:
        engine._start("development", "DEMO FIXTURE", "four_rules")
        run = Run(engine.core, engine.journal).warm()
        run.answer(65)
        run.feed(66, 65000)
        run.until(126)
        run.send(126, "command", {"command": "stop"})
        run.until(128)
        assert engine.core.status == "stopped"
        lost = engine.core.portfolios["selective_60s"].equity()
        assert lost < 10000
        engine._start("evaluation", "DEMO FIXTURE", "four_rules")
        assert engine.core.portfolios["selective_60s"].initial == lost
        assert engine.core.portfolios["selective_60s"].origin == 10000
        engine._event("command", {"command": "stop"})
        engine._start("development", "DEMO FIXTURE", "confidence_leverage")
        assert engine.core.reducer_version == 5
        assert engine.core.portfolios["jev_60s_all_fixed_1x"].initial == 10000
    finally:
        engine.shutdown()


def test_background_scheduler_uses_four_rule_payload_and_hard_stop(tmp_path, monkeypatch):
    import asyncio
    import sys
    import time
    from jevpaper.config import Config
    from jevpaper.engine import Engine
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "scheduler.sqlite3"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    async def no_network(self, client):
        await asyncio.Event().wait()
    for method in ("_feed", "_funding", "_candles", "_metadata"):
        monkeypatch.setattr(Engine, method, no_network)
    monkeypatch.setattr(sys.modules[__name__], "BASE", time.time() - 65)
    monkeypatch.setattr(sys.modules[OldRun.__module__], "BASE", time.time() - 65)
    engine = Engine(cfg, autostart=False)
    try:
        # Seed at the simulated session start, before advancing 65 seconds.
        # A present-day seed would be newer than the initial warm-up receipts.
        full_fixture = module.candle_rules.candle_fixture
        with monkeypatch.context() as seed:
            seed.setattr(module.candle_rules, "candle_fixture", lambda wall, bars=250: full_fixture(BASE, bars))
            engine._start("development", "DEMO FIXTURE", "four_rules")
        Run(engine.core, engine.journal).warm()
        engine.offset = 65
        engine.session_mono = time.monotonic()
        engine.next_call = engine.next_tick = 65
        engine.next_fixture = 65.5
        engine.thread.start()
        until = time.monotonic() + 3
        while time.monotonic() < until and not engine.core.fills:
            time.sleep(.05)
        assert engine.core.request_count == 1 and engine.core.fills and not engine.problem, (engine.problem, engine.core.available())
        request = next(iter(engine.core.requests.values()))
        assert set(request["payload"]["questions"]) == set(questions())
        state = json.loads(request["payload"]["state"])
        assert len(state["candles_1m"]["rows"]) == 250 and state["candles_1m"]["closed_only"]
        assert engine.journal.sessions()[-1]["prompt_hash"] == digest(request["payload"]["questions"])
        engine.offset = 600
        until = time.monotonic() + 4
        while time.monotonic() < until and engine.core.status == "running":
            time.sleep(.05)
        assert engine.core.status == "unresolved" and engine.core.request_count == 1
        until = time.monotonic() + 4
        while time.monotonic() < until and engine.core.session_id not in engine.auto_exports:
            time.sleep(.05)
        assert verify_session(engine.journal, engine.core.session_id)[1]["matches"]
        assert engine.core.session_id in engine.auto_exports
        assert list((tmp_path / "exports").glob("ten-minute-*.zip"))
    finally:
        engine.shutdown()
