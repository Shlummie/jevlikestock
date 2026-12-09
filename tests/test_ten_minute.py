"""Causal protocol tests. All inference is mocked; no provider requests."""
import copy
import io
import json
import zipfile
from dataclasses import replace
import pytest
from jevpaper.config import Config, ROOT, digest
from jevpaper.experiment import ExperimentConfig, HORIZONS, calendar, configure, fixture_answer, leverage, payload, questions, validate, variants
from jevpaper.experiment_core import ExperimentCore
from jevpaper.fixture import candle_fixture, funding_fixture, market_message
from jevpaper.journal import Journal
from jevpaper.leverage import LeveragedPortfolio, MarkFeed, fixture_meta, margin_requirements, parse_margin_meta
from jevpaper.market import parse_book
from jevpaper.replay import replay, verify_session

BASE = 1800000000.0


class Run:
    def __init__(self, core=None, journal=None):
        self.core = core or ExperimentCore(ExperimentConfig(), "ten", source="DEMO FIXTURE")
        self.events, self.outputs = [], []
        self.journal = journal

    def send(self, at, kind, data):
        at = max(at, self.core.now)
        e = {"id": f"e{len(self.events)}", "at": at, "wall": BASE + at, "kind": kind, "data": data}
        self.events.append(e)
        out = self.journal.append_input(self.core, e) if self.journal else self.core.apply(e)
        self.outputs.extend(out)
        return out

    def feed(self, at, mid=None, mark=True):
        book = market_message(int(at * 2), BASE + at)
        if mid is not None:
            for sign, side in ((-1, book["data"]["levels"][0]), (1, book["data"]["levels"][1])):
                for i, level in enumerate(side):
                    level["px"] = str(mid + sign * (1 + i * 2))
        context, rates = funding_fixture(book, BASE + at)
        if mark:
            self.send(at, "market", {"channel": "fastAssetCtxs", "data": {"BTC": {"markPx": context["data"]["ctx"]["oraclePx"]}}})
        self.send(at, "market", book)
        self.send(at, "market", context)
        self.send(at, "funding_history", rates)
        if at % 60 == 0:
            self.send(at, "candle_history", {"candles": candle_fixture(BASE + at)})

    def warm(self):
        self.send(0, "margin_metadata", {"raw": fixture_meta()})
        for i in range(131):
            self.feed(i / 2)
        return self

    def answer(self, at, confidence=.85, direction="UP", delay=.2, model=None):
        snap = self.core.make_snapshot()
        assert snap, self.core.available()
        snap["_scheduled_elapsed_s"] = at
        rid = f"r{self.core.request_count}"
        self.send(at, "request_start", {"id": rid, "group_id": rid, "attempt": 1, "snapshot": snap,
            "payload": payload(self.core.cfg, snap), "t0": at, "t0_wall": BASE + at})
        raw = fixture_answer(self.core.request_count)
        for a in raw["answers"].values():
            a.update(choice=direction, confidence=confidence, probabilities={"UP": .9 if direction == "UP" else .1, "DOWN": .1 if direction == "UP" else .9})
        if model:
            raw["model"] = model
        for step in range(1, int(delay * 2) + 1):
            self.feed(at + step / 2)
        self.send(at + delay, "response", {"request_id": rid, "http_status": 200, "raw": raw})
        return snap


def metadata(core):
    return {"id": core.session_id, "reducer_version": 5, "mode": core.mode, "source": core.source,
            "config": core.cfg.public(), "config_hash": digest(core.cfg.public()), "prompt_hash": digest(questions())}


def full_run(journal=None):
    run = Run(journal=journal)
    if journal:
        journal.create_session(metadata(run.core))
    run.send(0, "margin_metadata", {"raw": fixture_meta()})
    for i in range(1201):
        t = i / 2
        run.feed(t)
        if 60 <= t <= 530 and t % 5 == 0:
            run.answer(t)
    return run


def test_frozen_protocol_and_confidence_boundaries():
    assert len(variants()) == 30
    assert sum(v["family"] == "jev" for v in variants().values()) == 24
    assert [len(calendar(h)) for h in HORIZONS] == [8, 2, 1]
    assert len(range(60, 531, 5)) == 95
    assert [leverage("confidence_1_5_10x", c) for c in (.79999, .8, .899999, .9, 1)] == [1, 5, 5, 10, 10]
    with pytest.raises(ValueError):
        replace(ExperimentConfig(), duration_s=900)
    assert configure(Config()).max_attempts == 1
    assert set(questions()) == {"direction_60s", "direction_180s", "direction_300s"}


def test_three_answer_validation_rejects_bad_batches_and_ties():
    raw = fixture_answer(0)
    assert len(validate(raw)) == 3
    raw["answers"]["direction_60s"]["confidence"] = float("nan")
    with pytest.raises(ValueError):
        validate(raw)
    raw = fixture_answer(1)
    raw["answers"]["direction_60s"]["probabilities"] = {"UP": .5, "DOWN": .5}
    with pytest.raises(ValueError, match="tie"):
        validate(raw)


def test_full_600_seconds_95_calls_24_variants_original_deadlines_and_exact_replay(tmp_path):
    journal = Journal(tmp_path / "ten.sqlite")
    run = full_run(journal)
    c = run.core
    assert c.now == 600 and c.status == "stopped" and c.completion == "completed"
    assert c.request_count == len(c.decisions) == 95
    assert len(c.portfolios) == 31 and len(c.opportunities) == 110
    assert not any(p.position or p.pending for p in c.portfolios.values())
    assert [len(c.portfolios[f"jev_{h}s_all_fixed_10x"].trades) for h in HORIZONS] == [8, 2, 1]
    for p in c.portfolios.values():
        for t in p.trades:
            assert t["exit_at"] >= t["deadline"] + .25
            assert t["exit_at"] < 592
            assert t["net_pnl"] == pytest.approx(t["gross_midpoint_pnl"] - t["crossing"] - t["slippage"] - t["fees"] + t["funding"])
    assert verify_session(journal, c.session_id)[1]["matches"]
    archive = journal.export(c.session_id)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert {"summary.json", "comparison.csv", "opportunities.csv", "forecast_outcomes.csv"} <= set(z.namelist())
        assert json.loads(z.read("summary.json"))["completion"] == "completed"
    journal.close()


@pytest.mark.parametrize("confidence,filtered", [(.79, False), (.8, True), (.9, True)])
def test_shared_forecast_filters_and_no_extra_calls(confidence, filtered):
    run = Run().warm()
    snap = run.answer(65, confidence=confidence)
    c = run.core
    assert c.request_count == 1 and len(c.opportunities) == 30
    assert bool(c.portfolios["jev_60s_c080_fixed_10x"].pending) == filtered
    for h in HORIZONS:
        p = c.portfolios[f"jev_{h}s_all_confidence_1_5_10x"]
        assert p.pending["target_leverage"] == leverage("confidence_1_5_10x", confidence)
        assert p.pending["deadline"] == 65 + h
    state = json.loads(payload(c.cfg, snap)["state"])
    assert "_scheduled_elapsed_s" not in state
    assert not any("equity" in k or "funding" in k or "proposed" in k for k in state)
    assert set(state["forecast_deadlines_unix_ms"]) == {"60", "180", "300"}
    assert state["completed_candle_close_returns"]["5"]["end_close_unix_ms"] <= (BASE + 65) * 1000


def test_late_response_misses_original_slot_without_replacement():
    run = Run().warm()
    run.answer(65, delay=3.1)
    assert not any(p.pending or p.position for p in run.core.portfolios.values())
    assert len(run.core.opportunities) == 30
    assert all("three-second" in o["reason"] for o in run.core.opportunities)
    for i in range(137, 141):
        run.feed(i / 2)
    run.answer(70)
    assert not any(p.pending or p.position for p in run.core.portfolios.values())


def test_mark_partial_updates_and_documented_compressed_payload():
    feed = MarkFeed()
    feed.ingest("q1ZyCnFWsqpWyk0syg6oULJSsjQ3NTDQM1Wq1VFyDfFAkTI2MzXQMwJLVVRWWfmFuTiiyBuamOoZKdXWAgA=", 0)
    assert feed.values["markPx"] == 97500.5
    feed.ingest({"ETH": {"markPx": 4000}}, 8)
    assert feed.healthy(17, 10)
    assert not feed.healthy(19, 10)
    feed.reset()
    feed.ingest({"ETH": {"markPx": 4000}}, 20)
    assert not feed.healthy(20, 10)


@pytest.mark.parametrize("side", ["LONG", "SHORT"])
def test_margin_liquidation_and_backstop_cap_isolated_loss(side):
    cfg = ExperimentConfig()
    p = LeveragedPortfolio("risk", 10000)
    p.margin_meta = parse_margin_meta(fixture_meta())
    p.last_mark = 100
    p.mark_healthy = True
    events = []
    emit = lambda k, i, d: events.append((k, i, copy.deepcopy(d)))
    assert p.entry("entry", side, 100, 0, BASE, 60, BASE + 60, cfg, emit,
        {"snapshot_at": 0, "opportunity": 65, "confidence": .95, "intended_notional": 10000, "target_leverage": 10})
    msg = {"coin": "BTC", "time": int((BASE + .5) * 1000),
           "levels": [[{"px": "99.99", "sz": "1000"}], [{"px": "100.01", "sz": "1000"}]]}
    p.on_book(parse_book(msg, .5, BASE + .5, 1), .5, BASE + .5, cfg, emit)
    assert p.position and p.fees > 0
    # Just inside maintenance, then well beyond the backstop threshold.
    p.check_margin(91.15 if side == "LONG" else 108.65, 1, BASE + 1, cfg, emit)
    assert p.liquidations == 1 and p.pending and p.pending["kind"] == "EXIT"
    p.check_margin(80 if side == "LONG" else 120, 1.1, BASE + 1.1, cfg, emit)
    assert not p.position and not p.pending
    assert p.equity() == pytest.approx(9000)
    assert p.trades[0]["exit_price"] is None and p.trades[0]["backstop_approximation"]
    assert p.uncovered_deficit > 0
    assert len([e for e in events if e[0] == "fill"]) == 1  # no invented backstop fill


def test_margin_tier_continuity():
    meta = parse_margin_meta(fixture_meta())
    assert margin_requirements(10000, meta) == (40, 125)
    assert margin_requirements(150000000, meta)[1] == pytest.approx(1875000)
    assert margin_requirements(150000001, meta)[1] == pytest.approx(1875000.025)


def test_mark_gap_closes_and_labels_unknown_path_without_future_fill():
    run = Run().warm()
    run.answer(65)
    run.feed(65.5)
    assert run.core.portfolios["jev_60s_all_fixed_10x"].position
    for i in range(132, 154):
        run.feed(i / 2, mark=False)
    p = run.core.portfolios["jev_60s_all_fixed_10x"]
    assert p.mark_path_incomplete
    assert not p.position  # closed using received depth; uncertainty is retained
    assert p.metrics(None, 80)["fully_net_estimate"] is None
    assert run.core.available() is not None


def test_hard_stop_retains_unresolved_exposure_no_fills_after_600():
    run = Run().warm()
    run.answer(65)
    run.feed(65.5)
    run.send(592, "tick", {})
    run.send(600, "tick", {})
    count = len(run.core.fills)
    assert run.core.status == "unresolved" and run.core.completion == "incomplete"
    run.feed(601)
    assert len(run.core.fills) == count
    assert run.core.available() is not None


def test_model_change_stops_calls_and_entries():
    run = Run().warm()
    run.answer(65, model="jev-test-a")
    for i in range(131, 141):
        run.feed(i / 2)
    run.answer(70, model="jev-test-b")
    assert "changed" in run.core.limit_reason()
    assert all(not p.pending or p.pending["kind"] == "EXIT" for p in run.core.portfolios.values())


def test_full_api_expense_is_once_global_and_per_standalone_account():
    run = Run(ExperimentCore(ExperimentConfig(), "cost", source="LIVE")).warm()
    run.answer(65)
    c = run.core
    assert c.api_cost == pytest.approx(1800 * .042 / 1e6)
    assert c.allocated_api_cost("jev_60s_all_fixed_1x") == c.api_cost
    assert c.allocated_api_cost("momentum_60s_c080_fixed_1x") == c.api_cost
    assert c.allocated_api_cost("momentum_60s_all_fixed_1x") == 0
    assert c.allocated_api_cost("cash") == 0


def test_engine_carries_new_protocol_losses_and_peaks(tmp_path, monkeypatch):
    from jevpaper.engine import Engine
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "carry.sqlite"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    engine = Engine(cfg, autostart=False)
    engine._start("development", "DEMO FIXTURE", "confidence_leverage")
    assert engine.core.reducer_version == 5 and engine.core.now < 1
    run = Run(engine.core, engine.journal).warm()
    run.answer(65)
    run.feed(65.5)
    run.send(66, "command", {"command": "stop"})
    run.feed(66.5)
    assert run.core.status == "stopped"
    before = {n: (p.equity(), p.peak, p.origin) for n, p in run.core.portfolios.items()}
    engine._start("development", "DEMO FIXTURE", "confidence_leverage")
    assert engine.core.request_count == 0
    for n, p in engine.core.portfolios.items():
        assert (p.initial, p.peak, p.origin) == pytest.approx(before[n])
    assert any(p.initial < 10000 for p in engine.core.portfolios.values())
    engine.shutdown()


def test_unknown_usage_stops_inference_and_entries_and_never_reports_zero_cost():
    run = Run(ExperimentCore(ExperimentConfig(), "unknown", source="LIVE")).warm()
    snap = run.core.make_snapshot()
    snap["_scheduled_elapsed_s"] = 65
    run.send(65, "request_start", {"id": "unknown", "group_id": "unknown", "snapshot": snap,
                                   "t0": 65, "t0_wall": BASE + 65})
    raw = fixture_answer(0)
    del raw["usage"]
    run.send(65.2, "response", {"request_id": "unknown", "http_status": 200, "raw": raw})
    assert run.core.unknown_usage_calls == 1
    assert "unknown" in run.core.limit_reason()
    assert not any(p.pending for p in run.core.portfolios.values())
    assert run.core.view()["portfolios"]["jev_60s_all_fixed_1x"]["metrics"]["fully_net_estimate"] is None


def test_group_backpressure_skips_all_peers_on_original_calendar():
    run = Run().warm()
    run.answer(65)
    run.feed(65.5)
    for i in range(132, 261):
        # Continue valid marks/books, except published depth disappears at exit.
        if i / 2 < 125:
            run.feed(i / 2)
        else:
            run.send(i / 2, "market", {"channel": "fastAssetCtxs", "data": {"BTC": {"markPx": 65000}}})
            book = market_message(i, BASE + i / 2)
            for side in book["data"]["levels"]:
                for level in side:
                    level["sz"] = "0.000001"
            run.send(i / 2, "market", book)
            if i / 2 % 60 == 0:
                run.send(i / 2, "candle_history", {"candles": candle_fixture(BASE + i / 2)})
    run.answer(130)
    rows = [r for r in run.core.opportunities if r["horizon"] == 60 and r["slot"] == 130]
    assert len(rows) == 10 and all("unresolved exposure" in r["reason"] for r in rows)
    assert all(not r["entered_intent"] for r in rows)


def test_fill_time_margin_checks_entry_fee_and_does_not_rescue_from_spare_cash():
    cfg = ExperimentConfig()
    p = LeveragedPortfolio("fee-feasibility", 10000)
    p.margin_meta = parse_margin_meta({"universe": [{"name": "BTC", "szDecimals": 5, "maxLeverage": 10}]})
    p.last_mark = 100
    p.mark_healthy = True
    events = []
    emit = lambda *args: events.append(args)
    p.entry("e", "LONG", 100, 0, BASE, 60, BASE + 60, cfg, emit,
            {"snapshot_at": 0, "opportunity": 65, "confidence": .95, "intended_notional": 10000, "target_leverage": 10})
    book = parse_book({"coin": "BTC", "time": int((BASE + .5) * 1000),
        "levels": [[{"px": "99.99", "sz": "1000"}], [{"px": "100.01", "sz": "1000"}]]}, .5, BASE + .5, 1)
    p.on_book(book, .5, BASE + .5, cfg, emit)
    assert not p.position and not p.pending and p.fees == 0
    assert any(e[0] == "order_cancel" and "initial margin" in e[2]["reason"] for e in events)


def test_cumulative_drawdown_retirement_survives_next_run():
    name = "jev_60s_all_fixed_1x"
    c = ExperimentCore(ExperimentConfig(), "retire", source="DEMO FIXTURE", balances={name: 7999},
                       carry={name: {"peak": 10000, "origin": 10000}})
    run = Run(c).warm()
    run.answer(65)
    p = c.portfolios[name]
    assert p.retired and not p.pending
    assert p.origin == 10000 and p.initial == 7999


def test_pause_and_flatten_do_not_extend_timer_or_create_replacement_slots():
    run = Run().warm()
    run.send(65, "command", {"command": "pause"})
    run.answer(65)
    assert all(not r["entered_intent"] for r in run.core.opportunities)
    for i in range(131, 141):
        run.feed(i / 2)
    run.send(70, "command", {"command": "resume"})
    run.answer(70)
    assert not any(p.pending for p in run.core.portfolios.values())
    run.send(600, "tick", {})
    assert run.core.status == "stopped" and run.core.view()["remaining_s"] == 0


def test_runtime_background_uses_real_scheduler_and_hard_stop(tmp_path, monkeypatch):
    import asyncio
    import sys
    import time
    from jevpaper.engine import Engine
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "scheduler.sqlite"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    async def no_network(self, client):
        await asyncio.Event().wait()
    for method in ("_feed", "_funding", "_candles", "_metadata"):
        monkeypatch.setattr(Engine, method, no_network)
    monkeypatch.setattr(sys.modules[__name__], "BASE", time.time() - 65)
    engine = Engine(cfg, autostart=False)
    try:
        engine._start("development", "DEMO FIXTURE", "confidence_leverage")
        Run(engine.core, engine.journal).warm()
        engine.offset = 65
        engine.session_mono = time.monotonic()
        engine.next_call = 65
        engine.next_tick = 65
        engine.next_fixture = 65.5
        engine.thread.start()
        until = time.monotonic() + 3
        while time.monotonic() < until and not engine.core.fills:
            time.sleep(.05)
        assert engine.core.request_count == 1 and engine.core.fills
        assert len(engine.core.decisions) == 1
        engine.offset = 600
        until = time.monotonic() + 4
        while time.monotonic() < until and engine.core.status == "running":
            time.sleep(.05)
        assert engine.core.status == "unresolved"
        assert engine.core.request_count == 1
        assert verify_session(engine.journal, engine.core.session_id)[1]["matches"]
    finally:
        engine.shutdown()


def test_machine_readable_design_matches_executable_questions_and_rules():
    spec = json.loads((ROOT / "docs/experiment-confidence-leverage.v1.json").read_text())
    assert spec["protocol_id"] == ExperimentConfig().protocol_id
    assert spec["horizons_seconds"] == list(HORIZONS)
    for h, q in ((h, questions()[f"direction_{h}s"]) for h in HORIZONS):
        assert q["instructions"] == spec["inference"]["instructions_template"].format(h=h)
        assert q["criteria"] == {k: v.format(h=h) for k, v in spec["inference"]["criteria_templates"].items()}
    assert spec["schedule"]["total_run_seconds"] == ExperimentConfig().duration_s
    assert spec["inference"]["snapshot_retries"] == ExperimentConfig().max_attempts - 1
