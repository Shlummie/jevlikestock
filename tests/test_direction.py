"""Paired live-schema forecasts with independent paper exposure and costs."""
import copy
from dataclasses import replace
import pytest
from jevpaper.config import Config, HORIZONS
from jevpaper.core import account_name
from jevpaper.fixture import answer, candle_fixture, legacy_answer
from jevpaper.jev import questions, validate
from jevpaper.jev_v3 import questions as baseline_questions, validate as validate_v3
from test_experiment import BASE, bookmsg, event, request, response, warmed


@pytest.mark.parametrize("direction,sign", [("UP", 1), ("DOWN", -1)])
def test_forced_direction_trades_all_horizons_while_baseline_abstains(direction, sign):
    c = warmed()
    request(c)
    response(c, raw=answer(0, "NO_TRADE", direction))
    assert c.request_count == 1
    assert len(c.requests["r"]["payload"]["questions"]) == 10
    assert all(not c.portfolios[account_name(h)].pending for h in HORIZONS)
    for h in HORIZONS:
        pending = c.portfolios[account_name(h, "direction")].pending
        assert pending["side"] == ("BUY" if sign == 1 else "SELL")
        assert pending["arrival_at"] == 60.45
        assert pending["deadline"] == 60 + h
    c.apply(event(60.6, "market", bookmsg(60.6)))
    assert all(c.portfolios[account_name(h, "direction")].position["sign"] == sign for h in HORIZONS)
    c.apply(event(60.7, "funding_history", {"rates": [{"time": int(BASE * 1000 + 91), "fundingRate": .00001}]}))
    for step in range(122, 242):
        c.apply(event(step / 2, "market", bookmsg(step / 2)))
    assert all(not p.position and not p.pending for n, p in c.portfolios.items() if n.startswith("direction_"))
    view = c.view()
    for h in HORIZONS:
        name = account_name(h, "direction")
        trade = c.portfolios[name].trades[0]
        assert trade["exit_wall"] == BASE + 60 + h + .5
        assert trade["net_pnl"] < -1  # Forced action cannot manufacture profit on a flat market.
        m = view["portfolios"][name]["metrics"]
        assert m["fully_net_estimate"] == pytest.approx(trade["net_pnl"] - c.api_cost / 10)
        assert view["portfolios"][account_name(h)]["metrics"]["fully_net_estimate"] == pytest.approx(-c.api_cost / 10)
    assert sum(p["metrics"]["api_cost_estimate"] for p in view["portfolios"].values()) == pytest.approx(c.api_cost)


def test_weak_binary_forecast_has_no_hidden_confidence_or_cost_gate():
    c = warmed()
    raw = answer(0, "NO_TRADE")
    for h in HORIZONS:
        raw["answers"][f"direction_{h}s"].update(choice="UP", confidence=0,
                                                probabilities={"UP": .5, "DOWN": .5})
    request(c)
    response(c, raw=raw)
    assert all(c.portfolios[account_name(h, "direction")].pending for h in HORIZONS)
    assert all(not c.portfolios[account_name(h)].pending for h in HORIZONS)


@pytest.mark.parametrize("latency", [.72, 1.2])
def test_direction_uses_original_deadline_and_short_expiry_is_independent(latency):
    c = warmed()
    request(c)
    if latency > 1:
        c.apply(event(61, "market", bookmsg(61)))
    response(c, 60 + latency, raw=answer(0, "NO_TRADE", "DOWN"))
    assert not c.portfolios["direction_1s"].pending
    assert all(c.portfolios[account_name(h, "direction")].pending["deadline"] == 60 + h for h in HORIZONS if h > 1)
    assert c.direction_expired["1"] == 1


def test_separate_account_state_never_stacks_or_renews_a_direction_deadline():
    c = warmed()
    request(c)
    response(c, raw=answer(0, "LONG", "DOWN"))
    c.apply(event(60.6, "market", bookmsg(60.6)))
    first = copy.deepcopy(c.portfolios["direction_60s"].position)
    request(c, 60.7, reqid="r2", group="g2")
    response(c, 60.8, reqid="r2", raw=answer(1, "SHORT", "UP"))
    assert {k: v for k, v in c.portfolios["direction_60s"].position.items() if k != "funding_checked_wall"} == {
        k: v for k, v in first.items() if k != "funding_checked_wall"}
    assert c.portfolios["direction_60s"].position["deadline"] == 120
    assert c.portfolios["jev_60s"].position["sign"] == 1
    assert c.portfolios["direction_60s"].position["sign"] == -1
    assert "without stacking" in c.direction_reasons["60"]
    assert len([f for f in c.fills if f["strategy"] == "direction_60s"]) == 1


def test_pause_prevents_direction_entries_but_charges_the_shared_response():
    c = warmed()
    c.apply(event(60, "command", {"command": "pause"}))
    request(c)
    response(c, raw=answer(0, "NO_TRADE", "UP"))
    assert c.api_cost > 0
    assert all(not p.position and not p.pending for p in c.portfolios.values())
    assert all("paused" in r for r in c.direction_reasons.values())
    c.apply(event(60.25, "command", {"command": "resume"}))
    request(c, 60.3, reqid="r2", group="g2")
    response(c, 60.4, reqid="r2", raw=answer(0, "NO_TRADE", "UP"))
    assert all(c.portfolios[account_name(h, "direction")].pending for h in HORIZONS)


@pytest.mark.parametrize("mutate", [
    lambda r: r["answers"].pop("direction_10s"),
    lambda r: r["answers"]["direction_10s"].update(choice="NO_TRADE"),
    lambda r: r["answers"]["direction_10s"].update(probabilities={"UP": .9, "DOWN": .2}),
    lambda r: r["answers"]["direction_10s"].update(confidence=2),
])
def test_malformed_direction_rejects_the_whole_batch_and_keeps_usage(mutate):
    c = warmed()
    raw = answer(0, "LONG")
    mutate(raw)
    request(c)
    response(c, raw=raw)
    assert c.errors == 1 and c.api_cost > 0
    assert not c.latest_answers
    assert all(not p.pending for p in c.portfolios.values())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_binary_probabilities_reject_nonfinite_or_boolean_values(value):
    raw = answer(0)
    raw["answers"]["direction_1s"]["probabilities"]["UP"] = value
    with pytest.raises(ValueError):
        validate(raw)


def test_five_answer_history_keeps_original_validator_and_questions():
    raw = legacy_answer(0, "NO_TRADE")
    assert validate_v3(raw) == raw["answers"]
    with pytest.raises(ValueError, match="five cost-aware and five direction"):
        validate(raw)
    assert {k: v for k, v in questions().items() if k.startswith("action_")} == baseline_questions()


def test_version_three_balances_and_ledger_survive_upgrade(tmp_path, monkeypatch):
    import jevpaper.engine as module
    from jevpaper.engine import Engine
    from jevpaper.config_v3 import Config as ConfigV3
    from jevpaper.core_v3 import Core as CoreV3
    from jevpaper.jev_v3 import payload as payload_v3
    from jevpaper.journal import Journal
    from jevpaper.replay import verify_session
    path = str(tmp_path / "v3.sqlite")
    old_cfg = ConfigV3(database=path)
    old = CoreV3(old_cfg, "old", source="LIVE")
    j = Journal(path)
    j.create_session({"id": "old", "reducer_version": 3, "config": old_cfg.public(), "mode": "development", "source": "LIVE"})
    for i in range(121):
        j.append_input(old, event(i / 2, "market", bookmsg(i / 2)))
    j.append_input(old, event(60, "candle_history", {"candles": candle_fixture(BASE + 60)}))
    snap = old.make_snapshot()
    j.append_input(old, event(60, "request_start", {"id": "r", "group_id": "g", "attempt": 1,
        "snapshot": snap, "payload": payload_v3(old_cfg, snap), "t0": 60, "t0_wall": BASE + 60}))
    j.append_input(old, event(60.2, "response", {"request_id": "r", "http_status": 200, "raw": legacy_answer(0, "NO_TRADE")}))
    j.append_input(old, event(60.3, "command", {"command": "stop"}))
    rows = j.rows("old")
    assert verify_session(j, "old")[1]["matches"]
    j.close()
    cfg = replace(Config(), database=path)
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "test-no-network")
    engine = Engine(cfg, autostart=False)
    engine._start("development", "LIVE")
    try:
        for h in HORIZONS:
            assert engine.core.portfolios[account_name(h)].initial == pytest.approx(10000 - old.api_cost / 5)
            assert engine.core.portfolios[account_name(h, "direction")].initial == 10000
        assert engine.core.prompt_identity != old.prompt_identity
        assert engine.core.reducer_version == 4
        assert engine.journal.rows("old") == rows
        assert verify_session(engine.journal, "old")[1]["matches"]
    finally:
        engine.shutdown()
