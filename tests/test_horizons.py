"""Independent horizon execution, shared usage, and historical compatibility."""
import copy
import pytest
from jevpaper.config import Config, HORIZONS, digest
from jevpaper.config_v1 import Config as ConfigV1
from jevpaper.core import account_name
from jevpaper.core_v1 import Core as CoreV1
from jevpaper.fixture import answer, legacy_answer
from jevpaper.jev import payload, validate
from jevpaper.replay import replay
from jevpaper.validation_v1 import validate as validate_v1
from test_experiment import BASE, bookmsg, event, warmed, request, response


def mixed_answers():
    raw = answer(0, "LONG")
    for h in HORIZONS:
        choice = "LONG" if h in (1, 10, 60) else "SHORT"
        a = raw["answers"][f"action_{h}s"]
        a.update(choice=choice, probabilities={label: .8 if label == choice else .1
                 for label in ("LONG", "SHORT", "NO_TRADE")})
    return raw


def test_all_five_choices_execute_with_their_own_original_deadlines_and_pnl():
    c = warmed()
    snap = c.make_snapshot()
    for h in HORIZONS:
        snap["returns_bps"][str(h)] = -2 if h in (1, 10, 60) else 2
    request(c, snapshot=snap)
    response(c, raw=mixed_answers())
    assert c.request_count == 1
    assert len(c.requests["r"]["payload"]["questions"]) == 10
    for h in HORIZONS:
        p, m = c.portfolios[account_name(h)], c.portfolios[account_name(h, "momentum")]
        assert p.pending["side"] == ("BUY" if h in (1, 10, 60) else "SELL")
        assert m.pending["side"] != p.pending["side"]
        assert p.pending["arrival_at"] == m.pending["arrival_at"] == 60.45
        assert p.pending["deadline"] == m.pending["deadline"] == 60 + h
    c.apply(event(60.6, "market", bookmsg(60.6)))
    c.apply(event(60.7, "funding_history", {"rates": [{"time": int(BASE * 1000 + 91), "fundingRate": .00001}]}))
    for step in range(122, 242):
        c.apply(event(step / 2, "market", bookmsg(step / 2)))
    for strategy in ("jev", "momentum"):
        for h in HORIZONS:
            p = c.portfolios[account_name(h, strategy)]
            assert not p.position and not p.pending
            assert len(p.trades) == 1
            t = p.trades[0]
            assert t["exit_wall"] == BASE + 60 + h + .5
            assert t["net_pnl"] < -1  # Flat price still pays spread, slippage and both fees.
            assert t["net_pnl"] == pytest.approx(t["gross_pnl"] - t["fees"])
    metrics = [c.view()["portfolios"][account_name(h)]["metrics"] for h in HORIZONS]
    assert sum(m["api_cost_estimate"] for m in metrics) == pytest.approx(c.api_cost / 2)
    for m in metrics:
        assert m["fully_net_estimate"] == pytest.approx(m["net_trading_pnl"] - c.api_cost / 10)


@pytest.mark.parametrize("latency,expected", [(.2, True), (.72, False), (1.1, False)])
def test_short_horizon_can_expire_without_blocking_the_longer_accounts(latency, expected):
    c = warmed()
    request(c)
    if latency > 1:
        c.apply(event(61, "market", bookmsg(61)))
    response(c, 60 + latency)
    assert bool(c.portfolios["jev_1s"].pending) is expected
    assert all(c.portfolios[account_name(h)].pending for h in HORIZONS if h > 1)
    assert c.portfolios["jev_60s"].pending["deadline"] == 120


def test_no_trade_charges_all_accounts_once_and_does_not_stack_positions():
    c = warmed()
    request(c)
    response(c)
    c.apply(event(60.6, "market", bookmsg(60.6)))
    deadlines = {n: p.position["deadline"] for n, p in c.portfolios.items() if p.position}
    cost = c.api_cost
    request(c, 60.7, reqid="r2", group="g2")
    response(c, 60.8, choice="NO_TRADE", reqid="r2")
    assert c.api_cost == pytest.approx(cost * 2)
    assert {n: p.position["deadline"] for n, p in c.portfolios.items() if p.position} == deadlines
    assert sum(c.allocated_api_cost(n) for n in c.portfolios) == pytest.approx(c.api_cost)
    assert len([f for f in c.fills if f["strategy"].startswith("jev_")]) == 5


@pytest.mark.parametrize("command", ["flatten", "stop"])
def test_controls_close_every_horizon_and_preserve_independent_balances(command):
    c = warmed()
    request(c)
    response(c, raw=mixed_answers())
    c.apply(event(60.6, "market", bookmsg(60.6)))
    c.apply(event(60.7, "command", {"command": command}))
    c.apply(event(60.96, "market", bookmsg(60.96)))
    assert all(not p.position and not p.pending for p in c.portfolios.values())
    assert all(len(c.portfolios[account_name(h)].trades) == 1 for h in HORIZONS)
    assert c.paused
    assert c.status == ("stopped" if command == "stop" else "running")


def test_raw_rounded_probabilities_are_retained_and_old_validation_stays_strict():
    raw = answer(0, "NO_TRADE")
    raw["answers"]["action_1s"]["probabilities"] = {"LONG": .03, "SHORT": .03, "NO_TRADE": .93}
    original = copy.deepcopy(raw)
    assert validate(raw) == raw["answers"]
    assert raw == original
    with pytest.raises(ValueError):
        validate_v1(raw)
    c = warmed()
    request(c)
    response(c, raw=raw)
    assert c.errors == 0 and c.rounded_responses == 1
    for malformed in ({"LONG": .02, "SHORT": .02, "NO_TRADE": .93},
                      {"LONG": .025, "SHORT": .025, "NO_TRADE": .94}):
        raw["answers"]["action_1s"]["probabilities"] = malformed
        with pytest.raises(ValueError):
            validate(raw)


def test_version_one_history_replays_with_original_accounts_and_validation():
    from jevpaper.jev_v3 import payload as legacy_payload
    cfg = ConfigV1()
    c = CoreV1(cfg, "legacy", source="LIVE")
    inputs = [event(i / 2, "market", bookmsg(i / 2)) for i in range(121)]
    expected = []
    for row in inputs:
        expected.extend(c.apply(row))
    snap = c.make_snapshot()
    raw = legacy_answer(0, "NO_TRADE")
    raw["answers"]["action_1s"]["probabilities"] = {"LONG": .03, "SHORT": .03, "NO_TRADE": .93}
    tail = [event(60, "request_start", {"id": "r", "group_id": "g", "attempt": 1,
            "snapshot": snap, "payload": legacy_payload(cfg, snap), "t0": 60, "t0_wall": BASE + 60}),
            event(60.2, "response", {"request_id": "r", "http_status": 200, "raw": raw})]
    for row in tail:
        expected.extend(c.apply(row))
    restored, actual = replay({"id": "legacy", "config": cfg.public(), "mode": "development", "source": "LIVE"}, inputs + tail)
    assert restored.reducer_version == 1
    assert set(restored.portfolios) == {"jev", "momentum", "buy_hold", "cash"}
    assert restored.errors == 1
    assert digest(actual) == digest(expected)
    with pytest.raises(ValueError, match="Unsupported"):
        replay({"reducer_version": 999}, [])
