import asyncio
from dataclasses import replace
import time
from jevpaper.config import Config
from jevpaper.engine import Engine
from jevpaper.replay import verify_session


def test_real_background_scheduler_skips_ticks_and_never_duplicates_requests(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "worker.sqlite"), cadence_s=.01,
                  request_cap=4, request_timeout_s=1)
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    async def no_network(self, client):
        await asyncio.Event().wait()
    monkeypatch.setattr(Engine, "_feed", no_network)
    monkeypatch.setattr(Engine, "_funding", no_network)
    monkeypatch.setattr(Engine, "_candles", no_network)
    monkeypatch.setattr(Engine, "_metadata", no_network)
    engine = Engine(cfg)
    time.sleep(.15)
    assert engine.core is None  # Opening the backend alone cannot call Jev.
    engine.command("start", source="DEMO FIXTURE", mode="evaluation")
    limit = time.monotonic() + 6
    while time.monotonic() < limit:
        view = engine.snapshot()
        if view.get("requests") == 4 and len(view.get("decisions", [])) == 4:
            break
        time.sleep(.05)
    assert engine.core.request_count == 4
    assert engine.core.skipped > 0
    sid = engine.core.session_id
    rows = engine.journal.rows(sid, True)
    inflight, peak = 0, 0
    for r in rows:
        if r["kind"] == "request_start":
            inflight += 1
            peak = max(peak, inflight)
        if r["kind"] == "response":
            inflight -= 1
    assert peak == 1 and inflight == 0
    assert engine.core.api_cost == 0
    assert verify_session(engine.journal, sid)[1]["matches"]
    engine.shutdown()


def test_explicit_new_session_carries_losses_and_freezes_configuration(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "carry.sqlite"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    engine = Engine(cfg, autostart=False)
    engine._start("evaluation", "DEMO FIXTURE")
    c = engine.core
    from jevpaper.jev import payload
    from jevpaper.fixture import answer, market_message
    snap = c.make_snapshot()
    assert snap
    base = c.wall - c.now
    engine._event("request_start", {"id": "r", "group_id": "g", "attempt": 1,
                  "snapshot": snap, "payload": payload(cfg,snap), "t0": 60, "t0_wall": base + 60}, at=60, wall=base+60)
    engine._event("response", {"request_id": "r", "http_status": 200, "raw": answer(0)}, at=60.2, wall=base+60.2)
    engine._event("market", market_message(120,base+60.6), at=60.6, wall=base+60.6)
    engine._event("command", {"command": "stop"}, at=61, wall=base+61)
    engine._event("market", market_message(120,base+61.5), at=61.5, wall=base+61.5)
    assert c.status == "stopped"
    prior = {n: p.equity() - c.allocated_api_cost(n) for n, p in c.portfolios.items()}
    assert all(prior[f"jev_{h}s"] < cfg.starting_equity_usd for h in (1, 5, 10, 30, 60))
    old_id, old_hash = c.session_id, c.config_identity
    cfg = replace(cfg, order_delay_s=.5)
    engine._start("evaluation", "DEMO FIXTURE")
    assert {n: p.initial for n, p in engine.core.portfolios.items()} == prior
    assert engine.core.session_id != old_id
    assert engine.core.config_identity != old_hash
    assert engine.journal.sessions()[0]["config"]["order_delay_s"] == .25
    engine.shutdown()


def test_recovery_cancels_stale_entries_and_preserves_ledger(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "recovery.sqlite"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    first = Engine(cfg, autostart=False)
    first._start("development", "DEMO FIXTURE")
    sid = first.core.session_id
    first.shutdown()
    second = Engine(cfg, autostart=False)
    assert second.core.session_id == sid
    assert second.core.status == "stopped"
    assert not second.core.market.books
    assert verify_session(second.journal, sid)[1]["matches"]
    second.shutdown()


def test_free_preview_side_verification_cannot_append_to_a_stopped_session(tmp_path, monkeypatch):
    import jevpaper.engine as module
    from jevpaper.core import Core
    cfg = replace(Config(), database=str(tmp_path / "preview.sqlite"))
    monkeypatch.setattr(module, "read_key", lambda: "")
    async def public_fills(client, request):
        return [{"tid": 99, "coin": "BTC", "side": "B", "crossed": True}]
    monkeypatch.setattr(module, "public_info", public_fills)
    engine = Engine(cfg, autostart=False)
    engine.core = Core(cfg, "preview", source="LIVE")
    engine.side_evidence = {"A": {"verified": True}}
    events = []
    monkeypatch.setattr(engine, "_event", lambda *args, **kwargs: events.append(args))
    trade = {"tid": 99, "time": 1234, "side": "B", "users": ["public-buyer", "public-seller"]}
    engine.core.status = "stopped"
    asyncio.run(engine._verify_side(None, trade))
    assert len(engine.side_evidence) == 2
    assert events == []
    engine.core.status = "running"
    asyncio.run(engine._verify_side(None, trade))
    assert events[0][0] == "side_verified"
    engine.shutdown()


def test_upgrade_carries_legacy_cost_to_30s_and_only_new_accounts_start_fresh(tmp_path, monkeypatch):
    import jevpaper.engine as module
    from jevpaper.config_v1 import Config as ConfigV1
    from jevpaper.core_v1 import Core as CoreV1
    from jevpaper.journal import Journal
    from jevpaper.jev_v3 import payload
    from jevpaper.fixture import legacy_answer
    from test_experiment import BASE, bookmsg, event
    path = str(tmp_path / "upgrade.sqlite")
    old_cfg = ConfigV1(database=path)
    old = CoreV1(old_cfg, "old", source="LIVE")
    j = Journal(path)
    j.create_session({"id": "old", "config": old_cfg.public(), "mode": "development", "source": "LIVE"})
    for i in range(121):
        j.append_input(old, event(i / 2, "market", bookmsg(i / 2)))
    snap = old.make_snapshot()
    j.append_input(old, event(60, "request_start", {"id": "r", "group_id": "g", "attempt": 1,
                   "snapshot": snap, "payload": payload(old_cfg, snap), "t0": 60, "t0_wall": BASE + 60}))
    j.append_input(old, event(60.2, "response", {"request_id": "r", "http_status": 200, "raw": legacy_answer(0, "NO_TRADE")}))
    j.append_input(old, event(60.3, "command", {"command": "stop"}))
    original_rows = j.rows("old")
    j.close()
    cfg = replace(Config(), database=path)
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "mock-no-network-key")
    engine = Engine(cfg, autostart=False)
    engine._start("development", "LIVE")
    assert engine.core.reducer_version == 4
    assert engine.core.portfolios["jev_30s"].initial == old_cfg.starting_equity_usd - old.api_cost
    assert old.api_cost > 0
    for h in (1, 5, 10, 60):
        assert engine.core.portfolios[f"jev_{h}s"].initial == cfg.starting_equity_usd
    assert engine.journal.rows("old") == original_rows
    assert verify_session(engine.journal, "old")[1]["matches"]
    engine.shutdown()
