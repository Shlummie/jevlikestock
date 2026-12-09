import asyncio
import copy
import json
import time
from types import SimpleNamespace
from dataclasses import replace
import httpx
import pytest
from streamlit.testing.v1 import AppTest
from jevpaper.config import ROOT, Config, digest
from jevpaper.diagnostic import DiagnosticConfig, MODEL
from jevpaper.diagnostic_core import DiagnosticCore
from jevpaper.diagnostic_ui import TITLE
from jevpaper.engine import Engine
from jevpaper import diagnostic_runtime as runtime
from jevpaper.security import Redactor
from jevpaper.jev import call_once
from jevpaper.replay import verify_session
from test_diagnostic import Run, BASE, response, metadata, book, envelope


def test_concurrent_dispatch_same_frozen_cutoff_and_recorded_arrivals(monkeypatch):
    r = Run().warm()
    r.core.source = "LIVE"  # Mocked HTTP below; not a provider request.
    sent, arrived = [], asyncio.Event()
    engine = SimpleNamespace(core=r.core, cfg=r.core.cfg, key="mock-secret", redactor=Redactor("mock-secret"), offset=60, session_mono=1000)
    engine._event = lambda kind, data, at=None, wall=None: r.send(60.01 if at is None else at, kind, data)
    monkeypatch.setattr(runtime, "time", SimpleNamespace(monotonic=lambda: 1000.01, time=lambda: BASE + 60.01))
    async def fake_call(client, key, payload, timeout, redactor):
        sent.append(copy.deepcopy(payload))
        if len(sent) == 2:
            arrived.set()
        await asyncio.wait_for(arrived.wait(), timeout=.5)
        is_b = "candles_1m" in json.loads(payload["state"])
        await asyncio.sleep(.002 if is_b else 0)
        at = 60.8 if is_b else 60.4
        return {"http_status": 200, "raw": response(), "error": None,
                "received_mono": 1000 + at - 60, "received_wall": BASE + at}
    monkeypatch.setattr(runtime, "call_once", fake_call)
    asyncio.run(runtime.request_pair(engine, object(), r.core.pending_dispatch()))
    assert len(sent) == 2 and r.core.request_count == 2 and r.core.unknown_usage_calls == 0
    states = [json.loads(p["state"]) for p in sent]
    assert states[0] == {k: v for k, v in states[1].items() if k != "candles_1m"}
    assert all(p["model"] == MODEL and set(p) == {"model", "state", "questions"} for p in sent)
    reqs = list(r.core.requests.values())
    assert reqs[0]["response_at"] == pytest.approx(60.4) and reqs[1]["response_at"] == pytest.approx(60.8)
    assert reqs[0]["payload_hash"] == digest(sent[0])


def test_http_adapter_shape_and_server_secret_never_in_recordable_response():
    calls = []
    secret = "local-test-token-do-not-log"
    def handler(request):
        assert str(request.url) == "https://api.typesafe.ai/v1/systemone"
        assert request.method == "POST" and request.headers["authorization"] == "Bearer " + secret
        calls.append(json.loads(request.content))
        raw = response(); raw["echo"] = "Bearer " + secret
        return httpx.Response(200, json=raw)
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await call_once(client, secret, {"model": MODEL, "state": "{}", "questions": {}}, 4, Redactor(secret))
    result = asyncio.run(run())
    assert len(calls) == 1 and secret not in json.dumps(result)
    assert result["received_mono"] > 0 and result["received_wall"] > 0


def test_expired_undispatched_pair_cannot_spend_allowance():
    r = Run().warm()
    for req in r.core.pending_dispatch():
        r.send(64, "diagnostic_request_start", {"request_id": req["id"], "payload_hash": req["payload_hash"]})
    assert r.core.request_count == 0 and not r.core.pending_dispatch()
    assert all(req["api_cost_usd"] == 0 and req["dispatched_at"] is None for req in r.core.requests.values())


def test_default_500_slots_are_bounded_when_scheduler_misses_days():
    r = Run(target=500)
    r.send(60 + 499 * 300 + 5, "tick")
    assert len(r.core.slots) == 500 and all(s["status"] == "invalid_snapshot" for s in r.core.slots)
    assert r.core.request_count == 0 and not r.core.pending_dispatch()
    assert len(r.core.view()["tickets"]) == 60
    assert r.core.report()["total_scheduled"] == 500
    r.send(r.core.drain_until, "tick")
    assert r.core.status == "stopped" and len(r.core.slots) == 500


def test_shadow_range_and_raw_confidence_do_not_change_paper_orders():
    a, b = Run(sid="one").warm().dispatch(), Run(sid="two").warm().dispatch()
    raw = response()
    raw["answers"]["direction_300s"]["confidence"] = 0.0001
    q = raw["answers"]["return_bucket_300s"]
    q["choice"] = "DOWN_LARGE"
    q["probabilities"] = {k: 1.0 if k == "DOWN_LARGE" else 0.0 for k in q["probabilities"]}
    for run, result in ((a, response()), (b, raw)):
        run.answer("A", 60.4, result).answer("B", 60.5, result)
        run.feed(60.8)
    lhs = [(t["timing"], t["system"], t["sign"], t["quantity_btc"], t["entry_arrival_at"], t["exit_arrival_at"], t["entry"]["price"] if t["entry"] else None) for t in a.core.tickets.values()]
    rhs = [(t["timing"], t["system"], t["sign"], t["quantity_btc"], t["entry_arrival_at"], t["exit_arrival_at"], t["entry"]["price"] if t["entry"] else None) for t in b.core.tickets.values()]
    assert lhs == rhs


def test_missing_shadow_answer_does_not_gate_valid_primary_direction():
    r = Run().warm().dispatch()
    raw = response(); del raw["answers"]["return_bucket_300s"]
    r.answer("A", 60.4, raw).answer("B", 60.5, raw)
    r.feed(60.8)
    assert all(req["eligible"] and req["answers"]["shadow_error"] for req in r.core.requests.values())
    r.feed(360)
    assert r.core.report()["range_scores"]["A"]["known_scored"] == 0
    assert r.core.report()["direction_all_available"]["A"]["known_direction_forecasts"] == 1


def test_post_cutoff_gap_does_not_leak_into_earlier_frozen_snapshot():
    r = Run()
    r.candles(0)
    r.send(0, "diagnostic_feed", envelope({"channel": "trades", "data": []}, "[]", 0, BASE, 9000, "e", "fast"))
    for i in range(120):
        r.feed(i / 2)
    seq_before = r.core.seq
    r.send(60.4, "diagnostic_gap", {"feed": "fast", "reason": "later disconnect"})
    s = r.core.slots[0]
    assert s["snapshot"] and s["snapshot"]["compact"]["volume_30s_status"] == "ready"
    assert s["snapshot"]["compact"]["last_processing_sequence"] == seq_before
    assert s["frozen_processed_at"] == 60.4
    assert r.core.tickets[f"{s['id']}:operational:always_UP"]["entry_arrival_at"] == pytest.approx(60.65)


@pytest.mark.parametrize("bps,label", [(-30, "DOWN_MEDIUM"), (-15, "DOWN_SMALL"), (-5, "SIDEWAYS"),
                                       (5, "SIDEWAYS"), (15, "UP_SMALL"), (30, "UP_MEDIUM")])
def test_decimal_endpoint_prices_keep_exact_bin_boundaries(bps, label):
    from jevpaper.diagnostic import bucket, endpoint_return
    assert bucket(endpoint_return(65000, 65000 + 6.5 * bps)) == label


def test_public_http_collector_retains_literal_payload_and_original_receipt():
    from jevpaper.engine import public_info
    literal = '[ { "coin": "BTC", "time": 1800000000076, "fundingRate": "0.00001" } ]'
    def handler(request):
        assert json.loads(request.content)["type"] == "fundingHistory"
        return httpx.Response(200, content=literal)
    async def fetch():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await public_info(c, {"type": "fundingHistory", "coin": "BTC"}, receipt=True)
    captured = asyncio.run(fetch())
    assert captured["raw_text"] == literal and captured["data"][0]["fundingRate"] == "0.00001"
    assert captured["received_wall"] > 0 and captured["received_mono"] > 0
    run = Run(base=BASE - 60)
    run.send(61, "diagnostic_funding_history", {"rates": captured["data"], "receipt_wall": BASE + 1})
    assert run.core.rates[int(BASE)]["time"] == 1800000000076


def test_real_engine_persists_campaign_on_explicit_start_resume_and_restart(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "engine.sqlite"))
    monkeypatch.setattr(module, "read_key", lambda: "")
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(runtime, "read_key", lambda: "")
    monkeypatch.setattr(runtime, "load_config", lambda: cfg)
    e = Engine(cfg, autostart=False)
    try:
        assert e.core is None and e.journal.sessions() == []
        e.command("start", experiment="diagnostic", source="DEMO FIXTURE", sample_target=2, new_campaign=True)
        asyncio.run(e._dispatch(None))
        sid, identity = e.core.session_id, e.core.config_identity
        assert e.core.status == "running" and e.core.request_count == 0
        e._event("command", {"command": "stop"})
        until = e.core.drain_until
        e._event("tick", {}, at=until, wall=e.core.wall + until - e.core.now)
        assert e.core.status == "stopped" and verify_session(e.journal, sid)[1]["matches"]
        exports = list((tmp_path / "exports").glob("diagnostic-*.zip"))
        assert len(exports) == 1
        runtime.start(e, {"source": "DEMO FIXTURE", "new_campaign": False, "sample_target": 99})
        assert e.core.session_id == sid and e.core.cfg.sample_target == 2 and e.core.config_identity == identity
        assert e.core.segment == 2 and len(e.journal.sessions()) == 1
    finally:
        e.shutdown()
    restored = Engine(cfg, autostart=False)
    try:
        assert restored.core.session_id == sid and restored.core.status == "stopped"
        assert restored.core.request_count == 0 and not restored.core.pending_dispatch()
        assert verify_session(restored.journal, sid)[1]["matches"]
        assert len(list((tmp_path / "exports").glob("diagnostic-*.zip"))) == 2
    finally:
        restored.shutdown()


class Backend:
    def __init__(self):
        self.core = None
        self.commands = []
    def snapshot(self):
        v = self.core.view() if self.core else {}
        return {**copy.deepcopy(v), "key_configured": True, "problem": "", "preview_age": .2,
                "archives": [], "engine_alive": True}
    def command(self, command, **kwargs):
        self.commands.append((command, kwargs))
        if command == "start":
            assert kwargs["experiment"] == "diagnostic"
            if not self.core or kwargs.get("new_campaign"):
                cfg = DiagnosticConfig(sample_target=kwargs["sample_target"], request_cap=2 * kwargs["sample_target"])
                self.core = DiagnosticCore(cfg, f"gui-{len(self.commands)}", source=kwargs["source"])
            command = "start"
        self.core.apply({"id": str(len(self.commands)), "at": self.core.now, "wall": BASE + self.core.now,
                         "kind": "command", "data": {"command": command}})


def test_streamlit_diagnostic_selection_start_stop_and_resume_only_after_click(monkeypatch):
    import jevpaper.engine as module
    backend = Backend()
    monkeypatch.setattr(module, "get_engine", lambda: backend)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=25).run()
    app.selectbox(key="lab_protocol").set_value(TITLE).run()
    assert not app.exception and backend.commands == []
    assert app.number_input(key="diag_target").value == 500
    app.selectbox(key="diag_source").set_value("DEMO FIXTURE").run()
    app.number_input(key="diag_target").set_value(2).run()
    app.button(key="diag_start").click().run(); app.run()
    assert not app.exception and backend.core.cfg.sample_target == 2 and backend.core.request_count == 0
    assert app.number_input(key="diag_target").disabled and app.button(key="diag_start").disabled
    assert not app.checkbox(key="diag_new").value
    app.button(key="diag_stop").click().run(); app.run()
    assert backend.core.status == "stopping" and app.button(key="diag_start").disabled
    backend.core.apply({"id": "drain", "at": 8, "wall": BASE + 8, "kind": "tick", "data": {}})
    app.run()
    assert not app.exception and backend.core.status == "stopped"
    assert app.button(key="diag_start").label == "Resume Session"
    before = len(backend.commands)
    app.run()
    assert len(backend.commands) == before
    app.button(key="diag_start").click().run(); app.run()
    assert backend.core.segment == 2 and backend.core.cfg.sample_target == 2 and not app.exception
