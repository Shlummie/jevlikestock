"""Streamlit's own runner exercises controls without network or real Jev calls."""
import copy
import json
from streamlit.testing.v1 import AppTest
from jevpaper.config import Config, ROOT, digest
from jevpaper.core import Core
from jevpaper.jev import questions


class FakeEngine:
    def __init__(self):
        self.commands = []
        self.core = None
        self.archives = None

    def snapshot(self):
        v = self.core.view() if self.core else {}
        v.update(key_configured=True, problem="", preview_age=.1, preview_prices=[],
                 engine_alive=True, worker_id="single-test-worker", recovered=False,
                 archives=self.archives or ([{ "id": "gui", "reducer_version": 4, "mode": "development", "source": "DEMO FIXTURE",
                              "config": Config().public(), "config_hash": digest(Config().public()),
                              "prompt_hash": digest(questions())}] if self.core else []))
        return copy.deepcopy(v)

    def command(self, command, **args):
        self.commands.append(command)
        if command == "start":
            self.core = Core(Config(), "gui", args["mode"], args["source"])
        elif command == "pause":
            self.core.paused = True
        elif command == "resume":
            self.core.paused = False
        elif command == "stop":
            self.core.status = "stopped"


def legacy_app():
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20)
    app.session_state["lab_protocol"] = "Legacy horizons"
    return app.run()


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_opening_and_rerunning_gui_never_starts_billable_calls(monkeypatch):
    import jevpaper.engine
    backend = FakeEngine()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = legacy_app()
    assert not app.exception
    assert len([m for m in app.metric if m.label == "Net profit · estimate"]) == 10
    app.run()
    assert backend.commands == []


def test_gui_displays_current_and_exact_last_sent_indicators(monkeypatch):
    import jevpaper.engine
    from jevpaper.fixture import candle_fixture
    backend = FakeEngine()
    backend.core = Core(Config(), "gui", source="LIVE")
    backend.core.wall = 1800000000
    backend.core.indicators.ingest(candle_fixture(backend.core.wall), 0, backend.core.wall)
    values = backend.core.indicators.snapshot(0, backend.core.wall)
    backend.core.last_snapshot = {"technical_indicators": values}
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = legacy_app()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "RSI (14)") == f"{values['rsi']['value']:.2f}"
    assert next(m.value for m in app.metric if m.label == "MACD · USD") == f"{values['macd']['line_usd']:.3f}"
    assert any(json.loads(block.value) == values for block in app.json)
    assert backend.commands == []


def test_gui_start_pause_resume_flatten_stop_controls(monkeypatch):
    import jevpaper.engine
    backend = FakeEngine()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = legacy_app()
    app.selectbox(key="data_source").set_value("DEMO FIXTURE").run()
    button(app, "Start Session").click().run()
    app.run()
    assert not app.exception
    button(app, "Pause New Entries").click().run()
    app.run()
    button(app, "Resume Entries").click().run()
    app.run()
    button(app, "Flatten All Paper Positions").click().run()
    button(app, "Stop and Save").click().run()
    app.run()
    assert not app.exception
    assert backend.commands == ["start", "pause", "resume", "flatten", "stop"]
    assert button(app, "Start Session").disabled is False


def test_gui_compares_direction_and_baseline_without_changing_execution(monkeypatch):
    import jevpaper.engine
    from jevpaper.fixture import answer
    from test_experiment import warmed, request, response, event, bookmsg
    backend = FakeEngine()
    backend.core = warmed()
    request(backend.core)
    response(backend.core, raw=answer(0, "NO_TRADE", "DOWN"))
    backend.core.apply(event(60.6, "market", bookmsg(60.6)))
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = legacy_app()
    assert not app.exception
    assert len([m for m in app.metric if m.label == "Net profit · estimate"]) == 10
    assert next(m.value for m in app.metric if m.label == "Position") == "SHORT"
    app.selectbox(key="inspect_experiment").set_value("Cost-aware baseline").run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Position") == "FLAT"
    assert backend.commands == []


def test_replay_result_belongs_to_selected_saved_session(monkeypatch):
    import jevpaper.engine
    import jevpaper.replay
    backend = FakeEngine()
    backend.core = Core(Config(), "gui", source="DEMO FIXTURE")
    backend.core.status = "stopped"
    first = backend.snapshot()["archives"][0]
    backend.archives = [first, {**first, "id": "second"}]
    backend.journal = object()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    monkeypatch.setattr(jevpaper.replay, "verify_session", lambda j, sid: (None, {"session_id": sid, "matches": True}))
    app = legacy_app()
    button(app, "Verify offline replay").click().run()
    assert not app.exception
    results = [json.loads(block.value) for block in app.json if '"matches"' in block.value]
    assert results == [{"session_id": "second", "matches": True}]
    selector = next(s for s in app.selectbox if s.label == "Saved session")
    selector.set_value("development · DEMO FIXTURE · gui").run()
    assert not app.exception
    assert not [block for block in app.json if '"matches"' in block.value]


def test_saved_legacy_accounts_are_not_invented_and_public_preview_uses_live_prices(monkeypatch):
    import jevpaper.engine
    from jevpaper.core_v1 import Core as CoreV1
    from jevpaper.config_v1 import Config as ConfigV1
    backend = FakeEngine()
    backend.core = CoreV1(ConfigV1(), "gui", source="LIVE")
    backend.core.status = "stopped"
    backend.core.price_curve = [{"wall": 100, "mid": 65000, "fresh": True}]
    original_snapshot = backend.snapshot
    def snapshot():
        v = original_snapshot()
        v["preview_prices"] = [{"wall": 200, "mid": 90000, "fresh": True}]
        return v
    monkeypatch.setattr(backend, "snapshot", snapshot)
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = legacy_app()
    assert not app.exception
    profits = [m.value for m in app.metric if m.label == "Net profit · estimate"]
    assert profits == ["—"] * 5 + ["—", "—", "—", "$0.00", "—"]
    assert next(m.value for m in app.metric if m.label == "Position") == "Not recorded"
    assert next(m.value for m in app.metric if m.label == "Size BTC") == "—"
    price_plot = json.loads(app.get("plotly_chart")[0].proto.spec)
    assert price_plot["data"][0]["y"] == [90000]
    assert backend.commands == []
    app.selectbox(key="inspect_horizon").set_value(30).run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Position") == "FLAT"
