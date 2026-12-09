"""Exercise controls through the actual Streamlit application without credentials."""
import copy
from streamlit.testing.v1 import AppTest
from jevpaper.config import ROOT
from jevpaper.candle_rules import CandleRulesConfig
from jevpaper.candle_rules_core import CandleRulesCore
from test_ten_minute_gui import button


class Backend:
    def __init__(self):
        self.core = None
        self.commands = []

    def snapshot(self):
        view = self.core.view() if self.core else {}
        view.update(key_configured=True, problem="", preview_age=.2, archives=[], engine_alive=True)
        return copy.deepcopy(view)

    def command(self, command, **kwargs):
        self.commands.append((command, kwargs))
        if command == "start":
            assert kwargs["experiment"] == "jev_rules"
            self.core = CandleRulesCore(CandleRulesConfig(), "gui-rules", kwargs["mode"], kwargs["source"])
        else:
            self.core.apply({"id": str(len(self.commands)), "at": self.core.now, "wall": 1800000000 + self.core.now,
                "kind": "command", "data": {"command": command}})


def test_default_jev_rules_ready_and_control_flow(monkeypatch):
    import jevpaper.engine
    backend = Backend()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    assert not app.exception and app.selectbox(key="lab_protocol").value == "Jev rules · 10 minutes"
    assert "Breakout continuation" not in str(app.markdown)
    assert next(m.value for m in app.metric if m.label == "Time remaining") == "10:00"
    app.run()
    assert backend.commands == []
    app.selectbox(key="rules_source").set_value("DEMO FIXTURE").run()
    button(app, "Start 10-minute experiment").click().run()
    app.run()
    assert not app.exception and len(backend.core.portfolios) == 10 and backend.core.request_count == 0
    assert app.selectbox(key="lab_protocol").disabled
    assert button(app, "Start 10-minute experiment").disabled
    button(app, "Pause New Entries").click().run()
    app.run()
    assert backend.core.paused
    button(app, "Resume Entries").click().run()
    app.run()
    assert not backend.core.paused
    button(app, "Flatten All Paper Positions").click().run()
    app.run()
    assert backend.core.paused
    backend.core.apply({"id": "clock", "at": 140, "wall": 1800000140, "kind": "tick", "data": {}})
    app.run()
    assert next(m.value for m in app.metric if m.label == "Time remaining") == "07:40"
    button(app, "Stop and Save").click().run()
    app.run()
    assert not app.exception and backend.core.status == "stopped" and backend.core.completion == "incomplete"
