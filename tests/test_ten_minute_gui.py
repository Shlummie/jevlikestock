"""Exercise the actual Streamlit controls with a credential-free fake backend."""
import copy
from streamlit.testing.v1 import AppTest
from jevpaper.config import ROOT
from jevpaper.experiment import ExperimentConfig
from jevpaper.experiment_core import ExperimentCore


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
            assert kwargs["experiment"] == "confidence_leverage"
            self.core = ExperimentCore(ExperimentConfig(), "gui-ten", kwargs["mode"], kwargs["source"])
        else:
            self.core.apply({"id": str(len(self.commands)), "kind": "command", "at": self.core.now,
                             "wall": 1800000000, "data": {"command": command}})


def button(app, label):
    return next(b for b in app.button if b.label == label)


def test_default_new_experiment_is_ready_but_never_autostarts(monkeypatch):
    import jevpaper.engine
    backend = Backend()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    app.selectbox(key="lab_protocol").set_value("10-minute confidence & leverage").run()
    assert not app.exception
    assert app.selectbox(key="lab_protocol").value == "10-minute confidence & leverage"
    assert next(m.value for m in app.metric if m.label == "Time remaining") == "10:00"
    assert not button(app, "Start 10-minute experiment").disabled
    app.run()
    assert backend.commands == []


def test_new_controls_countdown_and_31_account_results(monkeypatch):
    import jevpaper.engine
    backend = Backend()
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    app.selectbox(key="lab_protocol").set_value("10-minute confidence & leverage").run()
    app.selectbox(key="ten_source").set_value("DEMO FIXTURE").run()
    button(app, "Start 10-minute experiment").click().run()
    app.run()
    assert not app.exception and len(backend.core.portfolios) == 31
    assert backend.core.request_count == 0
    assert button(app, "Start 10-minute experiment").disabled
    assert next(m.value for m in app.metric if m.label == "Run status") == "Warm-up"
    button(app, "Pause New Entries").click().run()
    app.run()
    assert backend.core.paused
    button(app, "Resume Entries").click().run()
    app.run()
    assert not backend.core.paused
    button(app, "Flatten All Paper Positions").click().run()
    app.run()
    assert backend.core.paused
    backend.core.apply({"id": "clock", "at": 132, "wall": 1800000132, "kind": "tick", "data": {}})
    app.run()
    assert next(m.value for m in app.metric if m.label == "Time remaining") == "07:48"
    button(app, "Stop and Save").click().run()
    app.run()
    assert not app.exception and backend.core.status == "stopped"
    assert backend.core.completion == "incomplete"
