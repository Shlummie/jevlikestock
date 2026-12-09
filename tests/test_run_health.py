"""A timer finishing must not imply that a model experiment was evaluated."""
import io
import json
import time
import zipfile
from dataclasses import replace
import pytest
from streamlit.testing.v1 import AppTest
from jevpaper.config import Config, ROOT
from jevpaper.rules import RulesConfig
from jevpaper.rules_core import RulesCore
from jevpaper.run_health import FeedClock, assess_run
from jevpaper.journal import Journal
from jevpaper.replay import verify_session
from test_four_rules import Run, metadata
from test_four_rules_gui import Backend
from test_ten_minute_gui import button


@pytest.mark.parametrize("ahead,blocked", [(2.15, True), (2, False), (.1, False), (-3, False), (-3.1, True)])
def test_clock_check_matches_frozen_freshness_limits(ahead, blocked):
    clock = FeedClock()
    clock.observe({"coin": "BTC", "time": (1800000000 + ahead) * 1000}, 10, 1800000000)
    result = clock.snapshot(10.5, RulesConfig())
    assert result["blocks_start"] is blocked
    assert result["exchange_ahead_s"] == pytest.approx(ahead)


def test_clock_diagnostic_recovers_and_does_not_reuse_stale_or_invalid_measurements():
    clock = FeedClock()
    clock.observe({"coin": "BTC", "time": 1800000002150}, 1, 1800000000)
    assert clock.snapshot(2, RulesConfig())["blocks_start"]
    for data in ({}, {"coin": "ETH", "time": 1}, {"coin": "BTC", "time": float("nan")}, None):
        clock.observe(data, 7, 1800000006)
    assert clock.snapshot(7, RulesConfig())["status"] == "unknown"
    clock.observe({"coin": "BTC", "time": 1800000007100}, 8, 1800000007)
    assert clock.snapshot(8, RulesConfig())["status"] == "ready"


def test_no_inference_is_distinct_from_valid_answers_with_no_trades():
    view = RulesCore(RulesConfig(), "empty").view()
    assert assess_run(view)["label"] == "Warm-up"
    view.update(status="stopped", completion="completed", now=600, skipped=106)
    result = assess_run(view)
    assert result["label"] == "No usable results" and "106" in result["message"]
    view.update(requests=100, latest_answers={"target_long_60s": {"choice": "NEITHER"}})
    assert assess_run(view)["label"] == "Completed" and assess_run(view)["usable"]
    view["latest_answers"] = {}
    assert assess_run(view)["label"] == "Model unavailable"


def test_clock_failure_blocks_live_start_without_creating_a_session(tmp_path, monkeypatch):
    import jevpaper.engine as module
    cfg = replace(Config(), database=str(tmp_path / "clock.sqlite3"))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    engine = module.Engine(cfg, autostart=False)
    try:
        now, wall = time.monotonic() - engine.boot_mono, time.time()
        engine.feed_clock.observe({"coin": "BTC", "time": (wall + 2.15) * 1000}, now, wall)
        engine._start("development", "LIVE", "four_rules")
        assert engine.core is None and not engine.journal.sessions()
        assert "Synchronize Windows time" in engine.problem
        engine._start("development", "DEMO FIXTURE", "four_rules")
        assert engine.core.source == "DEMO FIXTURE" and engine.core.request_count == 0
    finally:
        engine.shutdown()


def test_no_inference_is_visible_without_rewriting_recorded_completion(tmp_path):
    journal = Journal(tmp_path / "result.sqlite3")
    run = Run(journal=journal)
    journal.create_session(metadata(run.core))
    run.send(65, "skip", {"reason": "Feed stale or rebuilding 60 seconds of uninterrupted history", "count": 106})
    run.send(600, "tick", {})
    assert run.core.completion == "completed"  # Frozen historical lifecycle remains exact.
    with zipfile.ZipFile(io.BytesIO(journal.export("rules"))) as z:
        summary = json.loads(z.read("summary.json"))
        assert summary["completion"] == "completed"
        assert summary["result_assessment"]["status"] == "no_model_requests"
    assert verify_session(journal, "rules")[1]["matches"]
    journal.close()


def test_ui_labels_saved_zero_request_run_and_clock_block(monkeypatch):
    import jevpaper.engine
    from jevpaper.candle_rules import CandleRulesConfig
    from jevpaper.candle_rules_core import CandleRulesCore
    backend = Backend()
    backend.core = CandleRulesCore(CandleRulesConfig(), "empty")
    backend.core.apply({"id": "end", "kind": "tick", "at": 600, "wall": 1800000600, "data": {}})
    original = backend.snapshot
    backend.snapshot = lambda: {**original(), "feed_clock": {"blocks_start": True, "status": "blocked",
        "message": "Exchange timestamps are 2.15s ahead. Synchronize Windows time before starting."}}
    monkeypatch.setattr(jevpaper.engine, "get_engine", lambda: backend)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
    assert not app.exception
    assert next(m.value for m in app.metric if m.label == "Run status") == "No usable results"
    assert any("No Jev requests were sent" in e.value for e in app.error)
    assert button(app, "Start 10-minute experiment").disabled
    app.selectbox(key="rules_source").set_value("DEMO FIXTURE").run()
    assert not button(app, "Start 10-minute experiment").disabled
    assert not backend.commands
