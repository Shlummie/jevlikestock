"""Retiring breakout must remove entries, preserve Jev execution and retain evidence."""
import io
import json
import zipfile
from dataclasses import replace
import pytest
from jevpaper.config import Config, ROOT
from jevpaper.jev_rules import JevRulesConfig, PROTOCOL, specification
from jevpaper.jev_rules_core import JevRulesCore
from jevpaper.journal import Journal
from jevpaper.leverage import fixture_meta
from jevpaper.replay import verify_session
from jevpaper.rules import fixture_answer, payload
from test_four_rules import Run, metadata
from test_ten_minute import BASE


def test_new_protocol_is_frozen_and_all_trading_accounts_require_jev():
    cfg = JevRulesConfig()
    for key in ("protocol_id", "target_probability", "target_fraction", "last_model_slot_s"):
        with pytest.raises(ValueError):
            replace(cfg, **{key: 99})
    core = JevRulesCore(cfg, "new")
    assert core.view()["protocol_id"] == PROTOCOL and core.view()["reducer_version"] == 7
    assert len(core.variants) == 9 and all(v["model_dependent"] for v in core.variants.values())
    assert len(core.portfolios) == 10
    assert json.loads((ROOT / "docs/experiment-jev-rules.v1.json").read_text()) == specification()


@pytest.mark.parametrize("response", ["missing", "invalid", "valid"])
def test_dispatch_and_invalid_answers_cannot_create_an_independent_entry(response):
    run = Run(JevRulesCore(JevRulesConfig(), "gate", source="DEMO FIXTURE")).warm()
    run.until(65)
    snap = run.core.make_snapshot()
    assert "breakout_direction" not in snap["rule_features"]
    assert len(payload(run.core.cfg, snap)["questions"]) == 12
    snap["_scheduled_elapsed_s"] = 65
    # Even an old recorded signal cannot reintroduce an independent account.
    snap["rule_features"].update(breakout_direction="LONG", reversal_direction="LONG")
    run.send(65, "request_start", {"id": "r", "group_id": "r", "snapshot": snap,
        "payload": payload(run.core.cfg, snap), "t0": 65, "t0_wall": BASE + 65})
    assert not run.core.opportunities and not any(p.pending for p in run.core.portfolios.values())
    if response != "missing":
        raw = fixture_answer(0, snap) if response == "valid" else {}
        run.send(65.2, "response", {"request_id": "r", "http_status": 200, "raw": raw})
    run.feed(66, 65000)
    assert bool(run.core.fills) is (response == "valid")
    assert all(not name.startswith("breakout") for name in run.core.portfolios)
    assert all(not row["strategy"].startswith("breakout") for row in run.core.opportunities)


def test_full_jev_run_replays_and_exports_only_nine_strategies(tmp_path):
    journal = Journal(tmp_path / "jev-only.sqlite3")
    try:
        run = Run(JevRulesCore(JevRulesConfig(), "new", source="DEMO FIXTURE"), journal)
        journal.create_session({**metadata(run.core), "reducer_version": 7})
        run.send(0, "margin_metadata", {"raw": fixture_meta()})
        for step in range(1201):
            at = step / 2
            run.feed(at, 65000)
            if 60 <= at <= 585 and at % 5 == 0:
                run.answer(at)
        core, result = verify_session(journal, "new")
        assert result["matches"] and core.request_count == 106 and core.completion == "completed"
        assert core.now == 600 and not any(p.position or p.pending for p in core.portfolios.values())
        assert core.fills and core.view()["paired_comparisons"]
        assert not any(o["strategy"].startswith("breakout") for o in core.opportunities)
        with zipfile.ZipFile(io.BytesIO(journal.export("new"))) as archive:
            summary = json.loads(archive.read("summary.json"))
            assert summary["protocol_id"] == PROTOCOL and len(summary["portfolios"]) == 10
            assert "paired_exits.csv" in archive.namelist()
            assert "breakout" not in archive.read("comparison.csv").decode()
    finally:
        journal.close()


def test_predecessor_balances_carry_without_retired_accounts(tmp_path, monkeypatch):
    import jevpaper.engine as module
    path = tmp_path / "carry.sqlite3"
    journal = Journal(path)
    old = Run(journal=journal)
    journal.create_session(metadata(old.core))
    old.warm()
    old.answer(65)
    old.feed(66, 65000)
    old.until(126)
    old.send(126, "command", {"command": "stop"})
    old.until(128)
    balance = old.core.portfolios["selective_60s"].equity()
    assert balance < 10000 and old.core.status == "stopped"
    journal.close()
    cfg = replace(Config(), database=str(path))
    monkeypatch.setattr(module, "load_config", lambda: cfg)
    monkeypatch.setattr(module, "read_key", lambda: "")
    engine = module.Engine(cfg, autostart=False)
    try:
        engine._start("development", "DEMO FIXTURE", "jev_rules")
        assert engine.core.reducer_version == 8 and len(engine.core.portfolios) == 10
        assert engine.core.portfolios["selective_60s"].initial == balance
        assert engine.core.portfolios["selective_60s"].origin == 10000
        newest = engine.journal.sessions()[-1]
        assert newest["carry_from_session_id"] == "rules"
        assert len(newest["balances"]) == 10 and len(newest["carry"]) == 10
        assert verify_session(engine.journal, "rules")[1]["matches"]
    finally:
        engine.shutdown()
