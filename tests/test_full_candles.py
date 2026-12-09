"""Full model history must be complete, causal, lossless and replayable."""
import copy
import io
import json
import zipfile
from dataclasses import replace
import pytest
from jevpaper.candles import CandleIndicators, COLUMNS
from jevpaper.candle_rules import CandleRulesConfig, candle_fixture, payload, questions, specification
from jevpaper.candle_rules_core import CandleRulesCore
from jevpaper.config import ROOT, digest
from jevpaper.journal import Journal
from jevpaper.leverage import fixture_meta
from jevpaper.replay import verify_session
from jevpaper.fixture import candle_fixture as closes_only
from test_four_rules import Run, metadata
from test_ten_minute import BASE


def test_full_window_preserves_every_ohlcv_record_and_excludes_unfinished_bars():
    cfg = CandleRulesConfig()
    cache = CandleIndicators(cfg)
    rows = candle_fixture(BASE)
    unfinished = {"s": "BTC", "i": "1m", "t": int(BASE * 1000), "T": int(BASE * 1000) + 59999}
    assert cache.ingest(list(reversed(rows)) + [unfinished], 0, BASE)
    history = cache.history_snapshot(0, BASE)
    assert history["columns"] == COLUMNS and history["count"] == 250
    assert history["rows"] == [[r["t"], r["T"], r["o"], r["h"], r["l"], r["c"], r["v"], r["n"]] for r in rows]
    assert history["rows"][-1][1] < BASE * 1000
    assert cache.history_snapshot(60, BASE + 60)["rows"] == history["rows"]
    assert cache.history_snapshot(-1, BASE - 1) is None
    assert cache.history_snapshot(76, BASE + 76) is None
    history["rows"][0][2] = -1
    assert cache.history_snapshot(0, BASE)["rows"][0][2] > 0


@pytest.mark.parametrize("change", ["missing_open", "missing_volume", "negative_volume", "nonfinite",
                                    "bad_range", "bad_trade_count", "duplicate_conflict", "gap"])
def test_invalid_history_never_falls_back_to_a_partial_or_previous_model_window(change):
    cache = CandleIndicators(CandleRulesConfig())
    rows = candle_fixture(BASE)
    assert cache.ingest(rows, 0, BASE)
    bad = copy.deepcopy(rows)
    if change == "missing_open":
        bad[-1].pop("o")
    elif change == "missing_volume":
        bad[-1].pop("v")
    elif change == "negative_volume":
        bad[-1]["v"] = -1
    elif change == "nonfinite":
        bad[-1]["o"] = "NaN"
    elif change == "bad_range":
        bad[-1]["h"] = bad[-1]["l"] - 1
    elif change == "bad_trade_count":
        bad[-1]["n"] = True
    elif change == "duplicate_conflict":
        bad.append({**bad[-1], "v": bad[-1]["v"] + 1})
    else:
        bad = candle_fixture(BASE, 251)
        bad.pop(-10)
    assert not cache.ingest(bad, 1, BASE + 1)
    assert cache.history_snapshot(1, BASE + 1) is None
    assert cache.snapshot(1, BASE + 1)["status"] == "unavailable"
    assert cache.ingest(rows, 2, BASE + 2)
    assert cache.history_snapshot(2, BASE + 2)["count"] == 250


def test_core_requires_full_history_refreshes_whole_window_and_freezes_request_data():
    run = Run(CandleRulesCore(CandleRulesConfig(), "window", source="DEMO FIXTURE")).warm()
    first = run.core.make_snapshot()
    assert first and first["candles_1m"]["count"] == 250
    before = copy.deepcopy(first)
    request = payload(run.core.cfg, first)
    assert len(json.loads(request["state"])["candles_1m"]["rows"]) == 250
    assert len(request["questions"]) == 12
    assert all("candles_1m.rows" in q["instructions"] for q in request["questions"].values())
    run.send(65, "candle_history", {"candles": closes_only(BASE + 65)})
    assert run.core.make_snapshot() is None and run.core.request_count == 0
    run.send(65, "candle_history", {"candles": candle_fixture(BASE + 65)})
    assert run.core.make_snapshot()
    run.until(125)
    second = run.core.make_snapshot()
    assert second["candles_1m"]["rows"][0][0] == first["candles_1m"]["rows"][0][0] + 60000
    assert first == before
    assert all(row[1] < second["snapshot_unix_ms"] for row in second["candles_1m"]["rows"])


def test_full_candle_protocol_is_frozen_and_full_run_exports_replay_exactly(tmp_path):
    cfg = CandleRulesConfig()
    for key in ("protocol_id", "indicator_history_bars", "max_entry_age_s", "dollar_cap"):
        with pytest.raises((ValueError, TypeError)):
            replace(cfg, **{key: 99})
    assert json.loads((ROOT / "docs/experiment-jev-candles.v1.json").read_text()) == specification()
    journal = Journal(tmp_path / "full-candles.sqlite3")
    try:
        run = Run(CandleRulesCore(cfg, "full", source="DEMO FIXTURE"), journal)
        journal.create_session({**metadata(run.core), "reducer_version": 8,
                                "questions": questions(), "prompt_hash": digest(questions())})
        run.send(0, "margin_metadata", {"raw": fixture_meta()})
        for step in range(1201):
            at = step / 2
            run.feed(at, 65000)
            if 60 <= at <= 585 and at % 5 == 0:
                run.answer(at)
        core, check = verify_session(journal, "full")
        assert check["matches"] and core.completion == "completed" and core.request_count == 106
        assert all(not p.position and not p.pending for p in core.portfolios.values())
        assert core.fills and len(core.portfolios) == 10
        for req in core.requests.values():
            state = json.loads(req["payload"]["state"])
            assert len(state["candles_1m"]["rows"]) == 250
            assert state["candles_1m"]["rows"][-1][1] < req["t0_wall"] * 1000
        with zipfile.ZipFile(io.BytesIO(journal.export("full"))) as archive:
            saved = [json.loads(line) for line in archive.read("recorded_inputs.jsonl").decode().splitlines()]
            requests = [row for row in saved if row["kind"] == "request_start"]
            assert len(requests) == 106
            assert all(len(json.loads(r["data"]["payload"]["state"])["candles_1m"]["rows"]) == 250 for r in requests)
            assert "paired_exits.csv" in archive.namelist()
    finally:
        journal.close()
