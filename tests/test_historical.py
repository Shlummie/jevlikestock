import asyncio
import copy
import gzip
import io
import json
import math
import sqlite3
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import httpx
import pytest
from streamlit.testing.v1 import AppTest
from jevpaper.config import canonical, digest, ROOT
from jevpaper.diagnostic import MODEL, BUCKETS
from jevpaper.historical_data import (
    HistoricalConfig, MINUTE, HORIZON, FEATURES, utc_ms, validate_rows, parse_archive,
    fit_development, build_plan, outcome, window, features, current_state, ensure_archive)
from jevpaper.historical_run import HistoricalStore, HistoricalRunner
from jevpaper.historical_stats import score


@pytest.fixture(scope="module")
def dataset():
    cfg = HistoricalConfig(development_start="2025-08-31", sample_target=5,
                           test_end_exclusive="2025-09-02")
    start = utc_ms(cfg.development_start)
    rows = []
    for i in range(2880):
        close = 60000 + 40 * math.sin(i / 11) + 15 * math.cos(i / 17) + i * .003
        rows.append([start + i * MINUTE, start + (i + 1) * MINUTE - 1,
                     close - 1, close + 3, close - 3, close, 4 + .2 * math.sin(i / 3), 100 + i % 13])
    return cfg, rows


def response(direction="UP", *, model=MODEL, usage=True, shadow=True):
    raw = {"model": model, "answers": {
        "direction_300s": {"type": "choice", "choice": direction, "confidence": .1,
            "probabilities": {"UP": .6 if direction == "UP" else .4, "DOWN": .6 if direction == "DOWN" else .4}}}}
    if usage: raw["usage"] = {"input_tokens": 1000, "output_tokens": 0}
    if shadow: raw["answers"]["return_bucket_300s"] = {
        "type": "choice", "choice": "SIDEWAYS", "confidence": 0, "probabilities": {b: 1/7 for b in BUCKETS}}
    return {"http_status": 200, "raw": raw, "raw_text": canonical(raw), "error": None}


def prepared(tmp_path, dataset, mode="DEMO FIXTURE"):
    cfg, rows = dataset
    runner = HistoricalRunner(tmp_path)
    meta = runner.store.prepare(cfg, rows, [{"source": "synthetic-test"}], mode)
    return runner, meta


def test_development_reference_does_not_consume_any_september_rows(dataset):
    cfg, rows = dataset
    baseline = fit_development(rows, cfg)
    changed = copy.deepcopy(rows)
    split = utc_ms(cfg.test_start)
    for row in changed:
        if row[0] >= split:
            for i in (2, 3, 4, 5): row[i] *= 50
            row[6] *= 9
    assert fit_development(changed, cfg) == baseline
    assert max(e["outcome"]["endpoint_unix_ms"] for e in baseline["examples"]) <= split - HORIZON
    assert all(e["cutoff_unix_ms"] < split for e in baseline["examples"])


def test_same_cutoff_payloads_mask_dates_prices_and_holdout_labels(dataset):
    cfg, rows = dataset
    frozen = fit_development(rows, cfg)
    plan = build_plan(rows, cfg, frozen)
    assert len(plan) == cfg.sample_target
    for case in plan:
        a, b = [json.loads(case["requests"][k]["state"]) for k in ("A", "B")]
        assert a == {k:v for k,v in b.items() if k not in ("development_examples", "example_policy")}
        assert len(a["current_history"]["rows"]) == 250 and len(b["development_examples"]) == 8
        assert a["current_history"]["rows"][-1][0] == 0
        assert a["current_history"]["rows"][-1][4] == 100
        assert "2025-09" not in canonical(a) and str(case["cutoff_unix_ms"]) not in canonical(a)
        assert "cutoff_unix_ms" not in canonical(a)
        assert "next_5m_return_bps" not in canonical(a)
        assert case["history_last_close_unix_ms"] < case["cutoff_unix_ms"]
        assert all(t < utc_ms(cfg.test_start) for t in case["example_cutoffs_unix_ms"])
        assert case["requests"]["A"]["questions"] == case["requests"]["B"]["questions"]
        assert all(p["model"] == MODEL for p in case["requests"].values())


def test_future_modification_cannot_change_earlier_test_request(dataset):
    cfg, rows = dataset
    frozen = fit_development(rows, cfg)
    before = build_plan(rows, cfg, frozen)
    cutoff = before[1]["cutoff_unix_ms"]
    modified = copy.deepcopy(rows)
    for row in modified:
        if row[0] >= cutoff:
            for j in (2, 3, 4, 5): row[j] *= 2
    after = build_plan(modified, cfg, frozen)
    assert before[:2] == after[:2]
    assert outcome(rows, cutoff) != outcome(modified, cutoff)


def test_selection_spans_test_interval_and_never_selects_by_outcome(dataset):
    cfg, rows = dataset
    frozen = fit_development(rows, cfg)
    p = build_plan(rows, cfg, frozen)
    assert p[0]["cutoff_unix_ms"] == utc_ms(cfg.test_start)
    assert p[-1]["cutoff_unix_ms"] == utc_ms(cfg.test_end_exclusive) - HORIZON
    assert all((b["cutoff_unix_ms"] - a["cutoff_unix_ms"]) >= HORIZON for a,b in zip(p,p[1:]))
    changed = copy.deepcopy(frozen)
    for e in changed["examples"]: e["outcome"]["return_bps"] *= -1
    other = build_plan(rows, cfg, changed)
    assert [c["example_cutoffs_unix_ms"] for c in p] == [c["example_cutoffs_unix_ms"] for c in other]


def test_candle_boundary_and_units(dataset):
    cfg, rows = dataset; cutoff = utc_ms(cfg.test_start)
    history = window(rows, cutoff)
    assert len(history) == 250 and history[-1][1] == cutoff - 1
    start = history[-1][5]
    changed = copy.deepcopy(rows); changed[1444][5] = start * 1.001
    assert outcome(changed, cutoff)["return_bps"] == pytest.approx(10)
    state = current_state(history, features(history))
    assert state["last_close_index"] == 100 and state["forecast_deadline_minute"] == 5
    assert state["current_history"]["rows"][0][0] == -249
    with pytest.raises(ValueError): window(rows, cutoff + 1)


def test_missing_zero_volume_is_not_fabricated(dataset):
    cfg, rows = dataset
    history = copy.deepcopy(window(rows, utc_ms(cfg.test_start)))
    for row in history: row[6] = 0
    f = features(history)
    assert f["volume_5m_to_60m"] is None
    state = current_state(history, f)
    assert all(row[5] is None for row in state["current_history"]["rows"])


def test_gaps_duplicates_checksum_and_archive_paths_fail_closed(tmp_path, dataset):
    _, rows = dataset
    with pytest.raises(ValueError): validate_rows(rows[:500] + rows[501:])
    with pytest.raises(ValueError): validate_rows(rows[:500] + rows[499:])
    name = tmp_path / "BTCUSDT-1m-2025-08.zip"
    name.write_bytes(b"corrupt")
    Path(str(name)+".CHECKSUM").write_text("0"*64+"  "+name.name)
    with pytest.raises(ValueError, match="checksum"): ensure_archive(tmp_path, "2025-08")
    with zipfile.ZipFile(name, "w") as z:
        z.writestr("one.csv", "garbage\n"); z.writestr("../../two.csv", "garbage\n")
    with pytest.raises(ValueError, match="contents"): parse_archive(name)


def test_prepare_restart_and_inspection_never_call_provider(tmp_path, dataset, monkeypatch):
    async def forbidden(*args, **kwargs): raise AssertionError("No automatic paid inference")
    monkeypatch.setattr("jevpaper.historical_run.call_once", forbidden)
    runner, meta = prepared(tmp_path, dataset, "LIVE")
    sid=meta["id"]
    assert runner.snapshot(sid)["attempts"] == 0
    assert runner.snapshot(sid)["status"] == "prepared"
    restored = HistoricalRunner(tmp_path)
    assert not restored.busy and restored.snapshot(sid)["attempts"] == 0
    with pytest.raises(ValueError, match="sealed"): score(runner.store,sid)
    with pytest.raises(sqlite3.IntegrityError):
        runner.store.db.execute("UPDATE studies SET metadata='{}' WHERE id=?", (sid,))


def test_fixed_mocked_run_is_fast_sealed_until_complete_and_reproducible(tmp_path,dataset):
    runner, meta = prepared(tmp_path,dataset)
    sid=meta["id"]
    asyncio.run(runner.run(sid, key="", pace=False))
    view=runner.snapshot(sid)
    assert view["status"] == "complete" and view["attempts"] == 10
    assert view["finished_cases"] == 5 and view["api_cost_usd"] == 0
    report=view["report"]
    assert score(runner.store,sid) == report
    assert report["paired_valid"] == 5 and len(report["cases"]) == 5
    assert report["paired_B_minus_A_signed_bps"]["status"] == "insufficient_coverage"
    assert all(p["executable_net_pnl_usd"] is None for p in report["performance"])
    with zipfile.ZipFile(io.BytesIO(runner.store.export(sid))) as z:
        assert {"plan.json.gz", "candles.json.gz", "development.json.gz", "requests.jsonl", "events.jsonl", "implementation.zip", "report.json", "results.csv"} <= set(z.namelist())
    with pytest.raises(ValueError,match="finalized"): runner.start(sid)


def test_stop_resume_has_no_duplicate_requests_and_no_scores_during_pause(tmp_path,dataset):
    runner,meta=prepared(tmp_path,dataset,"LIVE"); sid=meta["id"]
    sent=[]
    async def fake(client,key,payload,timeout,redactor):
        sent.append(copy.deepcopy(payload))
        if len(sent)==2: runner.stop_flag.set()
        return response()
    asyncio.run(runner.run(sid, caller=fake, client=object(), key="mock", pace=False))
    assert runner.snapshot(sid)["status"] == "paused" and runner.snapshot(sid)["report"] is None
    assert runner.snapshot(sid)["attempts"] == 2
    runner.stop_flag.clear()
    async def resume(*args): return response()
    asyncio.run(runner.run(sid,caller=resume,client=object(),key="mock",pace=False))
    v=runner.snapshot(sid)
    assert v["status"]=="complete" and v["attempts"]==10
    assert v["api_cost_usd"]==pytest.approx(10*.000042)


def test_mismatch_and_unknown_usage_stop_remaining_paid_calls(tmp_path,dataset):
    for name,raw in (("mismatch",response(model="different")), ("usage",response(usage=False))):
        runner,meta=prepared(tmp_path/name,dataset,"LIVE")
        async def fake(*args): return raw
        asyncio.run(runner.run(meta["id"],caller=fake,client=object(),key="mock",pace=False))
        v=runner.snapshot(meta["id"])
        assert v["status"]=="halted" and v["attempts"] <= 2 and v["report"] is None


def test_interrupted_call_is_never_retried_and_cost_remains_unknown(tmp_path,dataset):
    runner,meta=prepared(tmp_path,dataset,"LIVE"); sid=meta["id"]
    runner.store.request(sid,1,"A","started",{"payload_hash":"test","wall":1})
    async def forbidden(*args): raise AssertionError("Must not retry uncertain billing")
    asyncio.run(runner.run(sid,caller=forbidden,client=object(),key="mock",pace=False))
    v=runner.snapshot(sid)
    assert v["attempts"]==1 and v["unknown_costs"]==1 and v["status"]=="halted"


def test_budget_blocks_before_call_and_shadow_failure_does_not_remove_direction(tmp_path,dataset):
    cfg,rows=dataset
    runner=HistoricalRunner(tmp_path/"budget")
    meta=runner.store.prepare(replace(cfg,max_api_usd=.0000001),rows,[],"LIVE")
    async def forbidden(*args): raise AssertionError("Cost cap must precede dispatch")
    asyncio.run(runner.run(meta["id"],caller=forbidden,client=object(),key="mock",pace=False))
    assert runner.snapshot(meta["id"])["attempts"]==0
    runner,meta=prepared(tmp_path/"shadow",dataset,"LIVE")
    async def fake(*args): return response(shadow=False)
    asyncio.run(runner.run(meta["id"],caller=fake,client=object(),key="mock",pace=False))
    report=runner.snapshot(meta["id"])["report"]
    assert report["paired_valid"]==5 and report["range_same_paired_cohort"]["A"]["scored"]==0


def test_cost_is_charged_once_and_cash_remains_cash(tmp_path,dataset):
    runner,meta=prepared(tmp_path,dataset,"LIVE")
    async def fake(*args): return response()
    asyncio.run(runner.run(meta["id"],caller=fake,client=object(),key="mock",pace=False))
    report=runner.snapshot(meta["id"])["report"]
    for row in report["performance"]:
        if row["system"] in ("A","B"):
            assert row["all_request_api_usd"]==pytest.approx(.000042*5)
            assert row["paired_price_pnl_less_all_api_usd"]==pytest.approx(row["gross_price_pnl_usd"]-.000042*5)
            assert row["hypothetical_11bp_less_all_api_usd"]==pytest.approx(row["gross_price_pnl_usd"]-5*1.1-.000042*5)
        elif row["system"]=="cash":
            assert row["gross_price_pnl_usd"]==row["hypothetical_20bp_less_all_api_usd"]==0


def test_frozen_data_and_plan_corruption_block_resume(tmp_path,dataset):
    runner,meta=prepared(tmp_path,dataset)
    path=runner.store.folder_for(meta["id"])/"plan.json.gz"
    plan=runner.store.read_plan(meta["id"]); plan[0]["requests"]["A"]["state"]="tampered"
    path.write_bytes(gzip.compress(canonical(plan).encode()))
    with pytest.raises(ValueError,match="changed"): runner.store.read_plan(meta["id"])


def test_historical_gui_opens_prepared_with_no_calls(tmp_path,dataset,monkeypatch):
    runner,meta=prepared(tmp_path,dataset,"LIVE")
    from jevpaper import historical_ui
    monkeypatch.setattr(historical_ui,"get_historical_runner",lambda:runner)
    script = '''
import streamlit as st
from types import SimpleNamespace
from jevpaper.historical_ui import render_historical
render_historical(SimpleNamespace(snapshot=lambda:{'status':'stopped'}))
'''
    app=AppTest.from_string(script).run(timeout=20)
    assert not app.exception
    assert app.button(key="hist_start").label=="Start historical test"
    assert not app.button(key="hist_start").disabled
    assert app.button(key="hist_stop").disabled
    assert runner.snapshot(meta["id"])["attempts"]==0
