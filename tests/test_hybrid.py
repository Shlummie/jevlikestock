"""Learned-model study invariants; all inference here is mocked or synthetic."""
import asyncio
import copy
import gzip
import io
import json
import math
import sqlite3
import time
import zipfile
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from jevpaper.config import ROOT, Config, canonical, digest
from jevpaper.execution_guard import ExperimentLease
from jevpaper.hybrid_data import (HybridConfig, MINUTE, HOUR, MODEL, BUCKETS, ALPHAS,
    build_plan, bucket, schedule, request_for, outcome, fixture_response, validate_answer)
from jevpaper.hybrid_model import (fit_ridge, predict, fit_candidates, select_models, vector,
    decision, feature_order)
from jevpaper.hybrid_run import HybridRunner
from jevpaper.hybrid_dispatch import DispatchLimits
from jevpaper.hybrid_stats import block_difference, evaluate
from jevpaper.jev import call_once


@pytest.fixture(scope="module")
def data():
    cfg = HybridConfig(training_start="2025-10-29", development_start="2025-10-30",
                       test_start="2025-10-31", test_end_exclusive="2025-11-02")
    start, _, _, end = cfg.boundaries
    bars = []
    for i in range((end - start) // MINUTE):
        close = 60000 + 90 * math.sin(i / 97) + 16 * math.cos(i / 17) + i * .02
        bars.append([start + i * MINUTE, start + (i + 1) * MINUTE - 1,
                     close - 1, close + 3, close - 3, close, 4 + .2 * math.sin(i / 3), 100 + i % 13])
    plan = build_plan(bars, cfg)
    records = {c["number"]: {"status": "valid", "stage": c["stage"], "api_cost_usd": .000042,
                           "answers": validate_answer(fixture_response(c))} for c in plan}
    return cfg, bars, plan, records


def prepared(tmp_path, data, **config):
    cfg, bars, _, _ = data
    cfg = replace(cfg, **config)
    runner = HybridRunner(tmp_path / "data" / "hybrid")
    meta = runner.store.prepare(cfg, bars, [{"source": "synthetic-test-only"}], "DEMO FIXTURE")
    return runner, meta


def mocked_live_inputs(runner, sid):
    # Only unit tests inject the small fixture into the paid-request code path.
    # The real Start validates the production dates and exact counts.
    meta, cfg, plan, bars = runner._inputs(sid)
    meta["mode"] = "LIVE"
    return meta, cfg, plan, bars


def response(case):
    raw = fixture_response(case)
    return {"http_status": 200, "raw": raw, "raw_text": canonical(raw), "error": None}


def run_mock(runner, meta, caller, *, pace=False):
    asyncio.run(runner.run(meta["id"], caller=caller, client=object(), key="mock-secret",
                          pace=pace, _inputs=mocked_live_inputs(runner, meta["id"])))


def test_exact_schedule_gap_warmup_and_last_label():
    cfg = HybridConfig(); slots = schedule(cfg)
    assert Counter(c["stage"] for c in slots) == {"training": 1482, "development": 719, "test": 1464}
    assert len(slots) == 3665
    assert slots[0]["cutoff_unix_ms"] == cfg.boundaries[0] + 5 * HOUR
    for stage, split in zip(("training", "development"), cfg.boundaries[1:3]):
        assert max(c["cutoff_unix_ms"] + HOUR for c in slots if c["stage"] == stage) == split - HOUR
    test = [c for c in slots if c["stage"] == "test"]
    assert test[0]["cutoff_unix_ms"] == cfg.boundaries[2]
    assert test[-1]["cutoff_unix_ms"] + HOUR == cfg.boundaries[-1]
    assert Counter(c["day"][:7] for c in test) == {"2025-10": 744, "2025-11": 720}


@pytest.mark.parametrize("value,expected", [(-50.001,0),(-50,1),(-25.001,1),(-25,2),(-10.001,2),
    (-10,3),(0,3),(10,3),(10.001,4),(25,4),(25.001,5),(50,5),(50.001,6)])
def test_range_boundaries(value, expected):
    assert bucket(value) == BUCKETS[expected]


def test_causal_requests_mask_dates_prices_and_ignore_future(data):
    cfg, bars, plan, _ = data
    case = plan[24]
    changed = copy.deepcopy(bars)
    for row in changed:
        if row[0] >= case["cutoff_unix_ms"]:
            for col in (2,3,4,5): row[col] *= 10
    assert request_for(case, changed, cfg) == case["request"]
    assert outcome(changed, case["cutoff_unix_ms"]) != outcome(bars, case["cutoff_unix_ms"])
    state = json.loads(case["request"]["state"])
    assert state["forecast_deadline_minute"] == 60
    assert len(state["current_history"]["rows"]) == 250
    assert state["current_history"]["rows"][0][0] == -249
    assert state["current_history"]["rows"][-1][0] == 0
    assert state["current_history"]["rows"][-1][4] == 100
    assert "2025-" not in case["request"]["state"]
    assert str(case["cutoff_unix_ms"]) not in case["request"]["state"]
    assert not {"development_examples", "outcome", "previous_scores", "date"}.intersection(state)
    assert len(case["features"]) == 11
    index = (case["cutoff_unix_ms"] - bars[0][0]) // MINUTE
    changed[index + 59][5] = bars[index-1][5] * 1.0025
    assert outcome(changed, case["cutoff_unix_ms"])["return_bps"] == pytest.approx(25)


def test_ridge_matches_direct_solution_and_training_only_imputation():
    x = [[1., None, None], [2., 3., None], [4., 5., None], [8., 7., None]]
    y = np.array([3., 5., 9., 17.])
    m = fit_ridge(x, y, 10, ["x", "missing", "empty"])
    assert m["medians"] == [3., 5., 0.]
    imputed = np.array([[1,5,0],[2,3,0],[4,5,0],[8,7,0]], float)
    z = (imputed - m["means"]) / m["scales"]
    expected = np.linalg.solve(z.T @ z + 10 * np.eye(3), z.T @ (y-y.mean()))
    assert np.allclose(m["coefficients"], expected, atol=1e-12)
    assert predict(m, [3., None, None]) == predict(m, [3., 5., 0.])
    original = copy.deepcopy(m)
    predict(m, [100000., 900000., 700000.])
    assert m == original
    m["intercept"] += 1
    with pytest.raises(ValueError, match="changed"): predict(m, [1,2,3])


def test_test_outcomes_cannot_change_models_or_selection(data):
    cfg, bars, plan, responses = data
    models = fit_candidates(plan, bars, responses)
    chosen = select_models(plan, bars, responses, models)
    changed = copy.deepcopy(bars)
    for row in changed:
        if row[0] >= cfg.boundaries[2]:
            for col in (2,3,4,5): row[col] *= 100
            row[6] *= 10
    changed_plan = build_plan(changed, cfg)
    assert fit_candidates(changed_plan, changed, responses) == models
    assert select_models(changed_plan, changed, responses, models) == chosen
    assert not chosen["refit_on_development"]
    for arm in ("A", "B"):
        assert chosen["selected"][arm]["model"] in models["models"][arm]
    assert len(models["models"]["A"][0]["feature_order"]) == 11
    assert len(models["models"]["B"][0]["feature_order"]) == 19


def test_common_training_cohort_and_95_percent_gate(data):
    cfg, bars, plan, responses = data
    records = copy.deepcopy(responses)
    records[1]["status"] = "invalid_answer"
    with pytest.raises(ValueError, match="95% valid training"):
        fit_candidates(plan, bars, records)  # 17/18 is below 95%.
    extended = [{**plan[0], "number": i} for i in range(1, 21)]
    rec = {i: copy.deepcopy(responses[1]) for i in range(1,21)}
    rec[1]["status"] = "invalid_answer"
    models = fit_candidates(extended, bars, rec)
    assert models["common_training_case_numbers"] == list(range(2,21))
    assert all(m["training_rows"] == 19 for ms in models["models"].values() for m in ms)


def test_selection_tie_prefers_cash_and_stronger_regularization(data):
    cfg, bars, plan, responses = data
    candidates = fit_candidates(plan, bars, responses)
    for ms in candidates["models"].values():
        for model in ms:
            model["coefficients"] = [0.] * len(model["coefficients"])
            model["intercept"] = 0.
            model["hash"] = digest({k:v for k,v in model.items() if k != "hash"})
    candidates["hash"] = digest({k:v for k,v in candidates.items() if k != "hash"})
    selected = select_models(plan, bars, responses, candidates)
    assert len(selected["comparisons"]) == 48
    for arm in ("A", "B"):
        assert selected["selected"][arm]["model"]["alpha"] == 1000
        assert selected["selected"][arm]["threshold_bps"] is None
    assert decision(11, 11) == decision(-11, 11) == decision(1e6, None) == 0
    assert decision(11.001, 11) == 1 and decision(-11.001, 11) == -1


def test_answer_requires_both_distributions_and_preserves_raw_rounding(data):
    raw = fixture_response(data[2][0])
    assert validate_answer(raw)["direction_3600s"]["scoring_probabilities"]["UP"] in (.65,.35)
    rounded = raw["answers"]["return_bucket_3600s"]
    rounded["probabilities"] = {b: .14 for b in BUCKETS}
    result = validate_answer(raw)
    assert result["return_bucket_3600s"]["probability_sum_as_returned"] == pytest.approx(.98)
    assert sum(result["return_bucket_3600s"]["scoring_probabilities"].values()) == pytest.approx(1)
    assert rounded["probabilities"]["SIDEWAYS"] == .14
    del raw["answers"]["return_bucket_3600s"]
    with pytest.raises(ValueError): validate_answer(raw)


def test_prepare_open_restart_frozen_inputs_and_immutable_ledger(tmp_path, data):
    runner, meta = prepared(tmp_path, data); sid = meta["id"]
    assert runner.snapshot(sid)["attempts"] == 0
    assert runner.snapshot(sid)["report"] is None
    assert not HybridRunner(runner.store.folder).busy
    with pytest.raises(ValueError, match="fixed July-November"):
        data[0].validate_mode("LIVE")
    with pytest.raises(sqlite3.IntegrityError):
        runner.store.db.execute("UPDATE studies SET metadata='{}' WHERE id=?", (sid,))
    with pytest.raises(ValueError, match="frozen before"):
        runner.store.request(sid, meta["first_test_number"], "started", {"stage":"test"})
    plan = runner.store.read_frozen(sid, "plan")
    plan[0]["request"]["state"] = "tampered"
    path = runner.store.folder_for(sid) / "plan.json.gz"
    path.write_bytes(gzip.compress(canonical(plan).encode()))
    with pytest.raises(ValueError, match="inputs changed"): runner.start(sid)
    assert not runner.lease.held


def test_complete_mock_pipeline_freeze_order_costs_replay_and_exports(tmp_path, data):
    runner, meta = prepared(tmp_path, data); sid = meta["id"]
    plan = data[2]; calls = []
    async def fake(client, key, request, timeout, redactor):
        case = plan[len(calls)]
        calls.append(request)
        if case["stage"] == "test":
            assert runner.store.artifact(sid, "frozen_models") is not None
            assert runner.snapshot(sid)["report"] is None
        return response(case)
    run_mock(runner, meta, fake)
    view = runner.snapshot(sid); report = view["report"]
    assert view["status"] == "complete" and len(calls) == len(plan) == view["attempts"]
    assert len(report["cases"]) == meta["stage_counts"]["test"]
    assert view["api_cost_usd"] == pytest.approx(len(plan) * .000042)
    records = {r["number"]: r for r in runner.store.records(sid, "finished")}
    live_meta = {**meta, "mode":"LIVE"}
    assert evaluate(plan, data[1], records, view["frozen_models"], live_meta) == report
    b = next(p for p in report["performance"] if p["system"] == "B")
    assert b["test_api_usd"] == pytest.approx(meta["stage_counts"]["test"] * .000042)
    assert b["hypothetical_net_11bp_usd"] == pytest.approx(b["gross_price_pnl_usd"] - 1.1*b["trades"] - b["test_api_usd"])
    assert report["B_net_11bp_including_research_api_usd"] == pytest.approx(b["hypothetical_net_11bp_usd"] - report["research_api_cost_usd"])
    cash = next(p for p in report["performance"] if p["system"] == "cash")
    assert cash["trades"] == cash["hypothetical_net_11bp_usd"] == 0
    assert report["paired_net_11bp_differences"]["B_minus_A"]["scheduled_cases"] == 48
    assert all(p["executable_net_pnl_usd"] is None for p in report["performance"])
    with zipfile.ZipFile(io.BytesIO(runner.store.export(sid))) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        assert {"metadata.json","plan.json.gz","candles.json.gz","implementation.zip","requests.jsonl",
                "events.json","training_models.json","frozen_models.json","report.json","results.csv"} <= set(z.namelist())
        events = json.loads(z.read("events.json"))
        freeze = next(e for e in events if e["kind"] == "models_frozen")
        starts = runner.store.records(sid, "started")
        assert freeze["wall"] <= min(r["wall"] for r in starts if r["stage"] == "test")
        assert "mock-secret" not in z.read("requests.jsonl").decode()
    with pytest.raises(ValueError, match="finalized"): runner.start(sid)
    assert not runner.lease.held


def test_invalid_test_answers_become_cash_keep_cost_and_fail_month_coverage(tmp_path,data):
    runner, meta = prepared(tmp_path, data)
    plan = data[2]; count = 0
    async def fake(*args):
        nonlocal count
        case = plan[count]; count += 1
        result = response(case)
        if case["stage"] == "test" and case["day"] == "2025-10-31":
            result["raw"]["answers"].pop("return_bucket_3600s")
        return result
    run_mock(runner,meta,fake)
    report = runner.snapshot(meta["id"])["report"]
    invalid = [c for c in report["cases"] if c["response_status"] == "invalid_answer"]
    assert len(invalid) == 24
    assert all(c["B_sign"] == 0 and c["B_net11_usd"] == -.000042 for c in invalid)
    assert report["forecast_metrics_same_valid_cohort"]["A"]["paired_valid_cases"] == 24
    assert not report["conclusion"]["coverage_sufficient"]
    assert not report["conclusion"]["cost_scenario_promising"]


@pytest.mark.parametrize("stage", ["training", "development"])
def test_invalid_early_stage_halts_before_advancement(tmp_path,data,stage):
    runner,meta=prepared(tmp_path,data); plan=data[2]; count=0
    async def fake(*args):
        nonlocal count
        case=plan[count]; count+=1
        result=response(case)
        if case["stage"]==stage: result["raw"]["answers"]={}
        return result
    run_mock(runner,meta,fake)
    view=runner.snapshot(meta["id"])
    assert view["status"]=="halted" and view["report"] is None
    assert view["progress"]["test"]["attempted"]==0
    if stage=="training": assert view["progress"]["development"]["attempted"]==0


@pytest.mark.parametrize("failure", ["usage", "model", "error_model", "http", "exception"])
def test_fatal_response_prevents_unsent_second_call_and_never_retries(tmp_path,data,failure):
    runner,meta=prepared(tmp_path,data); sent=[]
    async def fake(*args):
        sent.append(1)
        result=response(data[2][0])
        if failure=="usage": result["raw"].pop("usage")
        if failure=="model": result["raw"]["model"]="different-model"
        if failure=="error_model":
            result["raw"]["model"]="different-model"; result["http_status"]=500
        if failure=="http": result["http_status"]=429
        if failure=="exception": raise TimeoutError("must not expose mock-secret")
        return result
    run_mock(runner,meta,fake,pace=True)
    assert len(sent)==1
    assert runner.snapshot(meta["id"])["status"]=="halted"
    assert "mock-secret" not in canonical(runner.store.records(meta["id"]))
    with pytest.raises(ValueError, match="finalized"): runner.start(meta["id"])


def test_rate_spacing_counts_ledger_write_delay(tmp_path,data,monkeypatch):
    runner,meta=prepared(tmp_path,data); sent=[]
    original=runner.store.request
    def slow_first_write(sid,number,phase,payload):
        if number==1 and phase=="started": time.sleep(.12)
        original(sid,number,phase,payload)
    monkeypatch.setattr(runner.store,"request",slow_first_write)
    async def fake(*args):
        sent.append(time.monotonic())
        if len(sent)==2: runner.stop()
        return response(data[2][len(sent)-1])
    run_mock(runner,meta,fake,pace=True)
    assert len(sent)==2 and sent[1]-sent[0] >= .095


def test_budget_reserves_all_outstanding_calls_and_handles_underestimate(tmp_path,data):
    runner,meta=prepared(tmp_path,data,max_api_usd=.000001)
    async def forbidden(*args): raise AssertionError("No budget")
    run_mock(runner,meta,forbidden)
    assert runner.snapshot(meta["id"])["attempts"]==0
    runner,meta=prepared(tmp_path/"underestimate",data,max_api_usd=.003)
    sent=[]
    async def underestimated(*args):
        sent.append(1); result=response(data[2][0])
        result["raw"]["usage"]["input_tokens"]=60000  # .00252, leaving too little for second reserve.
        return result
    run_mock(runner,meta,underestimated,pace=True)
    assert len(sent)==1
    assert runner.snapshot(meta["id"])["status"]=="halted"


def test_rate_concurrency_stop_drain_resume_and_frozen_model_persistence(tmp_path,data):
    runner,meta=prepared(tmp_path,data); sid=meta["id"]
    plan=data[2]; sent=[]; inflight=0; maximum=0
    async def fake(*args):
        nonlocal inflight,maximum
        case=plan[len(sent)]; sent.append(time.monotonic()); inflight+=1; maximum=max(maximum,inflight)
        if len(sent)==2: runner.stop()
        await asyncio.sleep(.65)
        inflight-=1
        return response(case)
    run_mock(runner,meta,fake,pace=True)
    assert maximum==2 and inflight==0 and len(sent)==2
    assert sent[1]-sent[0] >= .095
    view=runner.snapshot(sid)
    assert view["status"]=="paused" and view["report"] is None
    assert view["progress"]["training"]["finished"]==2
    with zipfile.ZipFile(io.BytesIO(runner.store.export(sid))) as z:
        assert "report.json" not in z.namelist() and "results.csv" not in z.namelist()
    runner.stop_flag.clear()
    count=2
    async def until_test(*args):
        nonlocal count
        case=plan[count]; count+=1
        if case["stage"]=="test": runner.stop()
        return response(case)
    run_mock(runner,meta,until_test)
    frozen=runner.snapshot(sid)["frozen_models"]
    assert frozen is not None and runner.snapshot(sid)["report"] is None
    runner.stop_flag.clear()
    async def finish(*args):
        nonlocal count
        case=plan[count]; count+=1
        return response(case)
    run_mock(runner,meta,finish)
    assert runner.snapshot(sid)["status"]=="complete"
    assert runner.snapshot(sid)["frozen_models"]==frozen
    assert len(runner.store.records(sid,"started"))==len(plan)
    assert len(runner.store.records(sid,"finished"))==len(plan)


def test_ten_per_second_gate_and_token_reservations():
    gate=DispatchLimits(10,250000)
    dispatches=[]
    now=100.
    for n in range(21):
        now+=gate.delay(now,10000)
        dispatches.append(now)
        gate.dispatched(n,now,10000)
    assert np.diff(dispatches)==pytest.approx([.1]*20)
    assert dispatches[-1]-dispatches[0]==pytest.approx(2.)
    gate=DispatchLimits(10,250000)
    for n in range(8): gate.dispatched(n,100+n*.1,30000)
    assert gate.delay(100.8,30000)==pytest.approx(.2)  # 270k would breach the token window.
    gate.reconcile(0,{"input_tokens":5000,"output_tokens":0})
    assert gate.delay(100.8,30000)==0  # Known usage releases the surplus estimate.
    gate.reconcile(1,{"input_tokens":100000,"output_tokens":100})
    assert gate.delay(100.8,30000) > .2  # Underestimates also count; no overshoot dispatch.
    with pytest.raises(ValueError,match="token-per-second"): gate.delay(102,250001)


@pytest.mark.parametrize("settings", [{"requests_per_second":10.01},{"max_inflight":21},
    {"max_inflight":0},{"max_inflight":True},{"tokens_per_second":250001},{"tokens_per_second":0}])
def test_execution_settings_stay_within_new_limits(settings):
    with pytest.raises(ValueError): HybridConfig(**settings)


def test_pool_refills_while_slow_request_is_pending_and_drains_on_stop(tmp_path,data):
    runner,meta=prepared(tmp_path,data,max_inflight=3); plan=data[2]
    sent=[]; first_finished=False; inflight=0; maximum=0
    async def fake(*args):
        nonlocal first_finished,inflight,maximum
        case=plan[len(sent)]; sent.append((time.monotonic(),first_finished))
        inflight+=1; maximum=max(maximum,inflight)
        if len(sent)==6: runner.stop()
        await asyncio.sleep(.8 if case["number"]==1 else .13)
        if case["number"]==1: first_finished=True
        inflight-=1
        return response(case)
    run_mock(runner,meta,fake,pace=True)
    assert len(sent)==6 and maximum==3 and inflight==0
    assert sent[3][1] is False  # Fourth call starts before the first (slow) one finishes.
    assert all(b[0]-a[0]>=.095 for a,b in zip(sent,sent[1:]))
    assert runner.snapshot(meta["id"])["status"]=="paused"
    assert len(runner.store.records(meta["id"],"finished"))==6


def test_budget_includes_every_pending_request_before_each_dispatch(tmp_path,data):
    runner,meta=prepared(tmp_path,data,max_api_usd=.005,max_inflight=20)
    inputs=mocked_live_inputs(runner,meta["id"]); sent=[]
    async def fake(*args):
        case=inputs[2][len(sent)]; sent.append(case)
        await asyncio.sleep(.4)
        return response(case)
    run_mock(runner,meta,fake,pace=False)
    view=runner.snapshot(meta["id"])
    assert view["status"]=="halted"
    assert 2 < len(sent) < 20
    assert sum(c["reserve_usd"] for c in sent)<=.005
    events=runner.store.db.execute("SELECT payload FROM events WHERE study=? AND kind='budget_reservation'",(meta["id"],)).fetchall()
    assert all(json.loads(e[0])["estimated_commitment_usd"]<=.005 for e in events)
    assert max(json.loads(e[0])["outstanding_requests"] for e in events)==len(sent)
    assert len(runner.store.records(meta["id"],"finished"))==len(sent)


def test_unknown_cost_halts_and_drains_the_wider_pool(tmp_path,data):
    runner,meta=prepared(tmp_path,data,max_inflight=4); sent=[]
    async def fake(*args):
        case=data[2][len(sent)]; sent.append(case)
        await asyncio.sleep(.15)
        result=response(case)
        if case["number"]==1: result["raw"].pop("usage")
        return result
    run_mock(runner,meta,fake,pace=False)
    view=runner.snapshot(meta["id"])
    assert len(sent)==4 and view["status"]=="halted" and view["unknown_costs"]==1
    assert len(runner.store.records(meta["id"],"finished"))==4


def test_resume_cannot_reset_a_recent_rate_window(tmp_path,data):
    runner,meta=prepared(tmp_path,data)
    sent=[]
    async def fake(*args):
        case=data[2][len(sent)]; sent.append(time.monotonic())
        runner.stop()
        return response(case)
    run_mock(runner,meta,fake,pace=True)
    runner.stop_flag.clear()
    run_mock(runner,meta,fake,pace=True)
    assert len(sent)==2 and sent[1]-sent[0]>=1.


def test_restart_unknown_billing_halts_without_retry(tmp_path,data):
    runner,meta=prepared(tmp_path,data); sid=meta["id"]
    runner.store.event(sid,"running")
    runner.store.request(sid,1,"started",{"stage":"training"})
    restored=HybridRunner(runner.store.folder)
    assert restored.snapshot(sid)["status"]=="paused" and not restored.busy
    async def forbidden(*args): raise AssertionError("Never retry")
    run_mock(restored,meta,forbidden)
    view=restored.snapshot(sid)
    assert view["status"]=="halted" and view["attempts"]==view["unknown_costs"]==1


def test_scores_remain_sealed_if_crash_after_report_persistence(tmp_path,data):
    runner,meta=prepared(tmp_path,data); sid=meta["id"]
    runner.store.put_artifact(sid,"report",{"test_scores":"sealed"})
    folder=runner.store.folder_for(sid)
    (folder/"report.json").write_text('{"test_scores":"sealed"}')
    (folder/"results.csv").write_text("sealed")
    assert runner.snapshot(sid)["report"] is None
    with zipfile.ZipFile(io.BytesIO(runner.store.export(sid))) as z:
        assert "report.json" not in z.namelist() and "results.csv" not in z.namelist()


def test_shared_execution_lease_blocks_legacy_and_historical(tmp_path,data):
    from jevpaper.engine import Engine
    from jevpaper.historical_run import HistoricalRunner
    runner,meta=prepared(tmp_path,data)
    runner.lease.acquire()
    other=ExperimentLease(runner.store.folder.parent)
    with pytest.raises(ValueError,match="Another experiment"): other.acquire()
    old=HistoricalRunner(runner.store.folder.parent/"historical")
    with pytest.raises(ValueError,match="Another experiment"):
        asyncio.run(old.run("never-touched",client=object(),key="mock",pace=False))
    engine=Engine(replace(Config(),database=str(runner.store.folder.parent/"old.sqlite3")),autostart=False)
    engine.command("start",source="DEMO FIXTURE")
    asyncio.run(engine._dispatch(object()))
    assert engine.core is None and "Another experiment" in engine.problem
    engine.shutdown()
    runner.lease.release()
    other.acquire(); other.release()


def test_bootstrap_pairs_all_scheduled_cases_and_is_deterministic():
    values=[1.,-2.,3.,0.,-1.,2.]*24
    days=[f"2025-10-{i//24+1:02d}" for i in range(len(values))]
    a=block_difference(values,days)
    assert a==block_difference(values,days)
    assert a["scheduled_cases"]==144 and a["utc_days"]==6
    assert a["total_difference_usd"]==72
    assert a["interval_95"]==pytest.approx([.5,.5])
    assert block_difference([1,2],["same","same"])["interval_95"] is None


def test_actual_http_adapter_mock_transport_and_redacted_saved_response(tmp_path,data):
    runner,meta=prepared(tmp_path,data); count=0
    def handler(req):
        nonlocal count
        assert req.headers["authorization"]=="Bearer mock-secret"
        assert str(req.url)=="https://api.typesafe.ai/v1/systemone"
        payload=json.loads(req.content)
        assert payload==data[2][count]["request"]
        raw=fixture_response(data[2][count]); count+=1
        raw["echo"]="Bearer mock-secret"
        runner.stop()
        return httpx.Response(200,json=raw)
    async def go():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            await runner.run(meta["id"],caller=call_once,client=client,key="mock-secret",pace=False,
                             _inputs=mocked_live_inputs(runner,meta["id"]))
    asyncio.run(go())
    assert count==1 and runner.snapshot(meta["id"])["status"]=="paused"
    assert "mock-secret" not in canonical(runner.store.records(meta["id"]))


def test_dashboard_prepare_start_complete_seal_export_and_selector(tmp_path,data,monkeypatch):
    from jevpaper import hybrid_ui, historical_ui, engine as engine_module
    from test_gui import FakeEngine
    runner=HybridRunner(tmp_path/"data"/"hybrid")
    monkeypatch.setattr(hybrid_ui,"get_hybrid_runner",lambda:runner)
    monkeypatch.setattr(historical_ui,"get_historical_runner",lambda:SimpleNamespace(busy=False))
    monkeypatch.setattr(engine_module,"get_engine",lambda:FakeEngine())
    monkeypatch.setattr(runner,"prepare",lambda cfg,mode:runner.store.prepare(data[0],data[1],[],mode))
    app=AppTest.from_file(ROOT/"app.py",default_timeout=30)
    app.session_state["lab_protocol"]=hybrid_ui.TITLE
    app.run()
    assert not app.exception and not runner.store.studies()
    assert hybrid_ui.TITLE in app.selectbox(key="lab_protocol").options
    app.selectbox(key="hybrid_mode").set_value("DEMO FIXTURE").run()
    app.button(key="hybrid_prepare").click().run()
    assert not app.exception
    sid=runner.store.studies()[-1]["id"]
    assert runner.snapshot(sid)["attempts"]==0
    assert any("remain sealed" in block.value for block in app.info)
    app.button(key="hybrid_start").click().run()
    if runner.thread: runner.thread.join(timeout=15)
    app.run()
    assert not app.exception
    assert runner.snapshot(sid)["status"]=="complete"
    assert app.button(key="hybrid_start").disabled
    assert not runner.snapshot(sid)["report"]["conclusion"]["evidence_jev_adds_value"]
    app.button(key="hybrid_export").click().run()
    assert not app.exception
    assert any(x.label=="Download one-hour study ZIP" for x in app.get("download_button"))
    assert runner.snapshot(sid)["attempts"]==len(data[2])
