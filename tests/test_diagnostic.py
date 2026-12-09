"""Protocol-level checks using synthetic public frames and local mocked responses."""
import asyncio
import copy
import io
import json
import math
import zipfile
from dataclasses import replace
import pytest
from jevpaper.config import digest, ROOT
from jevpaper.diagnostic import DiagnosticConfig, PROTOCOL, MODEL, BUCKETS, questions, bucket, endpoint_return, pair_payloads
from jevpaper.diagnostic_core import DiagnosticCore
from jevpaper.diagnostic_market import Candles, DiagnosticMarket, envelope, depth
from jevpaper.diagnostic_stats import proper_scores, fit_prior_baseline, blocks
from jevpaper.candle_rules import candle_fixture
from jevpaper.journal import Journal
from jevpaper.replay import verify_session, replay

BASE = 1800000000.0  # Explicit synthetic fixture, never a live request input.


def book(wall, mid=65000, n=5, size=1):
    return {"channel": "l2Book", "data": {"coin": "BTC", "time": round(wall * 1000),
        "levels": [[{"px": str(mid - 1 - i), "sz": str(size), "n": 1} for i in range(n)],
                   [{"px": str(mid + 1 + i), "sz": str(size), "n": 1} for i in range(n)]]}}


def response(direction="UP", model=MODEL):
    return {"model": model, "answers": {
        "direction_300s": {"type": "choice", "choice": direction, "probabilities": {"UP": .7 if direction == "UP" else .3, "DOWN": .7 if direction == "DOWN" else .3}, "confidence": .4},
        "return_bucket_300s": {"type": "choice", "choice": "SIDEWAYS", "probabilities": {k: .4 if k == "SIDEWAYS" else .1 for k in BUCKETS}, "confidence": .3}},
        "usage": {"input_tokens": 1000, "output_tokens": 0}}


def metadata(core):
    return {"id": core.session_id, "created_wall": BASE, "mode": core.mode, "source": core.source,
        "reducer_version": 9, "protocol_id": PROTOCOL, "config": core.cfg.public(),
        "config_hash": core.config_identity, "questions": questions(), "prompt_hash": core.prompt_identity,
        "baseline": core.baseline}


class Run:
    def __init__(self, target=1, journal=None, base=BASE, sid="mock-diagnostic"):
        self.core = DiagnosticCore(DiagnosticConfig(sample_target=target, request_cap=2 * target), sid, source="DEMO FIXTURE")
        self.journal, self.base, self.count = journal, base, 0
        if journal:
            journal.create_session(metadata(self.core))
        self.send(0, "command", {"command": "start"})

    def send(self, at, kind, data=None):
        self.count += 1
        event = {"id": f"{self.core.session_id}:input:{self.count}", "at": at, "wall": self.base + at,
                 "kind": kind, "data": data or {}}
        return self.journal.append_input(self.core, event) if self.journal else self.core.apply(event)

    def feed(self, at, mid=65000, n=5, size=1, feed="fast", epoch="fixture-epoch"):
        msg = book(self.base + at, mid, n, size)
        return self.send(at, "diagnostic_feed", envelope(msg, json.dumps(msg), at, self.base + at, 9000 + at, epoch, feed))

    def candles(self, at):
        rows = candle_fixture(self.base + at)
        return self.send(at, "diagnostic_feed", envelope({"channel": "candle", "data": rows}, json.dumps(rows), at, self.base + at, 9000 + at, "fixture-epoch", "candles_http"))

    def warm(self):
        self.candles(0)
        msg = {"channel": "trades", "data": []}
        self.send(0, "diagnostic_feed", envelope(msg, "[]", 0, self.base, 9000, "fixture-epoch", "fast"))
        for step in range(121):
            self.feed(step / 2)
        assert len(self.core.slots) == 1 and self.core.slots[0]["snapshot"]
        return self

    def dispatch(self, at=60.01):
        for i, req in enumerate(self.core.pending_dispatch()):
            self.send(at + i * .001, "diagnostic_request_start", {"request_id": req["id"], "payload_hash": req["payload_hash"], "dispatch_mono": 9000 + at + i * .001})
        return self

    def answer(self, arm, at, raw=None, status=200):
        req = next(r for r in reversed(list(self.core.requests.values())) if r["arm"] == arm)
        self.send(at, "diagnostic_response", {"request_id": req["id"], "raw": response() if raw is None else raw,
            "http_status": status, "response_at": at, "response_wall": self.base + at, "response_mono": 9000 + at})
        return self


@pytest.mark.parametrize("r,label", [(-30.00001, "DOWN_LARGE"), (-30, "DOWN_MEDIUM"), (-15, "DOWN_SMALL"),
    (-5, "SIDEWAYS"), (0, "SIDEWAYS"), (5, "SIDEWAYS"), (5.00001, "UP_SMALL"), (15, "UP_SMALL"),
    (15.00001, "UP_MEDIUM"), (30, "UP_MEDIUM"), (30.00001, "UP_LARGE")])
def test_bins_exact_boundaries(r, label):
    assert bucket(r) == label


def test_bins_exhaustive_mutually_exclusive_units_and_proper_scores():
    predicates = [lambda r: r < -30, lambda r: -30 <= r < -15, lambda r: -15 <= r < -5,
        lambda r: -5 <= r <= 5, lambda r: 5 < r <= 15, lambda r: 15 < r <= 30, lambda r: r > 30]
    for i in range(-100000, 100001, 7):
        r = i / 100
        assert sum(f(r) for f in predicates) == 1
        assert predicates[BUCKETS.index(bucket(r))](r)
    assert endpoint_return(10000, 10001) == pytest.approx(1)
    assert endpoint_return(10000, 10050) == pytest.approx(50)
    for v in (math.nan, math.inf, -math.inf, None, True):
        with pytest.raises(ValueError):
            bucket(v)
    perfect = {k: float(k == "UP_LARGE") for k in BUCKETS}
    assert proper_scores(perfect, "UP_LARGE") == {"brier": 0, "log_loss": 0}
    wrong = proper_scores(perfect, "DOWN_LARGE")
    assert wrong["brier"] == 2 and math.isfinite(wrong["log_loss"])


def test_frozen_protocol_questions_and_request_pair():
    run = Run().warm()
    s = run.core.slots[0]
    a, b = (json.loads(run.core.requests[s["requests"][arm]]["payload"]["state"]) for arm in ("A", "B"))
    assert {k: v for k, v in b.items() if k != "candles_1m"} == a
    assert b["candles_1m"]["count"] == 250 and len(b["candles_1m"]["rows"]) == 250
    assert a["forecast_deadlines_unix_ms"] == {"300": a["snapshot_unix_ms"] + 300000}
    assert "book_history" not in a and "trade_flow" not in a and "perpetual_context" not in a
    assert not {"pnl", "paper_pnl", "account", "memory", "previous_outputs", "recent_api_latency_s"} & set(a)
    assert questions()["direction_300s"]["instructions"] == "Using only this received BTC snapshot, which direction is more likely for the midpoint over the next 300 seconds, from mid_usd at snapshot_unix_ms to forecast_deadlines_unix_ms.300? Use the trailing returns, book, volume, volatility and technical indicators. This is a directional forecast before costs; retain uncertainty in the probabilities."
    frozen = copy.deepcopy(a)
    run.feed(60.1, 67000)
    run.candles(60.1)
    assert json.loads(run.core.requests[s["requests"]["A"]]["payload"]["state"]) == frozen
    for field, value in (("model", "jev-latest"), ("cadence_s", 299), ("target_notional_usd", 10000), ("endpoint_max_age_s", 2)):
        with pytest.raises(ValueError):
            replace(run.core.cfg, **{field: value})
    assert DiagnosticConfig().sample_target == 500 and DiagnosticConfig().request_cap == 1000


def test_closed_candles_received_provenance_and_future_revision_cannot_backfill():
    cfg = DiagnosticConfig()
    store = Candles(cfg)
    rows = candle_fixture(BASE)
    receipt = {"id": "bootstrap", "at": 0, "wall": BASE, "mono": 9000, "epoch": "e1", "seq": 1}
    assert store.ingest(rows, receipt)
    indicators, history, evidence = store.snapshot(0, BASE, 1)
    assert history["count"] == 250 and history["rows"][0][0] < history["rows"][-1][0]
    assert len(evidence["rows"]) == 250 and all(r[0] == "bootstrap" for r in evidence["rows"])
    unfinished = {**rows[-1], "t": int(BASE * 1000), "T": int(BASE * 1000 + 59999)}
    store.ingest([unfinished], {**receipt, "id": "open", "at": 10, "wall": BASE + 10, "seq": 2})
    assert store.snapshot(60, BASE + 60, 2)[1]["rows"] == history["rows"]
    corrected = copy.deepcopy(rows[-1]); corrected["v"] = 999
    store.ingest([corrected], {**receipt, "id": "late", "at": 20, "wall": BASE + 20, "seq": 3})
    assert store.snapshot(15, BASE + 15, 3)[1]["rows"] == history["rows"]
    assert store.snapshot(20, BASE + 20, 2)[1]["rows"] == history["rows"]
    assert store.snapshot(20, BASE + 20, 3)[1]["rows"][-1][6] == 999
    assert store.snapshot(76, BASE + 76, 4)[1] is None


@pytest.mark.parametrize("field,bad", [("v", None), ("v", -1), ("n", -1), ("h", 0), ("c", "NaN")])
def test_malformed_closed_candle_makes_window_missing(field, bad):
    s = Candles(DiagnosticConfig())
    rows = candle_fixture(BASE)
    rows[-1][field] = bad
    assert s.ingest(rows, {"id": "bad", "at": 0, "wall": BASE, "mono": 9000, "epoch": "x", "seq": 1})
    assert s.snapshot(0, BASE, 1)[1] is None


def test_zero_candle_volume_is_observed_zero_not_missing():
    s = Candles(DiagnosticConfig())
    rows = candle_fixture(BASE)
    rows[-1].update(v=0, n=0)
    s.ingest(rows, {"id": "zero", "at": 0, "wall": BASE, "mono": 9000, "epoch": "x", "seq": 1})
    assert s.snapshot(0, BASE, 1)[1]["rows"][-1][-2:] == [0, 0]


def ingest(market, at, channel, data, seq, epoch="e1", feed="fast"):
    msg = {"channel": channel, "data": data}
    return market.ingest(envelope(msg, json.dumps(msg), at, BASE + at, 9000 + at, epoch, feed), seq, f"frame-{seq}")


def trade(at, tid=1, px=100, sz=2, side="B"):
    return {"coin": "BTC", "time": round((BASE + at) * 1000), "tid": tid, "px": str(px), "sz": str(sz), "side": side}


def test_trade_identity_dedup_bootstrap_reconnect_and_unverified_side():
    m = DiagnosticMarket(DiagnosticConfig())
    ingest(m, 0, "l2Book", book(BASE)["data"], 1)
    ingest(m, 0, "trades", [trade(0, 1)], 2)
    assert m.bootstrap_trades == 1 and not m.trades
    ingest(m, .1, "trades", [trade(.1, 2), trade(.1, 3), trade(.1, 2)], 3)
    assert len(m.trades) == 2 and m.duplicates == 1  # Same price/size, distinct tid retained.
    for i in range(1, 32):
        ingest(m, i, "l2Book", book(BASE + i)["data"], i + 3)
    flow = m.flow(300, 31, BASE + 31, 100)
    assert flow["status"] == "incomplete_coverage" and flow["notional_usd"] is None
    flow = m.flow(30, 31, BASE + 31, 100)
    assert flow["no_trades_observed"] and flow["trade_count"] == 0 and flow["vwap_usd"] is None
    assert flow["signed_imbalance"] is None and flow["taker_buy_notional_usd"] is None
    ingest(m, 31, "trades", [trade(31, 4), trade(31, 5, side="A")], 101)
    f = m.flow(30, 31, BASE + 31, 101)
    assert f["notional_usd"] == 400 and f["trade_count"] == 2 and f["vwap_usd"] == 100
    assert set(f["raw_side_codes"]) == {"A", "B"} and f["signed_imbalance"] is None
    m.gap()
    assert m.flow(30, 31, BASE + 31, 101)["notional_usd"] is None
    ingest(m, 32, "l2Book", book(BASE + 32)["data"], 102, epoch="e2")
    ingest(m, 32, "trades", [trade(31, 4), trade(32, 6)], 103, epoch="e2")
    assert not any(t["dedupe_key"].endswith(":6") for t in m.trades)
    assert m.flow(30, 32, BASE + 32, 103)["notional_usd"] is None


def test_fixed_depth_time_weighting_and_insufficient_20_levels():
    m = DiagnosticMarket(DiagnosticConfig())
    for at in range(61):
        data = book(BASE + at, n=20)["data"]
        if at >= 30:
            for level in data["levels"][0]:
                level["sz"] = "2"
        ingest(m, at, "l2Book", data, at + 1, feed="depth20")
    summary = m.history_summary("depth20", 20, 60, 60, BASE + 60, 100)
    first, last = depth(m.books["depth20"][0], 20), depth(m.books["depth20"][-1], 20)
    assert summary["coverage"] == 1
    assert summary["time_weighted_mean_imbalance"] == pytest.approx((first["imbalance"] + last["imbalance"]) / 2)
    assert summary["imbalance_change"] == pytest.approx(last["imbalance"] - first["imbalance"])
    ingest(m, 61, "l2Book", book(BASE + 61, n=5)["data"], 101, feed="depth20")
    assert m.extras(61, BASE + 61, 101)["book_history"]["depth20"]["current"]["status"] == "insufficient_levels"
    thin = DiagnosticMarket(DiagnosticConfig())
    ingest(thin, 0, "l2Book", book(BASE, n=20, size=.0000001)["data"], 1, feed="depth20")
    assert thin.extras(0, BASE, 1)["book_history"]["depth20"]["hypothetical_1000_usd"]["BUY"]["status"] == "insufficient_depth"
    assert m.history_summary("depth20", 20, 60, 120, BASE + 120, 101)["time_weighted_mean_imbalance"] is None


def test_perp_history_requires_real_continuous_coverage_and_basis_units():
    m = DiagnosticMarket(DiagnosticConfig())
    for at in range(0, 901, 30):
        ctx = {"openInterest": str(100 + at / 90), "funding": ".00001", "markPx": "100.1", "oraclePx": "100"}
        ingest(m, at, "activeAssetCtx", {"coin": "BTC", "ctx": ctx}, at + 1)
        c = m.context(at, BASE + at, at + 1)
        if at < 300:
            assert c["open_interest_change_300s_pct"] is None
        if at < 900:
            assert c["open_interest_change_900s_pct"] is None
    assert c["open_interest_change_900s_pct"] == pytest.approx(10)
    assert c["mark_oracle_basis_bps"] == pytest.approx(10)
    assert m.context(961, BASE + 961, 1000)["open_interest_btc"] is None


def test_future_receipts_rejected_and_snapshot_midpoint_never_used_as_fill():
    r = Run().warm().dispatch()
    bad = envelope(book(BASE + 65), "future", 65, BASE + 65, 9065, "e", "fast")
    r.send(60.1, "diagnostic_feed", bad)
    assert r.core.market.invalid == 1
    r.answer("A", 60.4).answer("B", 61.2)
    assert not r.core.fills
    r.feed(61.3, 66000)
    ops_a = r.core.tickets[f"{r.core.slots[0]['id']}:operational:A"]
    assert ops_a["entry"]["price"] > 66000 and ops_a["entry"]["price"] != 65000
    assert all(t["entry"] is None for t in r.core.tickets.values() if t["timing"] == "common")
    r.feed(61.5, 66100)
    common = [t for t in r.core.tickets.values() if t["timing"] == "common" and t["entry"]]
    assert {t["entry"]["quote"]["id"] for t in common} == {common[0]["entry"]["quote"]["id"]}
    assert all(t["entry"]["filled_at"] >= 61.45 for t in common)


def test_late_answer_kept_for_forecast_but_not_paper_entry_or_common_pair():
    r = Run().warm().dispatch().answer("A", 60.4).answer("B", 63.001)
    b = r.core.requests[r.core.slots[0]["requests"]["B"]]
    assert b["answers"] and not b["eligible"]
    r.feed(359.5, 65010)
    r.send(360, "tick")
    report = r.core.report()
    assert report["range_scores"]["B"]["known_scored"] == 1
    assert report["paired_response_failures"] == 1
    assert all(t["status"] == "ineligible" for t in r.core.tickets.values() if t["timing"] == "common")


@pytest.mark.parametrize("age,known", [(1, True), (1.00001, False), (5, False)])
def test_endpoint_receipt_age_exact_gate_and_separate_post_deadline_sensitivity(age, known):
    r = Run().warm().dispatch().answer("A", 60.4).answer("B", 60.5)
    r.feed(360 - age, 65010)
    r.send(360, "tick")
    s = r.core.slots[0]
    assert (s["primary"]["status"] == "known") == known
    primary = copy.deepcopy(s["primary"])
    r.feed(360.4, 64000)
    assert s["primary"] == primary
    assert s["sensitivity"]["end_mid_usd"] == 64000 and s["sensitivity"]["delay_after_deadline_s"] == pytest.approx(.4)


def test_original_deadline_exits_delayed_losses_and_no_double_counted_costs():
    r = Run().warm().dispatch().answer("A", 60.4).answer("B", 61.2, response("DOWN"))
    r.feed(61.5, 65000)
    r.feed(359.8, 65050)
    r.send(360, "tick")
    assert all(t["exit"] is None for t in r.core.tickets.values())
    r.feed(360.2, 64000)
    assert all(t["exit"] is None for t in r.core.tickets.values())
    r.feed(360.5, 64000)
    t = r.core.tickets[f"{r.core.slots[0]['id']}:common:A"]
    assert t["exit"]["order_arrival_at"] == 360.25 and t["exit"]["filled_at"] == 360.5
    assert t["net_paper_usd"] < 0 < r.core.slots[0]["primary"]["return_bps"]
    assert t["net_paper_usd"] == pytest.approx(t["gross_fill_pnl_usd"] - t["fees_usd"])
    assert t["slippage_attribution_usd"] > 0 and t["spread_depth_attribution_usd"] > 0
    cost = r.core.api_cost
    req = next(iter(r.core.requests.values()))
    r.send(361, "diagnostic_response", {"request_id": req["id"], "raw": response(), "http_status": 200})
    assert r.core.api_cost == cost == pytest.approx(2000 * r.core.cfg.input_usd_per_million / 1e6)
    perf = [x for x in r.core.report()["performance"] if x["system"] == "A"]
    assert all(p["api_cost_estimate_usd"] == pytest.approx(cost / 2) for p in perf)


def test_flat_counts_and_shadow_probabilities_have_no_effect_on_execution():
    r = Run().warm().dispatch().answer("A", 60.2).answer("B", 60.3)
    r.feed(60.6)
    r.feed(360)
    r.feed(360.5)
    report = r.core.report()
    assert report["exact_flat_endpoints"] == 1
    assert report["direction_all_available"]["A"]["nonflat_accuracy_denominator"] == 0
    assert report["direction_all_available"]["A"]["total_scheduled"] == 1
    assert r.core.slots[0]["primary"]["bucket"] == "SIDEWAYS"
    assert report["range_scores"]["A"]["known_scored"] == 1


def test_final_drain_stop_resume_fixed_target_and_missed_slots_are_not_replaced():
    r = Run(target=2).warm().dispatch().answer("A", 60.4).answer("B", 60.5)
    r.send(61, "command", {"command": "stop"})
    assert r.core.drain_until == 368 and r.core.status == "stopping" and not r.core.pending_dispatch()
    r.send(367.9, "tick")
    assert r.core.status == "stopping"
    r.send(368, "tick")
    assert r.core.status == "stopped" and len(r.core.slots) == 1
    r.send(400, "command", {"command": "start"})
    assert r.core.next_slot_at == 460
    r.send(464, "tick")
    assert len(r.core.slots) == 2 and r.core.slots[-1]["status"] == "invalid_snapshot"
    assert not r.core.pending_dispatch()
    r.send(768, "tick")
    assert r.core.status == "stopped"
    r.send(900, "command", {"command": "start"})
    assert r.core.status == "stopped" and len(r.core.slots) == 2


def test_model_mismatch_stops_comparison_and_retains_payload_response_usage():
    r = Run(target=5).warm().dispatch().answer("A", 60.4, response(model="jev-other"))
    assert r.core.fatal_reason and r.core.status == "stopping" and not r.core.pending_dispatch()
    r.answer("B", 60.5)
    assert r.core.api_cost > 0 and len(r.core.requests) == 2
    assert r.core.slots[0]["model_mismatch"]
    r.feed(360)
    assert r.core.report()["paired_forecast"]["paired_known"] == 0


def test_restart_requires_explicit_start_and_does_not_assume_missing_responses_free():
    r = Run(target=2).warm().dispatch()
    r.send(100, "command", {"command": "restart"})
    assert r.core.status == "stopped" and not r.core.pending_dispatch()
    assert r.core.unknown_usage_calls == 2
    r.send(1000, "tick")
    assert len(r.core.slots) == 1 and r.core.slots[0]["primary"]["status"] == "unknown"


@pytest.mark.parametrize("oracle_before_hour", [True, False])
def test_hourly_funding_uses_actual_rate_and_only_pre_hour_oracle(oracle_before_hour):
    r = Run(base=BASE + 3300).warm().dispatch().answer("A", 60.4).answer("B", 60.5)
    r.feed(60.8)
    at = 299.5 if oracle_before_hour else 300.1
    msg = {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {"funding": ".0002", "oraclePx": "65000", "markPx": "65001", "openInterest": "20"}}}
    r.send(at, "diagnostic_feed", envelope(msg, json.dumps(msg), at, r.base + at, 9000 + at, "e", "fast"))
    r.feed(360)
    r.feed(360.5)
    r.send(361, "diagnostic_funding_history", {"rates": [{"time": int((BASE + 3600) * 1000), "fundingRate": .00001}], "receipt_wall": r.base + 361})
    t = r.core.tickets[f"{r.core.slots[0]['id']}:operational:A"]
    if oracle_before_hour:
        assert t["funding_complete"] and t["funding_cost_usd"] == pytest.approx(t["quantity_btc"] * 65000 * .00001)
        assert t["net_paper_usd"] == pytest.approx(t["gross_fill_pnl_usd"] - t["fees_usd"] - t["funding_cost_usd"])
    else:
        assert not t["funding_complete"] and t["net_paper_usd"] is None


def test_new_protocol_roundtrip_exact_replay_and_export(tmp_path):
    j = Journal(tmp_path / "diagnostic.sqlite3")
    try:
        r = Run(journal=j).warm().dispatch().answer("A", 60.4).answer("B", 60.5)
        r.feed(60.8)
        r.feed(359.9, 65100)
        r.feed(360.5, 65080)
        r.send(368, "tick")
        core, result = verify_session(j, r.core.session_id)
        assert result["matches"] and result["api_calls_made"] == 0
        assert core.report() == r.core.report()
        with zipfile.ZipFile(io.BytesIO(j.export(core.session_id))) as z:
            assert {"protocol.json", "diagnostic_report.json", "paper_tickets.csv", "requests.csv", "scheduled_snapshots.csv"} <= set(z.namelist())
            report = json.loads(z.read("diagnostic_report.json"))
            assert len(report["slots"]) == 1 and len(report["requests"]) == 2
            assert report["slots"][0]["snapshot"]["evidence"]["candles"]["rows"][0][0]
    finally:
        j.close()


def test_prior_baseline_is_development_only_frozen_before_cutoff(tmp_path):
    j = Journal(tmp_path / "prior.sqlite3")
    class Recorder:
        def __init__(self, sid): self.session_id = sid
        def apply(self, event): return []
    try:
        for mode in ("development", "evaluation"):
            sid = mode
            j.create_session({"id": sid, "created_wall": BASE - 1, "mode": mode, "source": "LIVE", "reducer_version": 5})
            rec = Recorder(sid)
            j.append_input(rec, {"id": sid + ":request", "kind": "request_start", "at": 0, "wall": BASE,
                "data": {"id": sid + ":request", "t0": 0, "t0_wall": BASE, "snapshot": {"mid_usd": 65000}}})
            j.append_input(rec, {"id": sid + ":endpoint", "kind": "market", "at": 300, "wall": BASE + 300,
                "data": book(BASE + 300, 65100 if mode == "development" else 60000)})
        frozen = fit_prior_baseline(j, BASE + 400, DiagnosticConfig())
        assert frozen["count"] == 1 and frozen["observations"][0]["source_session"] == "development"
        assert sum(frozen["probabilities"].values()) == pytest.approx(1)
        assert fit_prior_baseline(j, BASE + 300, DiagnosticConfig())["count"] == 0
        core = DiagnosticCore(DiagnosticConfig(), "evaluation", baseline=frozen)
        frozen["probabilities"]["SIDEWAYS"] = 999
        assert core.baseline["probabilities"]["SIDEWAYS"] != 999
    finally:
        j.close()


def test_block_uncertainty_requires_enough_days_or_segments():
    slots = {str(i): {"t0_wall": BASE + i * 86400, "segment": i} for i in range(5)}
    short = blocks({"0": 1, "1": 2}, slots)
    assert all(b["status"] == "insufficient_coverage" and b["interval_95"] is None for b in short.values())
    full = blocks({str(i): float(i) for i in range(5)}, slots)
    assert all(b["status"] == "descriptive_block_interval" and b["interval_95"][0] <= 2 <= b["interval_95"][1] for b in full.values())
