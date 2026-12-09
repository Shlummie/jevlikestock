"""Explicit-start, single-attempt pipeline: training -> selection -> sealed evaluation."""
from __future__ import annotations

import asyncio
import copy
import math
import threading
import time
import httpx

from .config import ROOT, canonical, digest
from .execution_guard import ExperimentLease
from .hybrid_data import HybridConfig, MODEL, STAGES, fetch_dataset, fixture_response, validate_answer
from .hybrid_model import fit_candidates, select_models
from .hybrid_dispatch import DispatchLimits
from .hybrid_store import HybridStore, implementation
from .jev import call_once, usage_from
from .security import Redactor, read_key


def json_safe(value):
    if isinstance(value, dict): return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return "[NONFINITE]"
    return value


class HybridRunner:
    def __init__(self, folder=None):
        self.store = HybridStore(folder or ROOT / "data" / "hybrid")
        self.lease = ExperimentLease(self.store.folder.parent)
        self.thread = None
        self.stop_flag = threading.Event()
        self.lock = threading.RLock()
        self.executing = False
        self.active_id = None
        self.last_error = ""
        # Do not mark another process's active study as interrupted.
        try:
            self.lease.acquire()
        except ValueError:
            return
        try:
            for meta in self.store.studies():
                if self.store.state(meta["id"])["status"] == "running":
                    self.store.event(meta["id"], "paused", {"reason": "Application restarted; explicit Resume required"})
        finally:
            self.lease.release()

    @property
    def busy(self):
        return self.executing or bool(self.thread and self.thread.is_alive())

    def prepare(self, cfg=None, mode="LIVE"):
        if self.busy:
            raise ValueError("A one-hour study is running")
        cfg = cfg or HybridConfig(); cfg.validate_mode(mode)
        bars, manifest = fetch_dataset(cfg, self.store.folder / "archives")
        return self.store.prepare(cfg, bars, manifest, mode)

    def _inputs(self, sid):
        meta = self.store.metadata(sid); cfg = HybridConfig(**meta["config"])
        cfg.validate_mode(meta["mode"])
        if implementation()[1] != meta["code_hash"]:
            raise ValueError("Implementation changed since preparation; prepare a new study")
        plan, bars = self.store.read_frozen(sid, "plan"), self.store.read_frozen(sid, "candles")
        if any(digest(c["request"]) != c["request_hash"] for c in plan):
            raise ValueError("Frozen request changed")
        if meta["mode"] == "LIVE" and meta["conservative_api_estimate_usd"] > cfg.max_api_usd:
            raise ValueError("Full-run estimated reserve exceeds the configured cap; no calls sent")
        return meta, cfg, plan, bars

    def start(self, sid):
        with self.lock:
            if self.busy:
                raise ValueError("A one-hour study is already running")
            if self.store.state(sid)["status"] in ("complete", "halted"):
                raise ValueError("This study is finalized")
            self.lease.acquire()
            try:
                inputs = self._inputs(sid)
                if inputs[0]["mode"] == "LIVE" and not read_key():
                    raise ValueError("Set the local TypeSafe key before Start")
                self.stop_flag.clear(); self.active_id = sid
                self.store.event(sid, "running", {"reason": "Explicit Start/Resume; automatic freeze and test"})
                self.thread = threading.Thread(target=self._work, args=(sid, inputs), daemon=True, name="jev-hourly-runner")
                self.thread.start()
            except Exception:
                self.lease.release()
                raise

    def stop(self):
        self.stop_flag.set()

    def _work(self, sid, inputs):
        try:
            asyncio.run(self.run(sid, _inputs=inputs, pace=inputs[0]["mode"] == "LIVE"))
        except Exception as exc:
            self.last_error = "One-hour worker stopped: " + type(exc).__name__
            self.store.event(sid, "paused", {"reason": self.last_error + "; inspect saved evidence before Resume"})
        finally:
            self.lease.release()

    async def run(self, sid, *, caller=call_once, client=None, key=None, pace=True, _inputs=None):
        with self.lock:
            if self.executing:
                raise ValueError("Study loop already active")
            self.lease.acquire()
            self.executing = True; self.active_id = sid
        owns_client = False
        try:
            meta, cfg, plan, bars = _inputs or self._inputs(sid)
            if self.store.state(sid)["status"] in ("complete", "halted"):
                raise ValueError("Study is finalized; no reruns")
            self.store.event(sid, "running", {"reason": "Explicit execution of frozen pipeline"})
            all_records = self.store.records(sid)
            starts = {r["number"]: r for r in all_records if r["phase"] == "started"}
            responses = {r["number"]: r for r in all_records if r["phase"] == "finished"}
            for number in starts.keys() - responses.keys():
                record = {"stage": starts[number]["stage"], "status": "interrupted", "api_cost_usd": None if meta["mode"] == "LIVE" else 0.,
                          "answers": None, "reason": "Started request has no saved response; never retried"}
                self.store.request(sid, number, "finished", record); responses[number] = record
            if any(r.get("api_cost_usd") is None for r in responses.values()):
                self.store.event(sid, "halted", {"reason": "Unknown request expense after interruption; no further calls"})
                return
            known_cost = sum(r["api_cost_usd"] for r in responses.values())
            secret = (read_key() if key is None else key) if meta["mode"] == "LIVE" else ""
            if meta["mode"] == "LIVE" and not secret:
                raise ValueError("Missing local TypeSafe key")
            redactor = Redactor(secret)
            if client is None:
                client = httpx.AsyncClient(); owns_client = True
            if pace and starts:
                # Stop/Resume or a process restart must not reset a partly used
                # rate window. All previous calls are drained or reconciled above.
                await asyncio.sleep(1.)
            dispatch_lock = asyncio.Lock()
            limits = DispatchLimits(cfg.requests_per_second, cfg.tokens_per_second)
            fatal_signal = None
            pending_reservations = {}

            async def send(case):
                nonlocal fatal_signal, known_cost
                async with dispatch_lock:
                    while pace and not self.stop_flag.is_set() and not fatal_signal:
                        delay = limits.delay(time.monotonic(), case["reserve_tokens"])
                        if delay <= 0: break
                        # Recheck after responses release token reservations or Stop arrives.
                        await asyncio.sleep(min(delay, .05))
                    if self.stop_flag.is_set() or fatal_signal: return None
                    reserve = case["reserve_usd"] if meta["mode"] == "LIVE" else 0.
                    outstanding = sum(pending_reservations.values())
                    if known_cost + outstanding + reserve > cfg.max_api_usd:
                        fatal_signal = "Estimated cap would be exceeded including all in-flight reservations"
                        return None
                    pending_reservations[case["number"]] = reserve
                    self.store.event(sid, "budget_reservation", {"stage": case["stage"], "case_numbers": [case["number"]],
                        "known_api_cost_usd": known_cost, "reserved_usd": outstanding + reserve,
                        "outstanding_requests": len(pending_reservations), "estimated_commitment_usd": known_cost + outstanding + reserve})
                    begun = time.monotonic()
                    self.store.request(sid, case["number"], "started", {"stage": case["stage"],
                        "payload_hash": case["request_hash"], "wall": time.time(), "monotonic": begun,
                        "reserved_usd": reserve, "reserved_tokens": case["reserve_tokens"]})
                    starts[case["number"]] = {"stage": case["stage"]}
                    # Space actual provider dispatches after the durable ledger write.
                    # Variable disk latency must not shorten the request interval.
                    if pace: limits.dispatched(case["number"], time.monotonic(), case["reserve_tokens"])
                try:
                    if meta["mode"] == "DEMO FIXTURE":
                        raw = fixture_response(case)
                        result = {"http_status": 200, "raw": raw, "raw_text": canonical(raw), "error": None}
                    else:
                        result = await caller(client, secret, copy.deepcopy(case["request"]), cfg.timeout_s, redactor)
                except Exception as exc:
                    result = {"http_status": None, "raw": None, "raw_text": None, "error": "Caller exception: " + type(exc).__name__}
                raw = result.get("raw"); usage = usage_from(raw)
                cost = 0. if meta["mode"] == "DEMO FIXTURE" else (usage["input_tokens"] * cfg.input_usd_per_million / 1e6 if usage else None)
                record = {"stage": case["stage"], "status": "failed", "response": json_safe(redactor.clean(result)),
                          "response_wall": time.time(), "latency_s": time.monotonic() - begun,
                          "usage": usage, "api_cost_usd": cost, "answers": None,
                          "resolved_model": raw.get("model") if isinstance(raw, dict) else None}
                if record["resolved_model"] not in (None, MODEL) or (result.get("http_status") == 200 and record["resolved_model"] != MODEL):
                    record["status"] = "model_mismatch"
                elif result.get("http_status") == 200:
                    try:
                        record["answers"] = validate_answer(raw); record["status"] = "valid"
                    except (ValueError, KeyError, TypeError):
                        record["status"] = "invalid_answer"
                self.store.request(sid, case["number"], "finished", record)
                responses[case["number"]] = record
                limits.reconcile(case["number"], usage)
                pending_reservations.pop(case["number"], None)
                known_cost += cost or 0.
                if cost is None:
                    fatal_signal = "Unknown request expense; no further inference"
                elif record["status"] == "model_mismatch":
                    fatal_signal = "Resolved model differs from frozen model"
                elif result.get("http_status") in (401, 403, 429, 529):
                    fatal_signal = "Provider authorization/rate limit; attempts retained without retries"
                elif known_cost + sum(pending_reservations.values()) > cfg.max_api_usd:
                    fatal_signal = "Recorded usage plus outstanding reservations exceeds estimated cap; no further inference"
                return record

            for stage in STAGES:
                self.store.event(sid, "stage", {"stage": stage})
                todo = [c for c in plan if c["stage"] == stage and c["number"] not in starts]
                queue = iter(todo)

                async def worker():
                    nonlocal fatal_signal
                    try:
                        while not self.stop_flag.is_set() and not fatal_signal:
                            case = next(queue, None)
                            if case is None: return
                            await send(case)
                            await asyncio.sleep(0)
                    except Exception:
                        fatal_signal = "Worker failed; no further dispatch"
                        raise

                # Refill a slot as soon as its response finishes; a slow request
                # never blocks every other worker. Every stage fully drains before fitting.
                results = await asyncio.gather(*(worker() for _ in range(min(cfg.max_inflight, len(todo)))), return_exceptions=True)
                error = next((r for r in results if isinstance(r, BaseException)), None)
                if error is not None: raise error
                if fatal_signal:
                    self.store.event(sid, "halted", {"reason": fatal_signal}); return
                if any(c["number"] not in responses for c in plan if c["stage"] == stage):
                    self.store.event(sid, "paused", {"reason": "Stopped after in-flight calls; scores stay sealed"}); return
                try:
                    if stage == "training" and self.store.artifact(sid, "training_models") is None:
                        self.store.put_artifact(sid, "training_models", fit_candidates(plan, bars, responses))
                    if stage == "development" and self.store.artifact(sid, "frozen_models") is None:
                        selected = select_models(plan, bars, responses, self.store.artifact(sid, "training_models"))
                        self.store.put_artifact(sid, "frozen_models", selected)
                        self.store.event(sid, "models_frozen", {"hash": selected["hash"], "reason": "September selection complete; no October-November adjustment"})
                except ValueError as exc:
                    self.store.event(sid, "halted", {"reason": str(exc)}); return
                if self.stop_flag.is_set() and stage != "test":
                    self.store.event(sid, "paused", {"reason": "Stopped at stage boundary; explicit Resume required"}); return
            from .hybrid_stats import evaluate, results_csv
            report = self.store.artifact(sid, "report")
            if report is None:
                report = evaluate(plan, bars, responses, self.store.artifact(sid, "frozen_models"), meta)
                self.store.put_artifact(sid, "report", report)
            folder = self.store.folder_for(sid)
            (folder / "report.json").write_text(canonical(report), encoding="utf-8")
            (folder / "results.csv").write_text(results_csv(report), encoding="utf-8")
            self.store.event(sid, "complete", {"reason": "All stages finished; both held-out months unsealed together"})
        finally:
            if owns_client: await client.aclose()
            with self.lock:
                self.executing = False
                self.lease.release()

    def snapshot(self, sid):
        meta = self.store.metadata(sid); state = self.store.state(sid); progress = self.store.progress(sid)
        return {"metadata": meta, **state, "progress": progress,
                "busy": self.busy and self.active_id == sid,
                "attempts": sum(r["attempted"] for r in progress.values()),
                "api_cost_usd": sum(r["api_cost_usd"] for r in progress.values()),
                "unknown_costs": sum(r["unknown_costs"] for r in progress.values()),
                "frozen_models": self.store.artifact(sid, "frozen_models"),
                "report": self.store.artifact(sid, "report") if state["status"] == "complete" else None}
