"""Persistent accelerated test runner. Preparing or opening never calls Jev."""
from __future__ import annotations
import asyncio
import copy
import csv
import gzip
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid
import zipfile
import httpx
from .config import ROOT, canonical, digest
from .diagnostic import validate, BUCKETS
from .historical_data import HistoricalConfig, PROTOCOL, MODEL, fetch_dataset, fit_development, build_plan, specification
from .jev import call_once, usage_from
from .security import Redactor, read_key
from .execution_guard import ExperimentLease


def implementation():
    names = ["historical_data.py", "historical_run.py", "historical_stats.py", "historical_ui.py",
             "diagnostic.py", "jev.py", "indicators.py", "security.py", "config.py", "execution_guard.py"]
    sources = {n: (ROOT / "jevpaper" / n).read_text(encoding="utf-8") for n in names}
    return sources, digest(sources)


class HistoricalStore:
    def __init__(self, folder):
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.folder / "history.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT NOT NULL,
            kind TEXT NOT NULL, wall REAL NOT NULL, payload TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS requests(study TEXT NOT NULL, case_number INTEGER NOT NULL,
            arm TEXT NOT NULL, phase TEXT NOT NULL, payload TEXT NOT NULL,
            PRIMARY KEY(study,case_number,arm,phase));
          CREATE TRIGGER IF NOT EXISTS studies_no_update BEFORE UPDATE ON studies BEGIN SELECT RAISE(ABORT,'Immutable study'); END;
          CREATE TRIGGER IF NOT EXISTS studies_no_delete BEFORE DELETE ON studies BEGIN SELECT RAISE(ABORT,'Immutable study'); END;
          CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events BEGIN SELECT RAISE(ABORT,'Append-only history'); END;
          CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events BEGIN SELECT RAISE(ABORT,'Append-only history'); END;
          CREATE TRIGGER IF NOT EXISTS requests_no_update BEFORE UPDATE ON requests BEGIN SELECT RAISE(ABORT,'Append-only requests'); END;
          CREATE TRIGGER IF NOT EXISTS requests_no_delete BEFORE DELETE ON requests BEGIN SELECT RAISE(ABORT,'Append-only requests'); END;
        ''')
        self.db.commit()

    def event(self, sid, kind, data=None):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(study,kind,wall,payload) VALUES(?,?,?,?)", (sid, kind, time.time(), canonical(data or {})))

    def request(self, sid, number, arm, phase, data):
        with self.lock, self.db:
            self.db.execute("INSERT INTO requests VALUES(?,?,?,?,?)", (sid, number, arm, phase, canonical(data)))

    def records(self, sid):
        with self.lock:
            return [{"number": r[0], "arm": r[1], "phase": r[2], **json.loads(r[3])} for r in self.db.execute(
                "SELECT case_number,arm,phase,payload FROM requests WHERE study=? ORDER BY case_number,arm,phase", (sid,))]

    def studies(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute("SELECT metadata FROM studies ORDER BY rowid")]

    def metadata(self, sid):
        with self.lock:
            row = self.db.execute("SELECT metadata FROM studies WHERE id=?", (sid,)).fetchone()
        if row is None:
            raise ValueError("Unknown historical study")
        return json.loads(row[0])

    def state(self, sid):
        with self.lock:
            row = self.db.execute("SELECT kind,payload FROM events WHERE study=? AND kind IN ('prepared','running','paused','complete','halted') ORDER BY seq DESC LIMIT 1", (sid,)).fetchone()
        return {"status": row[0], **json.loads(row[1])} if row else {"status": "prepared"}

    def folder_for(self, sid):
        # Never turn arbitrary UI input into a path.
        uuid.UUID(sid)
        return self.folder / "studies" / sid

    def read_plan(self, sid):
        data = json.loads(gzip.decompress((self.folder_for(sid) / "plan.json.gz").read_bytes()))
        if digest(data) != self.metadata(sid)["plan_hash"]:
            raise ValueError("Frozen test plan changed")
        return data

    def read_bars(self, sid):
        bars = json.loads(gzip.decompress((self.folder_for(sid) / "candles.json.gz").read_bytes()))
        if digest(bars) != self.metadata(sid)["candles_hash"]:
            raise ValueError("Frozen historical candles changed")
        return bars

    def prepare(self, cfg, rows, manifest, mode="LIVE"):
        if mode not in ("LIVE", "DEMO FIXTURE"):
            raise ValueError("Unknown inference mode")
        frozen = fit_development(rows, cfg)
        plan = build_plan(rows, cfg, frozen)
        sources, code_hash = implementation()
        sid = str(uuid.uuid4()); folder = self.folder_for(sid); folder.mkdir(parents=True)
        # Cost upper-envelope from UTF-8 payload bytes + 10k tokens per request;
        # this is a planning estimate, not a provider billing guarantee.
        cost_reserve = sum((len(canonical(p).encode("utf-8")) + 10000) * cfg.input_usd_per_million / 1e6
                           for c in plan for p in c["requests"].values())
        meta = {"id": sid, "protocol": PROTOCOL, "prepared_wall": time.time(), "mode": mode,
                "config": vars(cfg), "specification": specification(), "manifest": manifest,
                "plan_hash": digest(plan), "candles_hash": digest(rows), "reference_hash": frozen["hash"],
                "reference_count": len(frozen["examples"]), "reference_base_probabilities": frozen["base_probabilities"],
                "code_hash": code_hash, "max_requests": sum(len(c["requests"]) for c in plan),
                "planned_slots": len(plan), "invalid_slots": sum(c["invalid_reason"] is not None for c in plan),
                "conservative_api_estimate_usd": cost_reserve,
                "minimum_dispatch_seconds": sum(len(c["requests"]) for c in plan) / cfg.requests_per_second}
        for name, obj in (("plan", plan), ("candles", rows), ("development", frozen)):
            (folder / f"{name}.json.gz").write_bytes(gzip.compress(canonical(obj).encode("utf-8"), mtime=0))
        (folder / "metadata.json").write_text(canonical(meta), encoding="utf-8")
        with zipfile.ZipFile(folder / "implementation.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name, source in sources.items():
                z.writestr("jevpaper/" + name, source)
        with self.lock, self.db:
            self.db.execute("INSERT INTO studies VALUES(?,?)", (sid, canonical(meta)))
        self.event(sid, "prepared", {"reason": "Frozen; no model calls until explicit Start"})
        return meta

    def export(self, sid):
        buffer = io.BytesIO()
        with self.lock:
            records = self.records(sid)
            events = [{"kind": r[0], "wall": r[1], "data": json.loads(r[2])} for r in self.db.execute(
                "SELECT kind,wall,payload FROM events WHERE study=? ORDER BY seq", (sid,))]
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(self.folder_for(sid).iterdir()):
                if p.is_file(): z.write(p, p.name)
            z.writestr("requests.jsonl", "\n".join(canonical(r) for r in records))
            z.writestr("events.jsonl", "\n".join(canonical(e) for e in events))
        return buffer.getvalue()


class HistoricalRunner:
    def __init__(self, folder=None):
        self.store = HistoricalStore(folder or ROOT / "data" / "historical")
        self.lease = ExperimentLease(self.store.folder.parent)
        self.executing = False
        self.thread = None
        self.stop_flag = threading.Event()
        self.active_id = None
        self.last_error = ""
        self.lock = threading.RLock()
        # A prior started request without a final response is not retried: billing
        # and response are unknown. Opening/restarting never sends requests.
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
        return self.executing or (self.thread is not None and self.thread.is_alive())

    def prepare(self, cfg, mode="LIVE"):
        if self.busy: raise ValueError("Pause the historical runner first")
        rows, manifest = fetch_dataset(cfg, self.store.folder / "archives")
        return self.store.prepare(cfg, rows, manifest, mode)

    def start(self, sid):
        with self.lock:
            if self.busy: raise ValueError("A historical study is already running")
            meta = self.store.metadata(sid)
            if self.store.state(sid)["status"] in ("complete", "halted"):
                raise ValueError("This frozen test is finalized; it cannot be rerun")
            if implementation()[1] != meta["code_hash"]:
                raise ValueError("Implementation changed since preparation; prepare a separately identified study")
            if meta["mode"] == "LIVE" and not read_key():
                raise ValueError("No local TypeSafe key configured")
            self.store.read_plan(sid); self.store.read_bars(sid)
            self.lease.acquire()
            try:
                self.stop_flag.clear(); self.active_id = sid; self.last_error = ""
                self.store.event(sid, "running", {"reason": "Explicit Start/Resume"})
                self.thread = threading.Thread(target=self._work, args=(sid,), daemon=True, name="historical-jev-runner")
                self.thread.start()
            except Exception:
                self.lease.release()
                raise

    def stop(self):
        self.stop_flag.set()

    def _work(self, sid):
        try:
            asyncio.run(self.run(sid))
        except Exception as exc:
            # No secret-containing exception/HTTP header strings in UI or archive.
            self.last_error = "Historical worker stopped: " + type(exc).__name__
            self.store.event(sid, "paused", {"reason": self.last_error})
        finally:
            self.lease.release()

    async def run(self, sid, *, caller=call_once, client=None, key=None, pace=True):
        with self.lock:
            if self.executing:
                raise ValueError("Historical loop already active")
            self.lease.acquire()
            self.executing = True
        try:
            await self._run_study(sid, caller=caller, client=client, key=key, pace=pace)
        finally:
            self.executing = False
            self.lease.release()

    async def _run_study(self, sid, *, caller=call_once, client=None, key=None, pace=True):
        meta = self.store.metadata(sid); cfg = HistoricalConfig(**meta["config"])
        plan = self.store.read_plan(sid)
        secret = read_key() if key is None else key
        redactor = Redactor(secret)
        records = self.store.records(sid)
        started = {(r["number"], r["arm"]) for r in records if r["phase"] == "started"}
        finished = {(r["number"], r["arm"]) for r in records if r["phase"] == "finished"}
        for n, arm in started - finished:
            self.store.request(sid, n, arm, "finished", {"status": "interrupted", "error": "Response/billing unknown after interruption", "api_cost_usd": None})
        records = self.store.records(sid)
        known_cost = sum(r.get("api_cost_usd") or 0 for r in records if r["phase"] == "finished")
        unknown_costs = sum(r.get("api_cost_usd") is None for r in records if r["phase"] == "finished")
        if unknown_costs and meta["mode"] == "LIVE":
            self.store.event(sid, "halted", {"reason": "Unknown request expense; budget cannot be guaranteed. Original records retained."})
            return
        owns_client = client is None
        if owns_client: client = httpx.AsyncClient()
        last_dispatch = 0.0
        fatal = None
        try:
            for case in plan:
                if self.stop_flag.is_set(): break
                todo = [a for a in ("A", "B") if a in case["requests"] and (case["number"], a) not in started]
                if not todo: continue
                reserve = sum((len(canonical(case["requests"][a]).encode("utf-8")) + 10000) * cfg.input_usd_per_million / 1e6 for a in todo)
                if meta["mode"] == "LIVE" and known_cost + reserve > cfg.max_api_usd:
                    fatal = "Estimated API cap would be exceeded; no further calls"
                    break

                async def request(arm, delay):
                    nonlocal last_dispatch
                    if pace and delay > 0: await asyncio.sleep(delay)
                    if self.stop_flag.is_set(): return None
                    payload = case["requests"][arm]
                    begun = time.monotonic(); wall = time.time(); last_dispatch = begun
                    self.store.request(sid, case["number"], arm, "started", {"payload_hash": digest(payload), "wall": wall, "monotonic": begun})
                    if meta["mode"] == "DEMO FIXTURE":
                        # Fixed probabilities independent of labels and future bars.
                        direction = "UP" if case["number"] % 2 else "DOWN"
                        probabilities = {b: 1 / 7 for b in BUCKETS}
                        raw = {"model": MODEL, "usage": {"input_tokens": 1000, "output_tokens": 0}, "answers": {
                            "direction_300s": {"type": "choice", "choice": direction, "confidence": .1, "probabilities": {"UP": .6 if direction == "UP" else .4, "DOWN": .6 if direction == "DOWN" else .4}},
                            "return_bucket_300s": {"type": "choice", "choice": "SIDEWAYS", "confidence": 0, "probabilities": probabilities}}}
                        result = {"http_status": 200, "raw": raw, "raw_text": canonical(raw), "error": None}
                    else:
                        result = await caller(client, secret, copy.deepcopy(payload), cfg.timeout_s, redactor)
                    elapsed = time.monotonic() - begun
                    raw = result.get("raw"); usage = usage_from(raw)
                    cost = 0.0 if meta["mode"] == "DEMO FIXTURE" else ((usage["input_tokens"] * cfg.input_usd_per_million + usage["output_tokens"] * cfg.output_usd_per_million) / 1e6 if usage else None)
                    record = {"status": "failed", "latency_s": elapsed, "response_wall": time.time(), "response": redactor.clean(result),
                              "usage": usage, "api_cost_usd": cost, "answers": None, "resolved_model": raw.get("model") if isinstance(raw, dict) else None}
                    if result.get("http_status") == 200:
                        if record["resolved_model"] != MODEL:
                            record["status"] = "model_mismatch"
                        else:
                            try:
                                record["answers"] = validate(raw); record["status"] = "valid"
                            except (ValueError, TypeError, KeyError):
                                record["status"] = "invalid_answer"
                    self.store.request(sid, case["number"], arm, "finished", record)
                    return record

                # Two concurrent arms, globally spaced at <=2 requests/sec.
                first_delay = max(0, last_dispatch + 1 / cfg.requests_per_second - time.monotonic()) if last_dispatch else 0
                results = await asyncio.gather(*(request(a, first_delay + i / cfg.requests_per_second) for i, a in enumerate(todo)))
                for record in results:
                    if record is None: continue
                    known_cost += record["api_cost_usd"] or 0
                    if record["status"] == "model_mismatch": fatal = "Resolved model mismatch; comparison stopped"
                    elif record["api_cost_usd"] is None and meta["mode"] == "LIVE": fatal = "Missing usage: request expense unknown; comparison stopped"
                    elif record.get("response", {}).get("http_status") in (401, 403, 429, 529):
                        fatal = "Provider authorization/rate limit; attempts retained without retries"
                if fatal: break
        finally:
            if owns_client: await client.aclose()
        if fatal:
            self.store.event(sid, "halted", {"reason": fatal})
            return
        completed = {(r["number"], r["arm"]) for r in self.store.records(sid) if r["phase"] == "finished"}
        expected = {(c["number"], a) for c in plan for a in c["requests"]}
        if expected <= completed:
            self.store.event(sid, "complete", {"reason": "All frozen cases attempted; held-out outcomes unsealed for scoring"})
            from .historical_stats import score
            report = score(self.store, sid)
            (self.store.folder_for(sid) / "report.json").write_text(canonical(report), encoding="utf-8")
            (self.store.folder_for(sid) / "results.csv").write_text(results_csv(report), encoding="utf-8")
        else:
            self.store.event(sid, "paused", {"reason": "Stopped after in-flight calls; outcomes remain sealed until the test completes"})

    def snapshot(self, sid):
        meta = self.store.metadata(sid); records = self.store.records(sid)
        starts = [r for r in records if r["phase"] == "started"]
        ends = [r for r in records if r["phase"] == "finished"]
        report = self.store.folder_for(sid) / "report.json"
        state = self.store.state(sid)
        return {"metadata": meta, **state, "busy": self.busy and self.active_id == sid,
                "attempts": len(starts), "responses": len(ends), "valid": sum(r["status"] == "valid" for r in ends),
                "finished_cases": len({r["number"] for r in ends if sum(t["number"] == r["number"] for t in ends) == 2}),
                "api_cost_usd": sum(r.get("api_cost_usd") or 0 for r in ends),
                "unknown_costs": sum(r.get("api_cost_usd") is None for r in ends),
                "models": sorted({r["resolved_model"] for r in ends if r.get("resolved_model")}),
                "latest": ends[-2:], "report": json.loads(report.read_text(encoding="utf-8")) if state["status"] == "complete" and report.exists() else None}


def results_csv(report):
    rows = report["cases"]
    if not rows: return ""
    out = io.StringIO(); writer = csv.DictWriter(out, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    return out.getvalue()
