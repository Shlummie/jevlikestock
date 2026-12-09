"""Separate append-only ledger and immutable artifacts for the one-hour protocol."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import gzip
import io
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid
import zipfile
import numpy as np

from .config import ROOT, canonical, digest
from .hybrid_data import PROTOCOL, STAGES, build_plan, specification


def implementation():
    names = [*sorted(p.name for p in (ROOT / "jevpaper").glob("hybrid_*.py")),
             "historical_data.py", "indicators.py", "diagnostic.py", "config.py", "security.py",
             "jev.py", "jev_v3.py", "execution_guard.py"]
    sources = {"jevpaper/" + name: (ROOT / "jevpaper" / name).read_text(encoding="utf-8") for name in names}
    sources["numpy_version"] = np.__version__
    return sources, digest(sources)


class HybridStore:
    def __init__(self, folder):
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.folder / "hybrid.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS studies(id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT NOT NULL,
                kind TEXT NOT NULL, wall REAL NOT NULL, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS requests(study TEXT NOT NULL, number INTEGER NOT NULL,
                phase TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(study,number,phase));
            CREATE TABLE IF NOT EXISTS artifacts(study TEXT NOT NULL, name TEXT NOT NULL,
                wall REAL NOT NULL, hash TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(study,name));
        ''')
        for table in ("studies", "events", "requests", "artifacts"):
            for op in ("UPDATE", "DELETE"):
                self.db.execute(f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'Immutable hybrid evidence'); END")
        self.db.commit()

    def folder_for(self, sid):
        uuid.UUID(sid)
        return self.folder / "studies" / sid

    def studies(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute("SELECT metadata FROM studies ORDER BY rowid")]

    def metadata(self, sid):
        with self.lock:
            row = self.db.execute("SELECT metadata FROM studies WHERE id=?", (sid,)).fetchone()
        if row is None:
            raise ValueError("Unknown one-hour study")
        return json.loads(row[0])

    def event(self, sid, kind, payload=None):
        with self.lock, self.db:
            self.db.execute("INSERT INTO events(study,kind,wall,payload) VALUES(?,?,?,?)", (sid, kind, time.time(), canonical(payload or {})))

    def state(self, sid):
        with self.lock:
            row = self.db.execute("SELECT kind,payload FROM events WHERE study=? AND kind IN ('prepared','running','paused','halted','complete') ORDER BY seq DESC LIMIT 1", (sid,)).fetchone()
            stage = self.db.execute("SELECT payload FROM events WHERE study=? AND kind='stage' ORDER BY seq DESC LIMIT 1", (sid,)).fetchone()
        return {"status": row[0] if row else "prepared", **(json.loads(row[1]) if row else {}),
                "stage": json.loads(stage[0])["stage"] if stage else "prepared"}

    def request(self, sid, number, phase, payload):
        if phase not in ("started", "finished"):
            raise ValueError("Unknown request phase")
        with self.lock, self.db:
            if phase == "started":
                first_test = self.metadata(sid)["first_test_number"]
                if number >= first_test and not self.db.execute("SELECT 1 FROM artifacts WHERE study=? AND name='frozen_models'", (sid,)).fetchone():
                    raise ValueError("Models must be frozen before any test request")
            self.db.execute("INSERT INTO requests VALUES(?,?,?,?)", (sid, number, phase, canonical(payload)))

    def records(self, sid, phase=None):
        with self.lock:
            rows = self.db.execute("SELECT number,phase,payload FROM requests WHERE study=?" + (" AND phase=?" if phase else "") + " ORDER BY number,phase",
                                   (sid, phase) if phase else (sid,)).fetchall()
        return [{"number": n, "phase": p, **json.loads(payload)} for n, p, payload in rows]

    def put_artifact(self, sid, name, payload):
        if name not in ("training_models", "frozen_models", "report"):
            raise ValueError("Unknown artifact")
        with self.lock, self.db:
            if name in ("training_models", "frozen_models"):
                if self.db.execute("SELECT 1 FROM requests WHERE study=? AND number>=? AND phase='started' LIMIT 1",
                                   (sid, self.metadata(sid)["first_test_number"])).fetchone():
                    raise ValueError("Cannot fit or select after test dispatch")
            self.db.execute("INSERT INTO artifacts VALUES(?,?,?,?,?)", (sid, name, time.time(), digest(payload), canonical(payload)))

    def artifact(self, sid, name):
        with self.lock:
            row = self.db.execute("SELECT hash,payload FROM artifacts WHERE study=? AND name=?", (sid, name)).fetchone()
        if not row:
            return None
        data = json.loads(row[1])
        if digest(data) != row[0]:
            raise ValueError("Saved artifact hash mismatch")
        return data

    def prepare(self, cfg, rows, manifest, mode="LIVE"):
        cfg.validate_mode(mode)
        plan = build_plan(rows, cfg)
        counts = dict(Counter(c["stage"] for c in plan))
        if mode == "LIVE" and counts != {"training": 1482, "development": 719, "test": 1464}:
            raise ValueError("Production schedule mismatch")
        sources, code_hash = implementation()
        sid = str(uuid.uuid4()); folder = self.folder_for(sid); folder.mkdir(parents=True)
        meta = {"id": sid, "protocol": PROTOCOL, "mode": mode, "config": asdict(cfg),
                "specification": specification(), "stage_counts": counts, "max_requests": len(plan),
                "first_test_number": next(c["number"] for c in plan if c["stage"] == "test"),
                "plan_hash": digest(plan), "candles_hash": digest(rows), "code_hash": code_hash,
                "manifest": manifest, "prepared_wall": time.time(),
                "conservative_api_estimate_usd": sum(c["reserve_usd"] for c in plan),
                "minimum_dispatch_seconds": len(plan) / cfg.requests_per_second,
                "numpy_version": np.__version__}
        for name, obj in (("plan", plan), ("candles", rows)):
            (folder / (name + ".json.gz")).write_bytes(gzip.compress(canonical(obj).encode(), mtime=0))
        (folder / "metadata.json").write_text(canonical(meta), encoding="utf-8")
        with zipfile.ZipFile(folder / "implementation.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for name, contents in sources.items(): z.writestr(name, contents)
        with self.lock, self.db:
            self.db.execute("INSERT INTO studies VALUES(?,?)", (sid, canonical(meta)))
        self.event(sid, "prepared", {"reason": "Inputs verified and frozen; no inference until explicit Start"})
        return meta

    def read_frozen(self, sid, name):
        if name not in ("plan", "candles"):
            raise ValueError("Unknown frozen input")
        with gzip.open(self.folder_for(sid) / (name + ".json.gz"), "rt", encoding="utf-8") as f:
            data = json.load(f)
        if digest(data) != self.metadata(sid)[name + "_hash"]:
            raise ValueError("Frozen study inputs changed")
        return data

    def progress(self, sid):
        with self.lock:
            rows = self.db.execute("SELECT phase,json_extract(payload,'$.stage'),json_extract(payload,'$.status'),COUNT(*),SUM(json_extract(payload,'$.api_cost_usd')) FROM requests WHERE study=? GROUP BY 1,2,3", (sid,)).fetchall()
        result = {stage: {"attempted": 0, "finished": 0, "valid": 0, "api_cost_usd": 0., "unknown_costs": 0} for stage in STAGES}
        for phase, stage, status, count, cost in rows:
            if stage not in result:
                continue
            r = result[stage]
            if phase == "started": r["attempted"] += count
            else:
                r["finished"] += count; r["valid"] += count if status == "valid" else 0
                r["api_cost_usd"] += cost or 0
        with self.lock:
            for stage, count in self.db.execute("SELECT json_extract(payload,'$.stage'),COUNT(*) FROM requests WHERE study=? AND phase='finished' AND json_extract(payload,'$.api_cost_usd') IS NULL GROUP BY 1", (sid,)):
                result[stage]["unknown_costs"] = count
        return result

    def export(self, sid):
        buffer = io.BytesIO()
        with self.lock, zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            complete = self.state(sid)["status"] == "complete"
            for p in self.folder_for(sid).iterdir():
                if p.name in ("training_models.json", "frozen_models.json", "report.json"): continue
                if p.name == "results.csv" and not complete: continue
                if p.is_file(): z.write(p, p.name)
            z.writestr("requests.jsonl", "\n".join(canonical(r) for r in self.records(sid)))
            events = [{"seq": r[0], "kind": r[1], "wall": r[2], "payload": json.loads(r[3])}
                      for r in self.db.execute("SELECT seq,kind,wall,payload FROM events WHERE study=? ORDER BY seq", (sid,))]
            z.writestr("events.json", canonical(events))
            for name in ("training_models", "frozen_models", "report"):
                # A crash between report persistence and completion must not reveal scores.
                if name == "report" and not complete: continue
                data = self.artifact(sid, name)
                if data is not None: z.writestr(name + ".json", canonical(data))
        return buffer.getvalue()
