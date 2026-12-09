from __future__ import annotations
import io
import json
import sqlite3
import threading
import zipfile
import csv
from pathlib import Path
from .config import canonical, digest
from .security import Redactor


class Journal:
    def __init__(self, path, redactor=None):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self.redactor = redactor or Redactor()
        self.lock = threading.RLock()
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript('''
          CREATE TABLE IF NOT EXISTS sessions(
            id TEXT PRIMARY KEY, metadata TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS events(
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT NOT NULL UNIQUE, session_id TEXT NOT NULL,
            external INTEGER NOT NULL, kind TEXT NOT NULL,
            at REAL NOT NULL, wall REAL NOT NULL, payload TEXT NOT NULL);
          CREATE INDEX IF NOT EXISTS events_session ON events(session_id,seq);
          CREATE TRIGGER IF NOT EXISTS events_no_update BEFORE UPDATE ON events BEGIN
            SELECT RAISE(ABORT,'Journal is append-only'); END;
          CREATE TRIGGER IF NOT EXISTS events_no_delete BEFORE DELETE ON events BEGIN
            SELECT RAISE(ABORT,'Journal is append-only'); END;
          CREATE TRIGGER IF NOT EXISTS sessions_no_update BEFORE UPDATE ON sessions BEGIN
            SELECT RAISE(ABORT,'Experiments are immutable'); END;
          CREATE TRIGGER IF NOT EXISTS sessions_no_delete BEFORE DELETE ON sessions BEGIN
            SELECT RAISE(ABORT,'Experiments are immutable'); END;
        ''')
        self.db.commit()

    def create_session(self, metadata):
        with self.lock, self.db:
            self.db.execute("INSERT INTO sessions VALUES (?,?)", (metadata["id"], canonical(self.redactor.clean(metadata))))

    def append_input(self, core, event):
        with self.lock:
            if self.db.execute("SELECT 1 FROM events WHERE id=?", (event["id"],)).fetchone():
                return []
            event = self.redactor.clean(event)
            outputs = core.apply(event)
            with self.db:
                for external, row in [(1, event)] + [(0, o) for o in outputs]:
                    self.db.execute("INSERT OR IGNORE INTO events(id,session_id,external,kind,at,wall,payload) VALUES (?,?,?,?,?,?,?)",
                                    (row["id"], core.session_id, external, row["kind"], row["at"], row["wall"],
                                     canonical(self.redactor.clean(row.get("data", {})))))
            return outputs

    def sessions(self):
        with self.lock:
            return [json.loads(r[0]) for r in self.db.execute("SELECT metadata FROM sessions ORDER BY rowid")]

    def rows(self, session_id, external=None):
        query = "SELECT id,kind,at,wall,payload FROM events WHERE session_id=?"
        args = [session_id]
        if external is not None:
            query += " AND external=?"
            args.append(int(external))
        with self.lock:
            return [{"id": r[0], "kind": r[1], "at": r[2], "wall": r[3], "data": json.loads(r[4])}
                    for r in self.db.execute(query + " ORDER BY seq", args)]

    def export(self, session_id):
        # Export one committed prefix even while the engine keeps receiving data.
        with self.lock:
            metadata = next(x for x in self.sessions() if x["id"] == session_id)
            inputs = self.rows(session_id, True)
            derived = self.rows(session_id, False)
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("experiment.json", canonical(metadata))
            for rows, name in ((inputs, "recorded_inputs.jsonl"), (derived, "derived_ledger.jsonl")):
                z.writestr(name, "\n".join(canonical(row) for row in rows))
            implementation = Path(self.path).parent / "implementations" / (str(metadata.get("code_hash", "")) + ".zip")
            if implementation.is_file():
                z.writestr("implementation.zip", implementation.read_bytes())
            z.writestr("README.txt", "Local paper experiment. Inputs include original Jev response arrival times. No credentials. All API calls including exploratory questions allocated to Jev. DEMO FIXTURE is synthetic. Replay using python -m jevpaper.replay --archive this-file.zip.\n")
            if metadata.get("reducer_version") == 9:
                from .replay import replay
                from .diagnostic import specification
                core, _ = replay(metadata, inputs)
                data = core.export_data()
                z.writestr("diagnostic_report.json", canonical(data))
                z.writestr("protocol.json", canonical(specification()))
                z.writestr("summary.json", canonical({"protocol_id": core.cfg.protocol_id, "status": core.status,
                    "reason": core.reason, "scheduled": len(core.slots), "report": core.report()}))
                tables = {"paired_paper.csv": data["report"]["paired_paper_contrasts"],
                          "performance.csv": data["report"]["performance"],
                          "paper_tickets.csv": list(data["tickets"].values()),
                          "requests.csv": [{k: v for k, v in r.items() if k not in ("payload", "response")} for r in data["requests"].values()],
                          "scheduled_snapshots.csv": [{k: v for k, v in s.items() if k not in ("snapshot", "candidate")} for s in data["slots"]]}
                for filename, rows in tables.items():
                    out = io.StringIO(newline="")
                    if rows:
                        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                        writer.writeheader()
                        writer.writerows({k: canonical(v) if isinstance(v, (dict, list)) else v for k, v in r.items()} for r in rows)
                    z.writestr(filename, out.getvalue())
            elif metadata.get("reducer_version", 1) >= 5:
                from .replay import replay
                core, _ = replay(metadata, inputs)
                view = core.view()
                from .run_health import assess_run
                summary = {k: view[k] for k in ("protocol_id", "status", "completion", "finish_reason", "now", "api_cost", "requests", "portfolios", "variants")}
                summary["result_assessment"] = assess_run(view)
                z.writestr("summary.json", canonical(summary))
                tables = {"comparison.csv": [{"account": name, **p["metrics"]} for name, p in view["portfolios"].items()],
                          "opportunities.csv": view["opportunities"], "forecast_outcomes.csv": view["forecast_outcomes"]}
                if metadata.get("reducer_version") in (6, 7, 8):
                    tables["paired_exits.csv"] = view["paired_comparisons"]
                for filename, rows in tables.items():
                    out = io.StringIO(newline="")
                    if rows:
                        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
                        writer.writeheader()
                        writer.writerows(rows)
                    z.writestr(filename, out.getvalue())
        return buffer.getvalue()

    def close(self):
        with self.lock:
            self.db.close()
