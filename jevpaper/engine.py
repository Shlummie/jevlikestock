from __future__ import annotations
import asyncio
import atexit
import copy
import json
import math
import os
from pathlib import Path
import queue
import threading
import time
import uuid
import hashlib
import platform
import zipfile
import zlib
from importlib.metadata import version
import httpx
from websockets.asyncio.client import connect
from .config import Config, ROOT, code_hash, digest, load_config
from .core import Core
from .fixture import answer as fixture_answer, market_message, funding_fixture, candle_fixture
from .jev import call_once, payload, questions
from .journal import Journal
from .market import Market
from .indicators import Indicators
from .replay import replay
from .security import Redactor, read_key
from .experiment import configure as experiment_config, questions as experiment_questions, payload as experiment_payload, fixture_answer as experiment_answer, PROTOCOL
from .experiment_core import ExperimentCore
from .execution_guard import ExperimentLease
from . import rules
from . import jev_rules
from . import candle_rules
from .candle_rules_core import CandleRulesCore
from .candles import CandleIndicators
from .run_health import FeedClock
from .leverage import MarkFeed, fixture_meta
from . import diagnostic_runtime

WS_URL = "wss://api.hyperliquid.xyz/ws"
INFO_URL = "https://api.hyperliquid.xyz/info"
PUBLIC_TYPES = {"fundingHistory", "metaAndAssetCtxs", "userFillsByTime", "candleSnapshot"}


async def public_info(client, body, *, receipt=False):
    if body.get("type") not in PUBLIC_TYPES:
        raise ValueError("Only explicitly allowlisted public read-only info requests are available")
    response = await client.post(INFO_URL, json=body, timeout=10)
    received_mono, received_wall = time.monotonic(), time.time()
    response.raise_for_status()
    if receipt:
        return {"data": response.json(), "raw_text": response.text,
                "received_mono": received_mono, "received_wall": received_wall}
    return response.json()


class ProcessLock:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.file = open(path, "a+b")
        try:
            self.file.seek(0)
            if not self.file.read(1):
                self.file.write(b"0")
                self.file.flush()
            self.file.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self.file.close()
            raise RuntimeError("Another engine owns this ledger. Open its existing dashboard.") from None

    def close(self):
        if not self.file.closed:
            if os.name == "nt":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_UNLCK, 1)
            self.file.close()


class Engine:
    def __init__(self, config=None, autostart=True):
        self.cfg = config or load_config()
        self.lock_file = ProcessLock(ROOT / (self.cfg.database + ".lock"))
        self.key = read_key()
        self.redactor = Redactor(self.key)
        self.journal = Journal(ROOT / self.cfg.database, self.redactor)
        self.experiment_lease = ExperimentLease(Path(self.journal.path).parent)
        self.commands = queue.SimpleQueue()
        self.view_lock = threading.RLock()
        self.published = {}
        self.core = None
        self.preview = Market(self.cfg)
        self.preview_prices = []
        self.preview_indicators = Indicators(self.cfg)
        self.preview_marks = MarkFeed()
        self.feed_clock = FeedClock()
        self.margin_metadata_cache = None
        self.boot_mono = time.monotonic()
        self.session_mono = self.boot_mono
        self.offset = 0.0
        self.next_call = 0.0
        self.next_tick = 0.0
        self.next_fixture = 0.0
        self.inflight = None
        self.cooldown_until = 0.0
        self.halt = threading.Event()
        self.problem = ""
        self.worker_id = str(uuid.uuid4())
        self.runtime_sources = {p.name: p.read_bytes() for p in sorted((ROOT / "jevpaper").glob("*.py"))}
        fingerprint = hashlib.sha256()
        for name, source in self.runtime_sources.items():
            fingerprint.update(name.encode())
            fingerprint.update(source)
        self.runtime_code_hash = fingerprint.hexdigest()
        self.side_evidence = {}
        self.side_pending = set()
        self.side_attempts = 0
        self.archives = []
        self.recovered = False
        self.auto_exports = set()
        self._restore()
        self._publish()
        self.thread = threading.Thread(target=self._run, daemon=True, name="jev-paper-engine")
        if autostart:
            self.thread.start()
            atexit.register(self.shutdown)

    def _restore(self):
        sessions = self.journal.sessions()
        self.archives = sessions
        if not sessions:
            return
        meta = sessions[-1]
        self.core, generated = replay(meta, self.journal.rows(meta["id"], True))
        if self.core.reducer_version >= 5:
            self.cfg = self.core.cfg
        if digest(generated) != digest(self.journal.rows(meta["id"], False)):
            self.problem = "Ledger replay differs from recorded execution. New sessions blocked; inspect offline replay."
            self.recovered = True
            return
        self.offset = self.core.now + max(0, time.time() - self.core.wall) if self.core.wall else self.core.now
        self.session_mono = time.monotonic()
        # A normal closed session remains immutable when merely opening its dashboard.
        if self.core.status not in ("stopped",):
            self._event("command", {"command": "restart"})
        self.recovered = True

    def _stamp(self):
        return self.offset + time.monotonic() - self.session_mono, time.time()

    def _event(self, kind, data, at=None, wall=None, identity=None):
        if not self.core:
            return
        clock_at, clock_wall = self._stamp()
        event = {"id": identity or str(uuid.uuid4()), "kind": kind,
                 "at": max(self.core.now, clock_at if at is None else at),
                 "wall": clock_wall if wall is None else wall, "data": data}
        was_active = self.core.status in ("running", "stopping")
        self.journal.append_input(self.core, event)
        export_key = (self.core.session_id, self.core.seq) if self.core.reducer_version == 9 else self.core.session_id
        if (was_active and self.core.reducer_version >= 5 and self.core.status not in ("running", "stopping")
                and export_key not in self.auto_exports):
            output = Path(self.journal.path).parent / "exports"
            output.mkdir(exist_ok=True)
            prefix = "diagnostic" if self.core.reducer_version == 9 else "ten-minute"
            suffix = f"-{self.core.seq}" if self.core.reducer_version == 9 else ""
            (output / f"{prefix}-{self.core.session_id}{suffix}.zip").write_bytes(self.journal.export(self.core.session_id))
            self.auto_exports.add(export_key)

    def command(self, command, **data):
        self.commands.put({"command": command, **data})

    def snapshot(self):
        with self.view_lock:
            return copy.deepcopy(self.published)

    def _publish(self):
        if (not self.core or self.core.status not in ("running", "stopping")) and (not self.inflight or self.inflight.done()):
            self.experiment_lease.release()
        if (self.core and self.core.reducer_version == 9 and not self.halt.is_set()
                and self.published.get("status") == self.core.status and self.published.get("problem") == self.problem
                and time.monotonic() - getattr(self, "_last_diagnostic_publish", 0) < .5):
            return
        self._last_diagnostic_publish = time.monotonic()
        view = self.core.view() if self.core else {}
        preview_age = time.monotonic() - self.boot_mono - self.preview.book.at if self.preview.book else None
        view.update(worker_id=self.worker_id, key_configured=bool(self.key), problem=self.problem,
                    feed_clock=self.feed_clock.snapshot(time.monotonic() - self.boot_mono, self.cfg),
                    preview_prices=self.preview_prices[-900:], preview_age=preview_age,
                    preview_indicators=self.preview_indicators.snapshot(time.monotonic() - self.boot_mono, time.time()),
                    archives=self.archives, engine_alive=not self.halt.is_set(),
                    recovered=self.recovered)
        with self.view_lock:
            self.published = copy.deepcopy(view)

    def _start(self, mode, source, experiment="legacy"):
        if self.problem.startswith("Ledger replay"):
            return
        if self.core and self.core.status in ("running", "stopping"):
            return
        if code_hash() != self.runtime_code_hash:
            self.problem = "Application source files changed. Relaunch before starting a new experiment so its implementation is frozen accurately."
            return
        if self.core and any(p.position or p.pending for p in self.core.portfolios.values()):
            # Recovery always uses the original session's feed and frozen assumptions.
            self.cfg = self.core.cfg
            self.offset = self.core.now + max(0, time.time() - self.core.wall)
            self.session_mono = time.monotonic()
            self._event("gap", {"reason": "Recovery resets market history; old quotes cannot fill"})
            self._event("command", {"command": "recover"})
            return
        base_cfg = load_config()
        if experiment not in ("legacy", "confidence_leverage", "four_rules", "jev_rules"):
            raise ValueError("Unknown experiment")
        # A stale dashboard's old start command also starts the current protocol.
        model_rules = experiment in ("four_rules", "jev_rules")
        timed = experiment in ("confidence_leverage", "four_rules", "jev_rules")
        cfg = candle_rules.configure(base_cfg) if model_rules else experiment_config(base_cfg) if timed else base_cfg
        clock = self.feed_clock.snapshot(time.monotonic() - self.boot_mono, cfg)
        if source == "LIVE" and clock["blocks_start"]:
            self.problem = "Live start blocked: " + clock["message"]
            return
        if (ROOT / cfg.database).resolve() != Path(self.journal.path).resolve():
            self.problem = "The database path changed. Stop this launcher and relaunch to open the selected ledger."
            return
        self.key = read_key()
        self.redactor = Redactor(self.key)
        self.journal.redactor = self.redactor
        if source == "LIVE" and not self.key:
            self.problem = "Set TYPESAFE_API_KEY in the local .env, then press Start Session."
            return
        if mode not in ("development", "evaluation") or source not in ("LIVE", "DEMO FIXTURE"):
            raise ValueError("Invalid session mode")
        # An explicit new session carries balances from the most recent same-mode/feed session.
        balances, carry, carry_from = None, {}, None
        for prior in reversed(self.archives):
            compatible = prior.get("protocol_id") == cfg.protocol_id if timed else prior.get("reducer_version", 1) < 5
            if model_rules and prior.get("protocol_id") in (rules.PROTOCOL, jev_rules.PROTOCOL):
                compatible = True
            if prior["source"] == source and (timed or prior["mode"] == mode) and compatible:
                previous, _ = replay(prior, self.journal.rows(prior["id"], True))
                if any(p.position or p.pending for p in previous.portfolios.values()):
                    self.problem = "An earlier session retains exposure. Recover it before opening another account."
                    return
                balances = {}
                for n, p in previous.portfolios.items():
                    if model_rules and n not in {*jev_rules.variants(), "cash"}:
                        continue
                    share = previous.allocated_api_cost(n) if previous.reducer_version >= 2 else (previous.api_cost if n == "jev" else 0)
                    target = {"jev": "jev_30s", "momentum": "momentum_30s"}.get(n, n)
                    balances[target] = p.equity() - share
                    if timed:
                        carry[n] = {"peak": p.peak, "drawdown": p.drawdown, "origin": p.origin,
                                    "retired": p.retired, "retire_reason": p.retire_reason,
                                    "history_incomplete": p.history_incomplete or p.mark_path_incomplete or getattr(p, "book_path_incomplete", False)}
                if timed and (previous.unknown_usage_calls or any(
                        any(not d["settled"] for d in p.funding_due.values()) for p in previous.portfolios.values())):
                    self.problem = "The previous ten-minute result has unknown API expense or funding. Reconcile those costs before carrying balances into another run."
                    return
                carry_from = prior["id"]
                break
        self.cfg = cfg
        self.preview_indicators = CandleIndicators(cfg) if model_rules else Indicators(cfg)
        sid = str(uuid.uuid4())
        implementation_dir = Path(self.journal.path).parent / "implementations"
        implementation_dir.mkdir(exist_ok=True)
        implementation_path = implementation_dir / (self.runtime_code_hash + ".zip")
        if not implementation_path.exists():
            with zipfile.ZipFile(implementation_path, "x", zipfile.ZIP_DEFLATED) as archive:
                for name, content in self.runtime_sources.items():
                    archive.writestr("jevpaper/" + name, content)
                archive.writestr("requirements.txt", (ROOT / "requirements.txt").read_bytes())
        question_set = candle_rules.questions() if model_rules else experiment_questions() if timed else questions()
        meta = {"id": sid, "created_wall": time.time(), "mode": mode, "source": source,
                "reducer_version": 8 if model_rules else 5 if timed else 4, "config": cfg.public(), "config_hash": digest(cfg.public()),
                "experiments": ["jev-rules-250-candles-10m"] if model_rules else ["confidence-leverage-10m"] if timed else ["cost-aware", "direction-only"],
                "questions": question_set, "prompt_hash": digest(question_set), "code_hash": self.runtime_code_hash,
                "runtime": {"python": platform.python_version(), **{p: version(p) for p in
                            ("streamlit", "plotly", "pandas", "httpx", "websockets", "python-dotenv")}},
                "balances": balances, "model_reproducibility": "Requested and returned identifiers recorded; aliases may change. No undocumented pinning guarantee.",
                "api_cost_allocation": "Shared batch usage split 50% to each experiment, 10% to each of ten Jev accounts, including retries and holding calls. This is an allocation convention, not per-question usage from the provider.",
                "fixture_preloaded_history_seconds": 60 if source == "DEMO FIXTURE" else 0}
        if timed:
            meta.update(protocol_id=cfg.protocol_id, carry=carry, fixture_preloaded_history_seconds=0,
                api_cost_allocation="Actual stream expense once globally; full standalone stream expense per model-dependent counterfactual",
                protocol=candle_rules.specification() if model_rules else json.loads((ROOT / "docs/experiment-confidence-leverage.v1.json").read_text(encoding="utf-8")))
        if model_rules:
            meta["carry_from_session_id"] = carry_from
        self.journal.create_session(meta)
        self.archives = self.journal.sessions()
        self.core = CandleRulesCore(cfg, sid, mode, source, balances, carry) if model_rules else ExperimentCore(cfg, sid, mode, source, balances, carry) if timed else Core(cfg, sid, mode, source, balances)
        self.session_mono = time.monotonic()
        self.offset = 0
        self.problem = ""
        self.recovered = False
        self.next_call = 60
        self.cooldown_until = 0
        if source == "DEMO FIXTURE" and not timed:
            start_wall = time.time() - 60
            for step in range(121):
                at, wall = step * .5, start_wall + step * .5
                book = market_message(step, wall)
                self._event("market", book, at=at, wall=wall)
                context, rates = funding_fixture(book, wall)
                self._event("market", context, at=at, wall=wall)
                self._event("funding_history", rates, at=at, wall=wall)
            self.offset = 60
            self.session_mono = time.monotonic()
            self._event("candle_history", {"candles": (candle_rules.candle_fixture if model_rules else candle_fixture)(time.time(), cfg.indicator_history_bars)})
        if timed:
            if source == "DEMO FIXTURE":
                self._event("margin_metadata", {"raw": fixture_meta(), "source": "explicit synthetic fixture"})
                self._event("candle_history", {"candles": (candle_rules.candle_fixture if model_rules else candle_fixture)(time.time(), cfg.indicator_history_bars)})
            elif self.margin_metadata_cache:
                self._event("margin_metadata", {"raw": self.margin_metadata_cache, "source": "public metaAndAssetCtxs cache"})
        self.next_tick = self.core.now
        self.next_fixture = self.core.now + .5
        if len(self.side_evidence) == 2 and source == "LIVE":
            self._event("side_verified", {"verified": True, "evidence": self.side_evidence})

    async def _dispatch(self, client):
        while not self.commands.empty():
            c = self.commands.get()
            if c["command"] in ("start", "resume", "recover"):
                try:
                    self.experiment_lease.acquire()
                except ValueError as exc:
                    self.problem = str(exc)
                    continue
            if c["command"] == "start" and c.get("experiment") == "diagnostic":
                diagnostic_runtime.start(self, c)
            elif c["command"] == "diagnostic_load":
                diagnostic_runtime.load_saved(self, c["session_id"])
            elif c["command"] == "start":
                self._start(c.get("mode", "development"), c.get("source", "LIVE"), c.get("experiment", "legacy"))
            elif self.core:
                self._event("command", c)

    async def _request_loop(self, client, snapshot, t0, t0_wall, sid):
        group_id = str(uuid.uuid4())
        timed = self.core.reducer_version >= 5
        rule_api = {6: rules, 7: jev_rules, 8: candle_rules}.get(self.core.reducer_version)
        request = (rule_api.payload if rule_api else experiment_payload if timed else payload)(self.core.cfg, snapshot)
        for attempt in range(1, self.core.cfg.max_attempts + 1):
            if not self.core or self.core.session_id != sid or self.core.status != "running":
                break
            now, _ = self._stamp()
            if self.core.limit_reason() or now - t0 > self.core.cfg.max_entry_age_s:
                break
            request_id = str(uuid.uuid4())
            self._event("request_start", {"id": request_id, "group_id": group_id,
                        "attempt": attempt, "snapshot": snapshot, "payload": request,
                        "t0": t0, "t0_wall": t0_wall})
            if self.core.source == "DEMO FIXTURE":
                await asyncio.sleep(.18)
                raw = rule_api.fixture_answer(self.core.request_count - 1, snapshot) if rule_api else (experiment_answer if timed else fixture_answer)(self.core.request_count - 1)
                result = {"http_status": 200, "raw": raw, "raw_text": json.dumps(raw), "error": None}
            else:
                result = await call_once(client, self.key, request, self.core.cfg.request_timeout_s, self.redactor)
            received_mono = result.pop("received_mono", None)
            received_wall = result.pop("received_wall", None)
            self._event("response", {"request_id": request_id, **result},
                        at=self.offset + received_mono - self.session_mono if received_mono is not None else None,
                        wall=received_wall)
            if result["http_status"] not in (429, 529, 500, 502, 503, 504, None):
                break
            delay = min(8, max(2 ** (attempt - 1), result.get("retry_after_s", 1)))
            self.cooldown_until = self._stamp()[0] + delay
            # A long backoff applies to the NEXT fresh snapshot, never renews this t0.
            if self.cooldown_until - t0 >= self.core.cfg.max_entry_age_s or attempt >= self.core.cfg.max_attempts:
                break
            await asyncio.sleep(delay)

    async def _feed(self, client):
        failures = 0
        while not self.halt.is_set():
            try:
                async with connect(WS_URL, ping_interval=20, ping_timeout=20, open_timeout=10, max_size=8_000_000) as ws:
                    epoch = f"{self.worker_id}:fast:{uuid.uuid4()}"
                    self.preview_marks.reset()
                    if self.core and self.core.reducer_version >= 5 and self.core.source == "LIVE" and self.core.status in ("running", "stopping"):
                        self._event("mark_reset", {})
                    subscribed_fast = self.cfg.book_fast
                    subscribed_candles = getattr(self.cfg, "protocol_id", None) == diagnostic_runtime.PROTOCOL
                    for channel in ("l2Book", "trades", "bbo", "activeAssetCtx"):
                        subscription = {"type": channel, "coin": "BTC"}
                        if channel == "l2Book":
                            subscription["fast"] = self.cfg.book_fast
                        await ws.send(json.dumps({"method": "subscribe", "subscription": subscription}))
                    if subscribed_candles:
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "candle", "coin": "BTC", "interval": "1m"}}))
                    if not subscribed_candles:
                        await ws.send(json.dumps({"method": "subscribe", "subscription": {"type": "fastAssetCtxs"}}))
                    failures = 0
                    async for raw in ws:
                        receipt_mono, receipt_wall = time.monotonic(), time.time()
                        if self.halt.is_set():
                            return
                        if (subscribed_fast != self.cfg.book_fast or subscribed_candles !=
                                (getattr(self.cfg, "protocol_id", None) == diagnostic_runtime.PROTOCOL)):
                            self.preview.gap()
                            if self.core and self.core.source == "LIVE" and self.core.status in ("running", "stopping"):
                                self._event("diagnostic_gap" if self.core.reducer_version == 9 else "gap",
                                    {"feed": "fast", "reason": "Rebuilding feed after an explicit new-session configuration change", "connection_epoch": epoch})
                            break
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            if self.core and self.core.reducer_version == 9:
                                msg = {"channel": "invalid", "data": None}
                            else:
                                continue
                        now, wall = receipt_mono - self.boot_mono, receipt_wall
                        if msg.get("channel") == "l2Book":
                            self.feed_clock.observe(msg.get("data", {}), now, wall)
                        if msg.get("channel") == "fastAssetCtxs":
                            try:
                                self.preview_marks.ingest(msg["data"], now)
                            except (ValueError, TypeError, KeyError, zlib.error):
                                self.preview_marks.reset()
                        book = self.preview.ingest(msg, now, wall, int(now * 1e6))
                        if book and (not self.preview_prices or wall - self.preview_prices[-1]["wall"] >= 1):
                            if self.problem.startswith("Public feed reconnecting"):
                                self.problem = ""
                            self.preview_prices.append({"wall": wall, "mid": book.mid})
                            self.preview_prices = self.preview_prices[-900:]
                        if self.core and self.core.source == "LIVE" and self.core.status in ("running", "stopping"):
                            if self.core.reducer_version == 9:
                                diagnostic_runtime.record_feed(self, msg, raw, receipt_mono, receipt_wall, epoch, "fast")
                            elif self.core.reducer_version >= 5 and msg.get("channel") == "fastAssetCtxs":
                                # A new session joins a connection that may already have
                                # sent its full snapshot. Preserve merged BTC state.
                                if self.preview_marks.healthy(now, self.cfg.mark_timeout_s):
                                    self._event("market", {"channel": "fastAssetCtxs", "data": {"BTC": dict(self.preview_marks.values)},
                                        "raw_message": msg, "merged_on_same_connection": True})
                                else:
                                    self._event("mark_reset", {})
                            else:
                                self._event("market", msg)
                        if (msg.get("channel") == "trades" and self.side_attempts < 6
                                and getattr(self.cfg, "protocol_id", None) != diagnostic_runtime.PROTOCOL):
                            for trade in msg.get("data", []):
                                side = trade.get("side")
                                if side in ("A", "B") and side not in self.side_evidence and side not in self.side_pending and len(trade.get("users", [])) == 2:
                                    self.side_attempts += 1
                                    self.side_pending.add(side)
                                    asyncio.create_task(self._verify_side(client, trade))
            except (OSError, TimeoutError, Exception) as exc:
                if isinstance(exc, asyncio.CancelledError):
                    raise
                failures += 1
                self.preview.gap()
                self.preview_marks.reset()
                if self.core and self.core.status in ("running", "stopping") and self.core.source == "LIVE":
                    if self.core.reducer_version == 9:
                        self._event("diagnostic_gap", {"feed": "fast", "reason": "Public WebSocket disconnected", "connection_epoch": locals().get("epoch")})
                    else:
                        self._event("gap", {"reason": "Public WebSocket disconnected; no synthetic fallback"})
                    if 5 <= self.core.reducer_version < 9:
                        self._event("mark_reset", {})
                self.problem = "Public feed reconnecting (" + type(exc).__name__ + ")"
                await asyncio.sleep(min(15, 2 ** min(failures, 4)))

    async def _verify_side(self, client, trade):
        """Cross-check public trade-side semantics against matching public buyer fill.

        users is documented as [buyer,seller]. A crossed buyer fill means a buy
        aggressor; a resting buyer fill means a sell aggressor. No wallet connection.
        Addresses are used only for this public query and are never journaled here.
        """
        side = trade["side"]
        try:
            await asyncio.sleep(.4)
            rows = await public_info(client, {"type": "userFillsByTime", "user": trade["users"][0],
                        "startTime": trade["time"] - 1000, "endTime": trade["time"] + 1000})
            for fill in rows:
                if fill.get("tid") == trade.get("tid") and fill.get("coin") == "BTC" and fill.get("side") == "B" and isinstance(fill.get("crossed"), bool):
                    expected = "B" if fill["crossed"] else "A"
                    if expected == side:
                        self.side_evidence[side] = {"tid": trade["tid"], "time": trade["time"],
                            "observed_trade_side": side, "buyer_fill_crossed": fill["crossed"], "verified": True}
                    if (len(self.side_evidence) == 2 and self.core and self.core.source == "LIVE"
                            and self.core.status in ("running", "stopping")):
                        self._event("side_verified", {"verified": True, "evidence": self.side_evidence})
                    break
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            pass
        finally:
            self.side_pending.discard(side)

    async def _funding(self, client):
        while not self.halt.is_set():
            if self.core and self.core.source == "LIVE" and (self.core.status in ("running", "stopping") or
                    self.core.reducer_version >= 5 and any(not d["settled"] for p in self.core.portfolios.values() for d in p.funding_due.values())):
                try:
                    now = time.time()
                    funding_session = self.core.session_id
                    unresolved = [d["wall"] for p in self.core.portfolios.values() for d in p.funding_due.values() if not d["settled"]]
                    start = min(unresolved) - 1 if unresolved else now - 7200
                    body = {"type": "fundingHistory", "coin": "BTC", "startTime": int(start * 1000),
                            "endTime": int(min(now, start + 24 * 3600) * 1000)}
                    captured = await public_info(client, body, receipt=True) if self.core.reducer_version == 9 else None
                    rows = captured["data"] if captured else await public_info(client, body)
                    received_mono, received_wall = (captured["received_mono"], captured["received_wall"]) if captured else (time.monotonic(), time.time())
                    if self.core.session_id != funding_session or self.core.source != "LIVE":
                        continue
                    clean = []
                    for row in rows:
                        rate, stamp = float(row["fundingRate"]), int(row["time"])
                        if math.isfinite(rate) and abs(rate) <= .04 and stamp <= now * 1000:
                            clean.append({"time": stamp, "fundingRate": rate})
                    if self.core.reducer_version == 9:
                        self._event("diagnostic_funding_history", {"rates": clean, "raw": rows, "raw_text": captured["raw_text"] if captured else json.dumps(rows),
                            "exchange_timestamps_ms": [r.get("time") for r in rows], "dedupe_keys": [f"funding:BTC:{r.get('time')}" for r in rows],
                            "receipt_wall": received_wall, "receipt_mono": received_mono,
                            "receipt_at": self.offset + received_mono - self.session_mono,
                            "connection_epoch": f"{self.worker_id}:funding-http"})
                    else:
                        self._event("funding_history", {"rates": clean})
                except (httpx.HTTPError, ValueError, TypeError, KeyError):
                    self._event("network_error", {"reason": "Funding history unavailable; missing settlements remain incomplete"})
            await asyncio.sleep(15)

    async def _candles(self, client):
        """Free public history: once per closed minute, bounded retries after failure."""
        while not self.halt.is_set():
            wall = time.time()
            boundary = int(wall // 60) * 60000
            cache = self.preview_indicators
            if not cache.rows or cache.rows[-1]["T"] + 1 < boundary or getattr(cache, "full_error", ""):
                try:
                    body = {"type": "candleSnapshot", "req": {
                        "coin": "BTC", "interval": "1m",
                        "startTime": boundary - cache.cfg.indicator_history_bars * 60000,
                        "endTime": boundary - 1}}
                    captured = await public_info(client, body, receipt=True) if getattr(cache.cfg, "protocol_id", None) == diagnostic_runtime.PROTOCOL else None
                    rows = captured["data"] if captured else await public_info(client, body)
                    received_wall, received_mono = (captured["received_wall"], captured["received_mono"]) if captured else (time.time(), time.monotonic())
                    received_at = received_mono - self.boot_mono
                    # A session/config may have changed while the HTTP request was in flight.
                    if cache is self.preview_indicators:
                        accepted = cache.ingest(rows, received_at, received_wall)
                        if (self.core and self.core.reducer_version >= 3 and self.core.source == "LIVE"
                                and self.core.status in ("running", "stopping")):
                            if self.core.reducer_version == 9:
                                diagnostic_runtime.record_feed(self, {"channel": "candle", "data": rows}, captured["raw_text"] if captured else json.dumps(rows),
                                    received_mono, received_wall, f"{self.worker_id}:candles-http", "candles_http")
                            elif accepted:
                                self._event("candle_history", {"candles": rows})
                except (httpx.HTTPError, ValueError, TypeError, KeyError):
                    cache.last_error = "Public candle history unavailable; retrying without Jev calls"
            await asyncio.sleep(5)

    async def _metadata(self, client):
        while not self.halt.is_set():
            if getattr(self.cfg, "protocol_id", None) == diagnostic_runtime.PROTOCOL:
                # activeAssetCtx already provides all optional BTC context. Avoid
                # polling/archiving every other asset during a multi-day campaign.
                await asyncio.sleep(30)
                continue
            try:
                raw = await public_info(client, {"type": "metaAndAssetCtxs"})
                received_mono, received_wall = time.monotonic(), time.time()
                self.margin_metadata_cache = raw[0]
                if self.core and self.core.reducer_version >= 5 and self.core.source == "LIVE" and self.core.status == "running":
                    if self.core.reducer_version == 9:
                        index = next(i for i, a in enumerate(raw[0]["universe"]) if a["name"] == "BTC")
                        msg = {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": raw[1][index]}, "raw_metaAndAssetCtxs": raw}
                        diagnostic_runtime.record_feed(self, msg, json.dumps(raw), received_mono, received_wall,
                            f"{self.worker_id}:metadata-http", "metadata_http")
                    else:
                        self._event("margin_metadata", {"raw": raw[0], "source": "public metaAndAssetCtxs"})
            except (httpx.HTTPError, ValueError, TypeError, KeyError, IndexError):
                pass
            await asyncio.sleep(30)

    async def _main(self):
        async with httpx.AsyncClient(follow_redirects=False, trust_env=False) as client:
            feed = asyncio.create_task(self._feed(client))
            funding = asyncio.create_task(self._funding(client))
            candles = asyncio.create_task(self._candles(client))
            metadata = asyncio.create_task(self._metadata(client))
            depth20 = asyncio.create_task(diagnostic_runtime.depth_feed(self))
            try:
                while not self.halt.is_set():
                    await self._dispatch(client)
                    if self.core and self.core.status in ("running", "stopping"):
                        now, wall = self._stamp()
                        if self.core.reducer_version == 9:
                            await diagnostic_runtime.pump(self, client, now, wall)
                            self._publish()
                            await asyncio.sleep(.05)
                            continue
                        if self.core.source == "DEMO FIXTURE" and now >= self.next_fixture:
                            self.next_fixture = now + .5
                            book = market_message(int(now * 2), wall)
                            self._event("market", book)
                            context, rates = funding_fixture(book, wall)
                            self._event("market", context)
                            if self.core.reducer_version >= 5:
                                self._event("market", {"channel": "fastAssetCtxs", "data": {"BTC": {"markPx": context["data"]["ctx"]["oraclePx"]}}})
                            self._event("funding_history", rates)
                            if (self.core.reducer_version >= 3 and (not self.core.indicators.rows or
                                    self.core.indicators.rows[-1]["T"] + 1 < int(wall // 60) * 60000)):
                                fixture = candle_rules.candle_fixture if self.core.reducer_version == 8 else rules.candle_fixture if self.core.reducer_version in (6, 7) else candle_fixture
                                self._event("candle_history", {"candles": fixture(wall, self.cfg.indicator_history_bars)})
                        if now >= self.next_tick:
                            self.next_tick = now + .25
                            self._event("tick", {})
                        if now >= self.next_call and (self.core.reducer_version < 5 or self.next_call <= getattr(self.cfg, "last_model_slot_s", 530)):
                            due = max(1, int((now - self.next_call) / self.cfg.cadence_s) + 1)
                            scheduled = self.next_call + (due - 1) * self.cfg.cadence_s
                            self.next_call = scheduled + self.cfg.cadence_s if self.core.reducer_version >= 5 else now + self.cfg.cadence_s
                            if self.inflight and self.inflight.done():
                                self.inflight.result()
                                self.inflight = None
                            reason = self.core.available()
                            if self.inflight:
                                reason = "Skipped cadence: one Jev request already in flight"
                            elif now < self.cooldown_until:
                                reason = "Bounded API backoff; waiting to take a fresh snapshot"
                            if reason:
                                self._event("skip", {"reason": reason, "count": due})
                            else:
                                snapshot = self.core.make_snapshot()
                                if snapshot:
                                    if self.core.reducer_version >= 5:
                                        snapshot["_scheduled_elapsed_s"] = scheduled
                                    if due > 1:
                                        self._event("skip", {"reason": "Skipped delayed scheduler ticks", "count": due - 1})
                                    t0, t0_wall = self.core.now, self.core.wall
                                    self.inflight = asyncio.create_task(self._request_loop(client, snapshot, t0, t0_wall, self.core.session_id))
                                else:
                                    self._event("skip", {"reason": "Insufficient as-of history", "count": due})
                    self._publish()
                    await asyncio.sleep(.05)
            finally:
                feed.cancel()
                funding.cancel()
                candles.cancel()
                metadata.cancel()
                depth20.cancel()
                if self.inflight:
                    self.inflight.cancel()
                await asyncio.gather(feed, funding, candles, metadata, depth20, *([self.inflight] if self.inflight else []), return_exceptions=True)

    def _run(self):
        try:
            asyncio.run(self._main())
        except Exception as exc:
            self.problem = "Engine stopped safely: " + type(exc).__name__ + ". Restart to recover the journal."
            self.halt.set()
            self._publish()
        finally:
            self.experiment_lease.release()

    def shutdown(self):
        if self.halt.is_set():
            return
        if self.core and self.thread.is_alive() and self.core.status == "running":
            self.command("stop")
            end = time.monotonic() + self.cfg.stop_grace_s + self.cfg.request_timeout_s + 2
            while time.monotonic() < end and self.core.status in ("running", "stopping"):
                time.sleep(.1)
        self.halt.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)
        self.journal.close()
        self.lock_file.close()
        self.experiment_lease.release()


_singleton = None
_singleton_lock = threading.Lock()


def get_engine():
    global _singleton
    with _singleton_lock:
        if _singleton is None:
            _singleton = Engine()
        return _singleton
