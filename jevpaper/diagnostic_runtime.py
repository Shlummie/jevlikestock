"""Protocol-9 routing inside the existing Engine, HTTP client and SQLite journal."""
import asyncio
import copy
import json
import platform
import time
import uuid
import zipfile
from pathlib import Path
from websockets.asyncio.client import connect
from .config import ROOT, code_hash, digest, load_config
from .diagnostic import PROTOCOL, ARMS, configure, questions, specification
from .diagnostic_core import DiagnosticCore
from .diagnostic_market import envelope
from .diagnostic_stats import fit_prior_baseline
from .candles import CandleIndicators
from .candle_rules import candle_fixture
from .fixture import market_message
from .jev import call_once
from .replay import replay
from .security import read_key, Redactor


def active(engine):
    return bool(engine.core and engine.core.reducer_version == 9 and engine.core.status in ("running", "stopping"))


def record_feed(engine, msg, raw, mono, wall, epoch, feed):
    if not active(engine):
        return
    at = engine.offset + mono - engine.session_mono
    engine._event("diagnostic_feed", envelope(msg, raw, at, wall, mono, epoch, feed), at=at, wall=wall)


def load_saved(engine, sid):
    if engine.core and engine.core.status in ("running", "stopping"):
        return
    meta = next((m for m in engine.journal.sessions() if m["id"] == sid and m.get("reducer_version") == 9), None)
    if not meta:
        engine.problem = "Saved diagnostic not found"
        return
    core, outputs = replay(meta, engine.journal.rows(sid, True))
    if digest(outputs) != digest(engine.journal.rows(sid, False)):
        engine.problem = "Ledger replay differs; saved diagnostic cannot be resumed"
        return
    engine.core, engine.cfg = core, core.cfg
    engine.offset = core.now + max(0, time.time() - core.wall) if core.wall else core.now
    engine.session_mono = time.monotonic()
    if core.status != "stopped":
        engine._event("command", {"command": "restart"})
    engine.problem = ""


def start(engine, command):
    if engine.problem.startswith("Ledger replay") or (engine.core and engine.core.status in ("running", "stopping")):
        return
    if code_hash() != engine.runtime_code_hash:
        engine.problem = "Application source files changed. Relaunch before starting the frozen diagnostic."
        return
    source = command.get("source", "LIVE")
    if source not in ("LIVE", "DEMO FIXTURE"):
        raise ValueError("Invalid diagnostic source")
    engine.key = read_key()
    engine.redactor = Redactor(engine.key)
    engine.journal.redactor = engine.redactor
    if source == "LIVE" and not engine.key:
        engine.problem = "Set TYPESAFE_API_KEY in the local .env before Start."
        return
    if engine.core and engine.core.reducer_version == 9 and not command.get("new_campaign", False):
        core = engine.core
        if core.source != source:
            engine.problem = "A saved campaign's source is frozen. Select its source or explicitly start a new campaign."
            return
        engine.cfg = core.cfg
    else:
        cfg = configure(load_config(), int(command.get("sample_target", 500)))
        if (ROOT / cfg.database).resolve() != Path(engine.journal.path).resolve():
            engine.problem = "The database path changed; relaunch to use the selected ledger."
            return
        created = time.time()
        baseline = fit_prior_baseline(engine.journal, created, cfg) if source == "LIVE" else {"status": "synthetic_fixture_no_historical_fit", "count": 0, "probabilities": None}
        sid = str(uuid.uuid4())
        implementation_dir = Path(engine.journal.path).parent / "implementations"
        implementation_dir.mkdir(exist_ok=True)
        implementation_path = implementation_dir / (engine.runtime_code_hash + ".zip")
        if not implementation_path.exists():
            with zipfile.ZipFile(implementation_path, "x", zipfile.ZIP_DEFLATED) as z:
                for name, content in engine.runtime_sources.items():
                    z.writestr("jevpaper/" + name, content)
                z.writestr("requirements.txt", (ROOT / "requirements.txt").read_bytes())
        meta = {"id": sid, "created_wall": created, "mode": "evaluation", "source": source,
            "reducer_version": 9, "protocol_id": PROTOCOL, "protocol": specification(),
            "config": cfg.public(), "config_hash": digest(cfg.public()), "questions": questions(),
            "prompt_hash": digest(questions()), "code_hash": engine.runtime_code_hash,
            "runtime": {"python": platform.python_version()}, "baseline": baseline,
            "balances": None, "model_reproducibility": "Pinned jev-1.13.0; any different/missing resolved model stops the comparison",
            "api_cost_allocation": "Once per arm request globally; each timing scenario references the same arm expense as an alternative comparison"}
        engine.journal.create_session(meta)
        engine.core = DiagnosticCore(cfg, sid, source=source, baseline=baseline)
        engine.cfg = cfg
        engine.archives = engine.journal.sessions()
    engine.preview_indicators = CandleIndicators(engine.cfg)
    engine.offset = engine.core.now + max(0, time.time() - engine.core.wall) if engine.core.wall else 0
    engine.session_mono = time.monotonic()
    engine.problem = ""
    engine.inflight = None
    engine._event("command", {"command": "start"})
    engine.next_tick, engine.next_fixture = engine.core.now, engine.core.now
    if source == "DEMO FIXTURE":
        mono, wall = time.monotonic(), time.time()
        rows = candle_fixture(wall)
        record_feed(engine, {"channel": "candle", "data": rows}, json.dumps(rows), mono, wall, f"demo:{engine.core.segment}", "candles_http")


async def request_pair(engine, client, requests):
    sid = engine.core.session_id

    async def one(req):
        if not active(engine) or engine.core.session_id != sid or not engine.core.allow_frozen_dispatch:
            return
        started = time.monotonic()
        engine._event("diagnostic_request_start", {"request_id": req["id"], "payload_hash": req["payload_hash"], "dispatch_mono": started})
        if engine.core.requests[req["id"]]["dispatched_at"] is None:
            return
        if engine.core.source == "DEMO FIXTURE":
            await asyncio.sleep(.15 if req["arm"] == "A" else .25)
            bucket_labels = list(questions()["return_bucket_300s"]["criteria"])
            raw = {"model": engine.cfg.model, "answers": {
                "direction_300s": {"type": "choice", "choice": "UP", "probabilities": {"UP": .6, "DOWN": .4}, "confidence": .2},
                "return_bucket_300s": {"type": "choice", "choice": "SIDEWAYS", "probabilities": {k: .4 if k == "SIDEWAYS" else .1 for k in bucket_labels}, "confidence": .3}},
                "usage": {"input_tokens": 2000 if req["arm"] == "A" else 14000, "output_tokens": 0}}
            result = {"http_status": 200, "raw": raw, "raw_text": json.dumps(raw), "error": None,
                      "received_mono": time.monotonic(), "received_wall": time.time()}
        else:
            result = await call_once(client, engine.key, req["payload"], engine.cfg.request_timeout_s, engine.redactor)
        mono, wall = result.pop("received_mono", time.monotonic()), result.pop("received_wall", time.time())
        if engine.core and engine.core.session_id == sid:
            at = engine.offset + mono - engine.session_mono
            engine._event("diagnostic_response", {"request_id": req["id"], **result,
                "response_at": at, "response_wall": wall, "response_mono": mono}, at=at, wall=wall)

    # Both payloads were constructed and hashed by one frozen cutoff event.
    # One request per arm, no retry and no prompt/state refresh on failure.
    await asyncio.gather(*(one(r) for r in requests))


async def pump(engine, client, now, wall):
    if engine.core.source == "DEMO FIXTURE" and now >= engine.next_fixture:
        engine.next_fixture = now + .5
        msg = market_message(int(now * 2), wall)
        mono = time.monotonic()
        epoch = f"demo:{engine.core.segment}"
        fast = copy.deepcopy(msg)
        fast["data"]["levels"] = [side[:5] for side in fast["data"]["levels"]]
        record_feed(engine, fast, json.dumps(fast), mono, wall, epoch, "fast")
        if int(now) % 5 < 1:
            record_feed(engine, msg, json.dumps(msg), mono, wall, epoch, "depth20")
        if not engine.core.market.candles.versions or int(now) % 60 < 1:
            rows = candle_fixture(wall)
            record_feed(engine, {"channel": "candle", "data": rows}, json.dumps(rows), mono, wall, epoch, "candles_http")
        record_feed(engine, {"channel": "trades", "data": []}, "[]", mono, wall, epoch, "fast")
    if now >= engine.next_tick:
        engine.next_tick = now + .25
        engine._event("tick", {})
    if engine.inflight and engine.inflight.done():
        engine.inflight.result()
        engine.inflight = None
    requests = engine.core.pending_dispatch()
    if requests and not engine.inflight:
        engine.inflight = asyncio.create_task(request_pair(engine, client, requests))


async def depth_feed(engine):
    """Additional PUBLIC unaggregated 20-level subscription in the same worker.

    Keeping the existing fast book for A avoids changing its compact features.
    The 20-level stream is collected for the predeclared, initially excluded group.
    """
    while not engine.halt.is_set():
        if not active(engine) or engine.core.source != "LIVE":
            await asyncio.sleep(1)
            continue
        sid = engine.core.session_id
        epoch = f"{engine.worker_id}:depth20:{uuid.uuid4()}"
        try:
            async with connect("wss://api.hyperliquid.xyz/ws", ping_interval=20, ping_timeout=20,
                               open_timeout=10, max_size=8_000_000) as ws:
                subscription = {"method": "subscribe", "subscription": {"type": "l2Book", "coin": "BTC", "fast": False}}
                await ws.send(json.dumps(subscription))
                while active(engine) and engine.core.session_id == sid and not engine.halt.is_set():
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1)
                    except asyncio.TimeoutError:
                        continue
                    mono, wall = time.monotonic(), time.time()
                    if not active(engine) or engine.core.session_id != sid or engine.core.source != "LIVE":
                        break
                    try:
                        msg = json.loads(raw)
                    except (ValueError, TypeError):
                        msg = {"channel": "invalid", "data": None}
                    record_feed(engine, msg, raw, mono, wall, epoch, "depth20")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if active(engine) and engine.core.session_id == sid:
                engine._event("diagnostic_gap", {"feed": "depth20", "connection_epoch": epoch,
                    "reason": "Public 20-level subscription disconnected", "error_type": type(exc).__name__})
            await asyncio.sleep(2)
