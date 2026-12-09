"""Explicit, bounded build check. At most one real Jev call per invocation, three total.

Never starts an inference loop. Makes one batch request, then follows the public
book until the original 60-second deadline and stops all paper exposure. The
reducer cap is two so the first response can enter; the code submits only once.
"""
import asyncio
from dataclasses import replace
import json
import time
import uuid
import zipfile
import httpx
from websockets.asyncio.client import connect
from .config import HORIZONS, ROOT, code_hash, digest, load_config
from .core import Core
from .engine import WS_URL, public_info
from .jev import call_once, payload, questions, validate
from .journal import Journal
from .replay import verify_session
from .security import Redactor, read_key


async def verify():
    cfg = replace(load_config(), request_cap=2, max_attempts=1)
    key = read_key()
    journal = Journal(ROOT / "data/build-verification.sqlite3", Redactor(key))
    past = sum(len([x for x in journal.rows(s["id"], True) if x["kind"] == "request_start"])
               for s in journal.sessions())
    if past >= 3:
        print("Build-verification allowance already used; no API call made.")
        journal.close()
        return
    sid = str(uuid.uuid4())
    implementation_hash = code_hash()
    implementation_dir = ROOT / "data/implementations"
    implementation_dir.mkdir(exist_ok=True)
    implementation_path = implementation_dir / (implementation_hash + ".zip")
    if not implementation_path.exists():
        with zipfile.ZipFile(implementation_path, "x", zipfile.ZIP_DEFLATED) as archive:
            for source in sorted((ROOT / "jevpaper").glob("*.py")):
                archive.write(source, "jevpaper/" + source.name)
            archive.write(ROOT / "requirements.txt", "requirements.txt")
    journal.create_session({"id": sid, "reducer_version": 4, "config": cfg.public(), "mode": "development", "source": "LIVE",
                            "created_wall": time.time(), "purpose": "bounded build verification",
                            "questions": questions(), "experiments": ["cost-aware", "direction-only"],
                            "prompt_hash": digest(questions()), "config_hash": digest(cfg.public()), "code_hash": implementation_hash})
    core = Core(cfg, sid)
    started = time.monotonic()
    counts, candidates, evidence = {}, {}, {}
    def ingest(kind, data, at=None, wall=None):
        journal.append_input(core, {"id": str(uuid.uuid4()), "kind": kind,
                        "at": max(core.now, time.monotonic() - started if at is None else at),
                        "wall": time.time() if wall is None else wall, "data": data})

    async with httpx.AsyncClient(trust_env=False, follow_redirects=False) as client:
        metadata = await public_info(client, {"type": "metaAndAssetCtxs"})
        btc = next(m for m in metadata[0]["universe"] if m["name"] == "BTC")
        if btc["szDecimals"] != cfg.size_decimals:
            raise ValueError("BTC size precision changed; update config before using this feed")
        rates = await public_info(client, {"type": "fundingHistory", "coin": "BTC",
                                 "startTime": int((time.time() - 7200) * 1000), "endTime": int(time.time() * 1000)})
        ingest("funding_history", {"rates": rates})

        async def side_check(trade):
            try:
                await asyncio.sleep(.4)
                rows = await public_info(client, {"type": "userFillsByTime", "user": trade["users"][0],
                        "startTime": trade["time"] - 1000, "endTime": trade["time"] + 1000})
                for f in rows:
                    if f.get("coin") == "BTC" and f.get("tid") == trade["tid"] and f.get("side") == "B" and isinstance(f.get("crossed"), bool):
                        match = trade["side"] == ("B" if f["crossed"] else "A")
                        evidence[trade["side"]] = {"verified": match, "trade_time": trade["time"], "tid": trade["tid"],
                                                  "buyer_fill_crossed": f["crossed"], "trade_side": trade["side"]}
                        break
            except (httpx.HTTPError, ValueError, KeyError):
                return

        side_tasks = []
        async with connect(WS_URL, open_timeout=15, ping_interval=20, max_size=8_000_000) as ws:
            for channel in ("l2Book", "trades", "bbo", "activeAssetCtx"):
                subscription = {"type": channel, "coin": "BTC"}
                if channel == "l2Book":
                    subscription["fast"] = cfg.book_fast
                await ws.send(json.dumps({"method": "subscribe", "subscription": subscription}))
            snapshot = None
            next_candle_retry = 0
            while time.monotonic() - started < 120:
                raw = await asyncio.wait_for(ws.recv(), timeout=15)
                msg = json.loads(raw)
                channel = msg.get("channel", "unknown")
                counts[channel] = counts.get(channel, 0) + 1
                ingest("market", msg)
                boundary = int(core.wall // 60) * 60000
                if (time.monotonic() >= next_candle_retry and (not core.indicators.rows or
                        core.indicators.rows[-1]["T"] + 1 < boundary)):
                    next_candle_retry = time.monotonic() + 5
                    rows = await public_info(client, {"type": "candleSnapshot", "req": {
                        "coin": "BTC", "interval": "1m",
                        "startTime": boundary - cfg.indicator_history_bars * 60000, "endTime": boundary - 1}})
                    ingest("candle_history", {"candles": rows})
                if channel == "trades":
                    for t in msg.get("data", []):
                        if t.get("side") not in candidates and len(t.get("users", [])) == 2:
                            candidates[t["side"]] = True
                            side_tasks.append(asyncio.create_task(side_check(t)))
                snapshot = core.make_snapshot()
                if snapshot:
                    break
            await asyncio.gather(*side_tasks, return_exceptions=True)
            verified = len(evidence) == 2 and all(x["verified"] for x in evidence.values())
            ingest("side_verified", {"verified": verified, "evidence": evidence})
            if snapshot:
                snapshot = core.make_snapshot()
            result = {"session_id": sid, "public_message_counts": counts, "btc_size_decimals": btc["szDecimals"],
                      "side_semantics_verified": verified, "side_evidence": evidence,
                      "valid_history_seconds": core.now - core.market.warm_since if core.market.warm_since is not None else 0,
                      "public_snapshot_ready": snapshot is not None, "real_api_calls_this_run": 0,
                      "technical_indicators_sent": snapshot.get("technical_indicators") if snapshot else None,
                      "key_configured": bool(key)}
            if key and snapshot:
                rid = str(uuid.uuid4())
                t0, t0_wall = core.now, core.wall
                request = payload(cfg, snapshot)
                ingest("request_start", {"id": rid, "group_id": rid, "attempt": 1,
                         "t0": t0, "t0_wall": t0_wall, "snapshot": snapshot, "payload": request})
                reply = await call_once(client, key, request, cfg.request_timeout_s, Redactor(key))
                receipt_at = reply.pop("received_mono", time.monotonic()) - started
                receipt_wall = reply.pop("received_wall", time.time())
                ingest("response", {"request_id": rid, **reply}, at=receipt_at, wall=receipt_wall)
                result.update(real_api_calls_this_run=1, http_status=reply["http_status"],
                              latency_seconds=core.latencies[-1], estimated_api_cost_usd=core.api_cost,
                              usage_known=not core.unknown_usage_calls,
                              requested_model=cfg.model, returned_models=sorted(core.returned_models),
                              error=reply.get("error"), validation_passed=bool(core.latest_answers),
                              question_count=len(request["questions"]), answers=core.latest_answers,
                              cost_aware_outcomes=core.decisions[-1]["paper_outcomes"],
                              direction_outcomes=core.decisions[-1]["direction_outcomes"])
                # No second request: only public data and original delayed exits.
                while time.monotonic() - started < t0 + max(HORIZONS) + 1:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=.25)
                        msg = json.loads(raw)
                        channel = msg.get("channel", "unknown")
                        counts[channel] = counts.get(channel, 0) + 1
                        ingest("market", msg)
                    except asyncio.TimeoutError:
                        ingest("tick", {})
            ingest("command", {"command": "stop"})
            stop_limit = time.monotonic() + cfg.stop_grace_s + .5
            while core.status == "stopping" and time.monotonic() < stop_limit:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=.25)
                    ingest("market", json.loads(raw))
                except asyncio.TimeoutError:
                    ingest("tick", {})
            rates = await public_info(client, {"type": "fundingHistory", "coin": "BTC",
                                     "startTime": int((time.time() - 7200) * 1000), "endTime": int(time.time() * 1000)})
            ingest("funding_history", {"rates": rates})
            result["paper_fills"] = len(core.fills)
            result["status"] = core.status
            result["open_or_pending_accounts"] = [n for n, p in core.portfolios.items() if p.position or p.pending]
            result["accounts"] = {n: {"entries": sum(f["kind"] == "ENTRY" and f["strategy"] == n for f in core.fills),
                                      "closed_trades": len(p.trades), **core.view()["portfolios"][n]["metrics"]}
                                  for n, p in core.portfolios.items()}
            result["replay"] = verify_session(journal, sid)[1]
            (ROOT / "artifacts").mkdir(exist_ok=True)
            (ROOT / "artifacts/direction-live-verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            (ROOT / "artifacts/direction-live-results.zip").write_bytes(journal.export(sid))
            print(json.dumps(result, indent=2))
    journal.close()


if __name__ == "__main__":
    asyncio.run(verify())
