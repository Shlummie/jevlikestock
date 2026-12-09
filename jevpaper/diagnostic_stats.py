"""Proper endpoint scores, frozen prior-only controls, and paired block summaries."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import math
import random
import statistics
from .config import digest
from .diagnostic import ARMS, CONTROLS, BUCKETS, bucket, endpoint_return
from .diagnostic_market import quote_fresh
from .market import parse_book


def mean(xs):
    return statistics.mean(xs) if xs else None


def proper_scores(probabilities, label):
    if set(probabilities) != set(BUCKETS) or label not in BUCKETS:
        raise ValueError("Full seven-class distribution required")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in probabilities.values()) or abs(sum(probabilities.values()) - 1) > 1e-8:
        raise ValueError("Proper scores require normalized probabilities")
    return {"brier": sum((p - int(k == label)) ** 2 for k, p in probabilities.items()),
            "log_loss": -math.log(max(1e-15, probabilities[label]))}


def fit_prior_baseline(journal, cutoff_wall, cfg):
    """Read-only historical re-labeling. Never consumes responses or evaluation data.

    Old protocols did not record raw monotonic receipt clocks/connection epochs;
    their persisted processing elapsed clocks are the declared historical proxy.
    The new campaign's own labels use its actual captured receipt timestamps.
    """
    observations = []
    with journal.lock:
        metas = [m for m in journal.sessions() if m["mode"] == "development" and m["source"] == "LIVE"
                 and m["created_wall"] < cutoff_wall and m.get("reducer_version", 1) < 9]
        for meta in metas:
            inputs = journal.rows(meta["id"], True)
            books, requests, seen = [], [], set()
            for seq, row in enumerate(inputs, 1):
                d = row["data"]
                if row["kind"] == "market" and d.get("channel") == "l2Book":
                    try:
                        b = parse_book(d["data"], row["at"], row["wall"], seq)
                        key = digest(d["data"])
                        if key in seen or not b.fresh(b.at, b.wall, cfg):
                            continue
                        seen.add(key)
                        if books and b.exchange_ms <= books[-1]["exchange_ms"]:
                            continue
                        books.append({"id": row["id"], "at": b.at, "wall": b.wall,
                                      "exchange_ms": b.exchange_ms, "mid": b.mid})
                    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
                        pass
                elif row["kind"] == "request_start":
                    s = d.get("snapshot", {})
                    if s.get("mid_usd") and "t0" in d and "t0_wall" in d:
                        requests.append({"id": d.get("id", row["id"]), "t0": d["t0"], "wall": d["t0_wall"], "mid": s["mid_usd"]})
            last_t0 = -math.inf
            for req in sorted(requests, key=lambda x: x["t0"]):
                if req["t0"] < last_t0 + 300 or req["wall"] + 300 >= cutoff_wall:
                    continue
                # Select the scheduled development observation BEFORE inspecting
                # its endpoint; missing endpoints cannot move the thinning anchor.
                last_t0 = req["t0"]
                eligible = [b for b in books if b["at"] <= req["t0"] + 300 and b["wall"] <= req["wall"] + 300]
                q = eligible[-1] if eligible else None
                if not quote_fresh(q, req["t0"] + 300, req["wall"] + 300, cfg, cfg.endpoint_max_age_s):
                    continue
                r = endpoint_return(req["mid"], q["mid"])
                observations.append({"source_session": meta["id"], "request_id": req["id"],
                    "t0_wall": req["wall"], "deadline_wall": req["wall"] + 300, "endpoint_input_id": q["id"],
                    "return_bps": r, "bucket": bucket(r), "endpoint_age_s": req["t0"] + 300 - q["at"]})
    counts = Counter(x["bucket"] for x in observations)
    probabilities = {k: (counts[k] + 1) / (len(observations) + 7) for k in BUCKETS} if observations else None
    result = {"status": "frozen_prior_development" if observations else "unavailable_no_eligible_prior_development",
        "cutoff_wall_exclusive": cutoff_wall, "count": len(observations), "counts": {k: counts[k] for k in BUCKETS},
        "probabilities": probabilities, "laplace_pseudocount_per_class": 1,
        "observation_hash": digest(observations), "observations": observations,
        "receipt_limitation": "Historical legacy processing timestamps proxy receipts; old epochs and raw monotonic clocks were not recorded. No new campaign/evaluation outcomes used.",
        "fitted_parameters": "Seven historical frequencies only; no model training, probability calibration, payoff fitting or trade thresholds"}
    return result


def directional(rows, total):
    # rows: predicted UP/DOWN/None, realized UP/DOWN/FLAT, return bp.
    active = [x for x in rows if x[0] in ("UP", "DOWN")]
    nonflat = [x for x in active if x[1] != "FLAT"]
    recalls = {label: mean([float(pred == label) for pred, actual, _ in nonflat if actual == label]) for label in ("UP", "DOWN")}
    return {"total_scheduled": total, "known_direction_forecasts": len(active),
        "nonflat_accuracy_denominator": len(nonflat), "exact_flat_count": sum(x[1] == "FLAT" for x in active),
        "no_direction_or_missing_endpoint": total - len(active),
        "accuracy_nonflat": mean([float(p == y) for p, y, _ in nonflat]),
        "recall_UP": recalls["UP"], "recall_DOWN": recalls["DOWN"],
        "balanced_accuracy": mean(list(recalls.values())) if all(v is not None for v in recalls.values()) else None,
        "mean_signed_midpoint_bps": mean([(1 if p == "UP" else -1) * r for p, _, r in active])}


def blocks(values, slots):
    """values maps a fixed paired slot id to its contrast; no independent-trade CI."""
    result = {}
    for key in ("utc_day", "session_segment"):
        groups = defaultdict(list)
        for sid, value in values.items():
            slot = slots[sid]
            block = datetime.fromtimestamp(slot["t0_wall"], timezone.utc).strftime("%Y-%m-%d") if key == "utc_day" else str(slot["segment"])
            groups[block].append(value)
        out = {"blocks": len(groups), "paired_slots": len(values), "method": "paired block bootstrap, 2000 resamples, seed 913",
               "mean": mean(list(values.values())), "interval_95": None, "status": "insufficient_coverage"}
        if len(groups) >= 5:
            rng = random.Random(913)
            aggregates = [(sum(v), len(v)) for v in groups.values()]
            samples = []
            for _ in range(2000):
                chosen = [rng.choice(aggregates) for _ in aggregates]
                samples.append(sum(x[0] for x in chosen) / sum(x[1] for x in chosen))
            samples.sort()
            out.update(interval_95=[samples[49], samples[1949]], status="descriptive_block_interval")
        result[key] = out
    return result


def paper_value(ticket):
    if ticket["status"] in ("ineligible", "missed_entry") and ticket["entry"] is None:
        return 0.0  # Recorded zero exposure, not a fabricated market observation.
    return ticket["net_paper_usd"] if ticket["status"] in ("cash", "closed") else None


def summarize(core):
    slots = {s["id"]: s for s in core.slots}
    total = len(slots)
    outcomes = {k: s["primary"] for k, s in slots.items() if s["primary"] and s["primary"]["status"] == "known"}
    preds, range_scores = {k: {} for k in (*ARMS, *CONTROLS)}, {a: {} for a in ARMS}
    latency, api = {}, {}
    for arm in ARMS:
        reqs = [r for r in core.requests.values() if r["arm"] == arm]
        times = sorted(r["response_latency_s"] for r in reqs if r["response_latency_s"] is not None)
        api[arm] = {"known_estimated_cost_usd": sum(r["api_cost_usd"] for r in reqs if r["api_cost_usd"] is not None),
                    "unknown_cost_calls": sum(r["api_cost_usd"] is None for r in reqs),
                    "dispatched_calls": sum(r["dispatched_at"] is not None for r in reqs)}
        latency[arm] = {"responses": len(times), "p50_s": statistics.median(times) if times else None,
            "p95_s": times[max(0, math.ceil(.95 * len(times)) - 1)] if times else None,
            "late_responses": sum(r["snapshot_response_age_s"] is not None and r["snapshot_response_age_s"] > 3 for r in reqs),
            "missing_or_invalid_forecasts": total - sum(bool(r["answers"]) and r["resolved_model"] == core.cfg.model for r in reqs),
            "late_fraction_of_scheduled": sum(r["snapshot_response_age_s"] is not None and r["snapshot_response_age_s"] > 3 for r in reqs) / total if total else None,
            "missing_fraction_of_scheduled": (total - sum(bool(r["answers"]) and r["resolved_model"] == core.cfg.model for r in reqs)) / total if total else None,
            "pair_dispatch_delays_s": [r["dispatched_at"] - r["t0"] for r in reqs if r["dispatched_at"] is not None]}
        for r in reqs:
            if r["answers"] and r["resolved_model"] == core.cfg.model and r["slot_id"] in outcomes and not slots[r["slot_id"]]["model_mismatch"]:
                sid = r["slot_id"]
                preds[arm][sid] = r["answers"]["direction_300s"]["choice"]
                if r["answers"].get("return_bucket_300s"):
                    range_scores[arm][sid] = proper_scores(r["answers"]["return_bucket_300s"]["scoring_probabilities"], outcomes[sid]["bucket"])
    for sid in outcomes:
        preds["always_UP"][sid], preds["always_DOWN"][sid] = "UP", "DOWN"
        s = slots[sid]
        r = s["snapshot"]["compact"]["completed_candle_close_returns"]["5"]["return_bps"]
        preds["momentum"][sid] = "UP" if r > 0 else "DOWN" if r < 0 else None
        preds["cash"][sid] = None
    directional_metrics = {name: directional([(p, outcomes[sid]["direction"], outcomes[sid]["return_bps"]) for sid, p in pr.items()], total)
                           for name, pr in preds.items()}
    baseline_scores = {sid: proper_scores(core.baseline["probabilities"], y["bucket"]) for sid, y in outcomes.items()} if core.baseline.get("probabilities") else {}
    ranges = {arm: {"known_scored": len(scores), "missing_or_pending_shadow_scores": total - len(scores),
        "brier_sum_over_7_classes": mean([s["brier"] for s in scores.values()]),
        "log_loss": mean([s["log_loss"] for s in scores.values()]), "log_loss_probability_floor": 1e-15,
        "prior_baseline_brier_same_cohort": mean([baseline_scores[sid]["brier"] for sid in scores if sid in baseline_scores]),
        "prior_baseline_log_loss_same_cohort": mean([baseline_scores[sid]["log_loss"] for sid in scores if sid in baseline_scores])}
        for arm, scores in range_scores.items()}
    paired_ids = set(preds["A"]) & set(preds["B"])
    paired_forecast = {"paired_known": len(paired_ids), "not_paired_or_unknown": total - len(paired_ids),
        "exact_flats": sum(outcomes[s]["direction"] == "FLAT" for s in paired_ids), "effects_B_minus_A": {}}
    for metric in ("correct_nonflat", "signed_midpoint_bps", "brier", "log_loss"):
        differences = {}
        for sid in paired_ids:
            y = outcomes[sid]
            if metric == "correct_nonflat":
                if y["direction"] == "FLAT":
                    continue
                differences[sid] = float(preds["B"][sid] == y["direction"]) - float(preds["A"][sid] == y["direction"])
            elif metric == "signed_midpoint_bps":
                differences[sid] = ((1 if preds["B"][sid] == "UP" else -1) - (1 if preds["A"][sid] == "UP" else -1)) * y["return_bps"]
            else:
                if sid not in range_scores["A"] or sid not in range_scores["B"]:
                    continue
                differences[sid] = range_scores["B"][sid][metric] - range_scores["A"][sid][metric]
        paired_forecast["effects_B_minus_A"][metric] = blocks(differences, slots)
    paired_direction = {name: directional([(pr.get(sid), outcomes[sid]["direction"], outcomes[sid]["return_bps"]) for sid in paired_ids], len(paired_ids))
                        for name, pr in preds.items()}
    performance, contrasts = [], []
    for timing in ("operational", "common"):
        values_by_system = {}
        for system in (*ARMS, *CONTROLS):
            tickets = [t for t in core.tickets.values() if t["timing"] == timing and t["system"] == system]
            values = {t["slot_id"]: paper_value(t) for t in tickets}
            values_by_system[system] = values
            closed = [t for t in tickets if t["status"] == "closed" and t["net_paper_usd"] is not None]
            known = [v for v in values.values() if v is not None]
            cost = api.get(system, {"known_estimated_cost_usd": 0, "unknown_cost_calls": 0})
            subtotal = sum(known)
            complete = len(known) == total
            performance.append({"timing": timing, "system": system, "total_scheduled": total,
                "closed_trades": len(closed), "known_zero_exposure_slots": sum(t["status"] in ("cash", "ineligible", "missed_entry") for t in tickets),
                "pending_or_unresolved_slots": total - len(known), "known_paper_pnl_subtotal_usd": subtotal,
                "paper_pnl_usd": subtotal if complete else None,
                "api_cost_estimate_usd": cost["known_estimated_cost_usd"], "unknown_api_costs": cost["unknown_cost_calls"],
                "after_api_usd": subtotal - cost["known_estimated_cost_usd"] if complete and not cost["unknown_cost_calls"] else None,
                "fees_usd": sum(t.get("fees_usd", t["entry"]["fee_usd"] if t["entry"] else 0) for t in tickets),
                "funding_known_usd": sum(t["funding_cost_usd"] for t in tickets if t["funding_cost_usd"] is not None),
                "unknown_funding_slots": sum(not t["funding_complete"] for t in tickets),
                "spread_depth_attribution_usd": sum(t.get("spread_depth_attribution_usd", 0) for t in tickets),
                "slippage_attribution_usd": sum(t.get("slippage_attribution_usd", 0) for t in tickets),
                "win_rate_closed": mean([float(t["net_paper_usd"] > 0) for t in closed]),
                "mean_win_usd": mean([t["net_paper_usd"] for t in closed if t["net_paper_usd"] > 0]),
                "mean_loss_usd": mean([t["net_paper_usd"] for t in closed if t["net_paper_usd"] < 0])})
        for left, right in (("B", "A"), *((arm, ctrl) for arm in ARMS for ctrl in CONTROLS)):
            diffs, after_api, cohort = {}, {}, []
            for sid, slot in slots.items():
                # Common comparisons isolate valid paired signals. Operational
                # comparisons retain zero-exposure failures and their API costs.
                if timing == "common" and not (slot["common_resolved"] and slot["requests"] and
                        all(core.requests[slot["requests"][a]]["eligible"] for a in ARMS) and not slot["model_mismatch"]):
                    continue
                x, y = values_by_system[left].get(sid), values_by_system[right].get(sid)
                if x is None or y is None:
                    continue
                cohort.append(sid)
                diffs[sid] = x - y
                costs = {system: core.requests[slot["requests"][system]]["api_cost_usd"] if system in ARMS and slot["requests"] else 0.0 for system in (left, right)}
                if all(c is not None for c in costs.values()):
                    after_api[sid] = x - y - costs[left] + costs[right]
            contrasts.append({"timing": timing, "contrast": f"{left} minus {right}", "paired_slots": len(cohort),
                "not_paired": total - len(cohort), "cohort_hash": digest(sorted(cohort)),
                "paper_pnl_difference_usd": sum(diffs.values()), "mean_paper_difference_usd": mean(list(diffs.values())),
                "after_api_paired_slots": len(after_api), "after_api_difference_usd": sum(after_api.values()) if len(after_api) == len(diffs) else None,
                "uncertainty_after_api": blocks(after_api, slots)})
    pending = sum(s["primary"] is None for s in slots.values())
    unknown = sum(s["primary"] is not None and s["primary"]["status"] == "unknown" for s in slots.values())
    return {"total_scheduled": total, "paired_direction_same_cohort": paired_direction,
        "direction_all_available": directional_metrics, "range_scores": ranges, "paired_forecast": paired_forecast,
        "performance": performance, "paired_paper_contrasts": contrasts, "latency": latency, "api": api,
        "api_total_known_estimate_usd": core.api_cost, "api_total_unknown_calls": core.unknown_usage_calls,
        "primary_pending": pending, "primary_known": len(outcomes), "primary_unknown": unknown,
        "exact_flat_endpoints": sum(y["direction"] == "FLAT" for y in outcomes.values()),
        "unknown_endpoint_fraction": unknown / total if total else None,
        "stale_or_missing_snapshot_fraction": sum(s["status"] == "invalid_snapshot" for s in slots.values()) / total if total else None,
        "paired_input_failures": sum(not s["snapshot"] for s in slots.values()),
        "paired_response_failures": sum(bool(s["snapshot"]) and s["common_resolved"] and not all(core.requests[s["requests"][a]]["eligible"] for a in ARMS) for s in slots.values()),
        "model_mismatches": sum(s["model_mismatch"] for s in slots.values()),
        "interpretation": "Diagnostic only. Scenarios are alternative paper comparisons, never summed. Operational no-entry slots have zero exposure, but forecasts/data remain missing and API expense remains charged. Known P&L subtotals exclude unresolved positions/funding; after-API totals are null when incomplete. Constants are separate fixed controls, never a retrospectively chosen oracle. SIDEWAYS is a realized [-5,+5]bp range, not uncertainty."}
