"""Held-out scoring runs in code, only after all frozen attempts are finished."""
from collections import Counter
import math
import statistics
from .diagnostic_stats import directional, proper_scores, blocks
from .historical_data import outcome


def average(values):
    return statistics.mean(values) if values else None


def score(store, sid):
    if store.state(sid)["status"] != "complete":
        raise ValueError("Held-out outcomes are sealed until the frozen run completes")
    meta = store.metadata(sid); plan = store.read_plan(sid); bars = store.read_bars(sid)
    records = [r for r in store.records(sid) if r["phase"] == "finished"]
    responses = {(r["number"], r["arm"]): r for r in records}
    all_rows, paired_rows = {}, {}
    ranges = {k: [] for k in ("A", "B", "August_base_rate", "August_neighbours")}
    paired_ranges = {k: [] for k in ranges}
    costs = {a: sum(r.get("api_cost_usd") or 0 for r in records if r["arm"] == a) for a in ("A", "B")}
    case_rows, deltas, accuracy_deltas, slots = [], {}, {}, {}
    paired_pnls = {k: [] for k in ("A", "B", "always_UP", "always_DOWN", "momentum", "August_neighbours", "cash")}
    for case in plan:
        y = outcome(bars, case["cutoff_unix_ms"])
        n = case["number"]
        arm_records = {a: responses.get((n, a), {}) for a in ("A", "B")}
        valid = {a: r.get("status") == "valid" for a, r in arm_records.items()}
        paired = all(valid.values())
        signs = dict(case["controls"]); signs["cash"] = 0
        for a, r in arm_records.items():
            signs[a] = (1 if r["answers"]["direction_300s"]["choice"] == "UP" else -1) if valid[a] else None
        p = {"August_base_rate": meta["reference_base_probabilities"], "August_neighbours": case["neighbour_probabilities"]}
        for a, r in arm_records.items():
            shadow = (r.get("answers") or {}).get("return_bucket_300s")
            p[a] = shadow["scoring_probabilities"] if shadow else None
        shadow_paired = paired and all(p[a] is not None for a in ("A", "B"))
        for system, probabilities in p.items():
            if probabilities:
                s = proper_scores(probabilities, y["bucket"])
                ranges[system].append(s)
                if shadow_paired: paired_ranges[system].append(s)
        for system, sign in signs.items():
            pred = "UP" if sign == 1 else "DOWN" if sign == -1 else None
            all_rows.setdefault(system, []).append((pred, y["direction"], y["return_bps"]))
            if paired:
                paired_rows.setdefault(system, []).append((pred, y["direction"], y["return_bps"]))
                price_pnl = 1000 * (sign or 0) * y["return_bps"] / 10000
                expense = (arm_records[system].get("api_cost_usd") if system in arm_records else 0) or 0
                paired_pnls[system].append({"price_pnl_usd": price_pnl,
                    "after_api_usd": price_pnl - expense, "with_11bp_round_trip_usd": price_pnl - (1.1 if sign else 0) - expense,
                    "with_20bp_round_trip_usd": price_pnl - (2 if sign else 0) - expense})
        if paired:
            deltas[str(n)] = (signs["B"] - signs["A"]) * y["return_bps"]
            if y["direction"] != "FLAT":
                correct = lambda a: ("UP" if signs[a] > 0 else "DOWN") == y["direction"]
                accuracy_deltas[str(n)] = int(correct("B")) - int(correct("A"))
            slots[str(n)] = {"t0_wall": case["cutoff_unix_ms"] / 1000, "segment": 1}
        case_rows.append({"case": n, "cutoff_unix_ms": case["cutoff_unix_ms"], "day": case["day"],
            "return_bps": y["return_bps"], "actual_direction": y["direction"], "actual_range": y["bucket"],
            "paired_valid": paired, "A_direction": "UP" if signs["A"] == 1 else "DOWN" if signs["A"] == -1 else None,
            "B_direction": "UP" if signs["B"] == 1 else "DOWN" if signs["B"] == -1 else None,
            "A_status": arm_records["A"].get("status", case["invalid_reason"] or "missing"),
            "B_status": arm_records["B"].get("status", case["invalid_reason"] or "missing")})

    def direction_report(values):
        d = directional(values, len(plan))
        d["mean_signed_close_return_bps"] = d.pop("mean_signed_midpoint_bps")
        return d

    def range_report(values):
        return {"scored": len(values), "brier": average([v["brier"] for v in values]),
                "log_loss": average([v["log_loss"] for v in values])}

    performance = []
    for name, values in paired_pnls.items():
        pnl = [v["price_pnl_usd"] for v in values]
        performance.append({"system": name, "paired_cases": len(values), "gross_price_pnl_usd": sum(pnl),
            "all_request_api_usd": costs.get(name, 0),
            # All request expenses are charged, including failed/unpaired cases.
            "paired_price_pnl_less_all_api_usd": sum(pnl) - costs.get(name, 0),
            "hypothetical_11bp_less_all_api_usd": sum(v["with_11bp_round_trip_usd"] for v in values) - costs.get(name, 0) + sum((responses.get((c["case"], name), {}).get("api_cost_usd") or 0) for c in case_rows if c["paired_valid"]),
            "hypothetical_20bp_less_all_api_usd": sum(v["with_20bp_round_trip_usd"] for v in values) - costs.get(name, 0) + sum((responses.get((c["case"], name), {}).get("api_cost_usd") or 0) for c in case_rows if c["paired_valid"]),
            "gross_win_count": sum(v > 0 for v in pnl), "gross_loss_count": sum(v < 0 for v in pnl),
            "mean_gross_win_usd": average([v for v in pnl if v > 0]), "mean_gross_loss_usd": average([v for v in pnl if v < 0]),
            "executable_net_pnl_usd": None})
    return {"protocol": meta["protocol"], "mode": meta["mode"], "planned": len(plan), "paired_valid": len(deltas),
        "unpaired_or_invalid": len(plan) - len(deltas), "exact_flats_all_cases": sum(r["actual_direction"] == "FLAT" for r in case_rows),
        "direction_all_available": {k: direction_report(v) for k, v in all_rows.items()},
        "direction_same_paired_cohort": {k: direction_report(v) for k, v in paired_rows.items()},
        "range_all_available": {k: range_report(v) for k, v in ranges.items()},
        "range_same_paired_cohort": {k: range_report(v) for k, v in paired_ranges.items()},
        "paired_B_minus_A_signed_bps": blocks(deltas, slots)["utc_day"],
        "paired_B_minus_A_accuracy": blocks(accuracy_deltas, slots)["utc_day"],
        "performance": performance, "api_cost_usd": sum(costs.values()), "api_cost_by_arm_usd": costs,
        "unknown_usage": sum(r.get("api_cost_usd") is None for r in records),
        "response_status_counts": dict(Counter(r["status"] for r in records)),
        "mean_latency_s": average([r["latency_s"] for r in records if r.get("latency_s") is not None]),
        "cases": case_rows, "limitations": ["Candle close returns; no historical order-book execution, spread or funding validation",
            "11/20bp cost totals are hypothetical scenarios, not verified fees or executable net P&L",
            "Historical training contamination cannot be ruled out; dates and price scale are masked",
            "Reference examples do not update Jev weights; no test-label feedback or outcome-dependent example selection",
            "Day block intervals are descriptive, not proof of future profitability"]}
