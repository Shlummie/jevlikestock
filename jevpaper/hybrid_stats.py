"""Score both held-out months together, after all attempts and model freezing."""
from collections import Counter
import csv
import io
import numpy as np

from .config import digest
from .hybrid_data import STAGES, outcome
from .hybrid_model import decision, predict, vector

SYSTEMS = ("A", "B", "momentum", "cash")


def block_difference(values, days):
    values = np.asarray(values, dtype=float)
    unique, codes = np.unique(days, return_inverse=True)
    result = {"mean_usd_per_scheduled_case": float(values.mean()), "total_difference_usd": float(values.sum()),
              "scheduled_cases": len(values), "utc_days": len(unique), "interval_95": None,
              "method": "5000 whole-UTC-day bootstrap samples; seed 20260921; descriptive percentile interval"}
    if len(unique) >= 5:
        sums = np.bincount(codes, weights=values)
        counts = np.bincount(codes)
        rng = np.random.default_rng(20260921)
        picks = rng.integers(0, len(unique), size=(5000, len(unique)))
        samples = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
        result["interval_95"] = np.quantile(samples, [.025, .975]).tolist()
    return result


def performance(rows, system):
    gross = [r[system + "_gross_usd"] for r in rows]
    net11 = [r[system + "_net11_usd"] for r in rows]
    net20 = [r[system + "_net20_usd"] for r in rows]
    cumulative = np.r_[0., np.cumsum(net11)]
    cumulative20 = np.r_[0., np.cumsum(net20)]
    trades = sum(r[system + "_sign"] != 0 for r in rows)
    return {"system": system, "scheduled_cases": len(rows), "trades": trades,
            "trade_coverage": trades / len(rows) if rows else 0,
            "gross_price_pnl_usd": float(sum(gross)),
            "test_api_usd": float(sum(r["api_cost_usd"] for r in rows)) if system == "B" else 0.,
            "hypothetical_net_11bp_usd": float(sum(net11)), "hypothetical_net_20bp_usd": float(sum(net20)),
            "max_drawdown_11bp_usd": float(np.max(np.maximum.accumulate(cumulative) - cumulative)),
            "max_drawdown_20bp_usd": float(np.max(np.maximum.accumulate(cumulative20) - cumulative20)),
            "executable_net_pnl_usd": None}


def evaluate(plan, bars, responses, frozen, metadata):
    if frozen is None or frozen["hash"] != digest({k: v for k, v in frozen.items() if k != "hash"}):
        raise ValueError("Verified frozen models required")
    if any(c["number"] not in responses for c in plan):
        raise ValueError("All scheduled attempts must finish before scores are revealed")
    if any(r.get("api_cost_usd") is None for r in responses.values()):
        raise ValueError("Cannot claim net arithmetic with unknown API costs")
    costs = {stage: sum(responses[c["number"]]["api_cost_usd"] for c in plan if c["stage"] == stage) for stage in STAGES}
    cases = []
    for case in plan:
        if case["stage"] != "test": continue
        record = responses[case["number"]]
        label = outcome(bars, case["cutoff_unix_ms"])
        row = {"case": case["number"], "day": case["day"], "month": case["day"][:7],
               "cutoff_unix_ms": case["cutoff_unix_ms"], "return_bps": label["return_bps"],
               "actual_direction": label["direction"], "actual_bucket": label["bucket"],
               "response_status": record["status"], "api_cost_usd": record["api_cost_usd"]}
        for arm in ("A", "B"):
            xs = vector(case, arm, record)
            model = frozen["selected"][arm]
            predicted = predict(model["model"], xs) if xs is not None else None
            row[arm + "_forecast_bps"] = predicted
            row[arm + "_sign"] = decision(predicted, model["threshold_bps"])
        past = case["features"]["return_60m_bps"]
        row["momentum_sign"] = 1 if past > 0 else -1 if past < 0 else 0
        row["cash_sign"] = 0
        row["paired_valid_forecasts"] = row["A_forecast_bps"] is not None and row["B_forecast_bps"] is not None
        for name in SYSTEMS:
            sign = row[name + "_sign"]
            gross = .1 * sign * label["return_bps"]
            api = record["api_cost_usd"] if name == "B" else 0.
            row[name + "_gross_usd"] = gross
            row[name + "_net11_usd"] = gross - (1.1 if sign else 0) - api
            row[name + "_net20_usd"] = gross - (2.0 if sign else 0) - api
        cases.append(row)
    if not cases: raise ValueError("No held-out cases")
    monthly = {month: [performance([r for r in cases if r["month"] == month], name) for name in SYSTEMS]
               for month in sorted({r["month"] for r in cases})}
    valid_by_month = {month: sum(r["response_status"] == "valid" for r in cases if r["month"] == month) /
                      sum(r["month"] == month for r in cases) for month in monthly}
    adequate = all(v >= .95 for v in valid_by_month.values())
    totals = [performance(cases, name) for name in SYSTEMS]
    by_name = {r["system"]: r for r in totals}
    paired = {"B_minus_" + other: block_difference([r["B_net11_usd"] - r[other + "_net11_usd"] for r in cases], [r["day"] for r in cases])
              for other in ("A", "momentum", "cash")}
    paired20 = {"B_minus_" + other: block_difference([r["B_net20_usd"] - r[other + "_net20_usd"] for r in cases], [r["day"] for r in cases])
                for other in ("A", "momentum", "cash")}
    forecast_metrics = {}
    common = [r for r in cases if r["paired_valid_forecasts"]]
    nonflat = [r for r in common if r["actual_direction"] != "FLAT"]
    for arm in ("A", "B"):
        errors = [r[arm + "_forecast_bps"] - r["return_bps"] for r in common]
        correct = lambda r: ("UP" if r[arm + "_forecast_bps"] >= 0 else "DOWN") == r["actual_direction"]
        recalls = {label: [correct(r) for r in nonflat if r["actual_direction"] == label] for label in ("UP", "DOWN")}
        recall_means = {k: float(np.mean(v)) if v else None for k, v in recalls.items()}
        forecast_metrics[arm] = {"paired_valid_cases": len(common), "nonflat_denominator": len(nonflat),
            "exact_flats": len(common) - len(nonflat), "mae_bps": float(np.mean(np.abs(errors))) if errors else None,
            "rmse_bps": float(np.sqrt(np.mean(np.square(errors)))) if errors else None,
            "accuracy_nonflat": float(np.mean([correct(r) for r in nonflat])) if nonflat else None,
            "recall": recall_means, "balanced_accuracy": float(np.mean(list(recall_means.values()))) if all(v is not None for v in recall_means.values()) else None}
    interval = paired["B_minus_A"]["interval_95"]
    added = metadata["mode"] == "LIVE" and adequate and interval is not None and interval[0] > 0
    positive_months = all(next(p for p in values if p["system"] == "B")["hypothetical_net_11bp_usd"] > 0 for values in monthly.values())
    promising = added and positive_months and by_name["B"]["hypothetical_net_11bp_usd"] > max(0, by_name["momentum"]["hypothetical_net_11bp_usd"])
    interval20 = paired20["B_minus_A"]["interval_95"]
    added20 = metadata["mode"] == "LIVE" and adequate and interval20 is not None and interval20[0] > 0
    positive20 = all(next(p for p in values if p["system"] == "B")["hypothetical_net_20bp_usd"] > 0 for values in monthly.values())
    promising20 = added20 and positive20 and by_name["B"]["hypothetical_net_20bp_usd"] > max(0, by_name["momentum"]["hypothetical_net_20bp_usd"])
    return {"protocol": metadata["protocol"], "study_id": metadata["id"], "mode": metadata["mode"],
            "frozen_models_hash": frozen["hash"], "source_plan_hash": metadata["plan_hash"],
            "performance": totals, "monthly": monthly, "paired_net_11bp_differences": paired,
            "paired_net_20bp_differences": paired20,
            "cost_scenario_conclusions": {"11bp": {"evidence_jev_adds_value": added, "promising": promising},
                                          "20bp": {"evidence_jev_adds_value": added20, "promising": promising20}},
            "forecast_metrics_same_valid_cohort": forecast_metrics, "valid_response_fraction_by_test_month": valid_by_month,
            "response_status_counts": dict(Counter(r["response_status"] for r in cases)),
            "conclusion": {"coverage_sufficient": adequate, "evidence_jev_adds_value": added,
                "cost_scenario_promising": promising, "executable_profit_established": False,
                "label": "DEMO FIXTURE — not Jev performance" if metadata["mode"] != "LIVE" else
                    "Inconclusive: a test month has less than 95% valid responses" if not adequate else
                    "Promising under the stated cost scenario; execution not established" if promising else
                    "Evidence of incremental value, but all profitability conditions were not met" if added else
                    "No convincing evidence that Jev improved the trained baseline"},
            "api_cost_by_stage_usd": costs, "total_api_cost_usd": sum(costs.values()),
            "research_api_cost_usd": costs["training"] + costs["development"],
            "B_net_11bp_including_research_api_usd": by_name["B"]["hypothetical_net_11bp_usd"] - costs["training"] - costs["development"],
            "B_net_20bp_including_research_api_usd": by_name["B"]["hypothetical_net_20bp_usd"] - costs["training"] - costs["development"],
            "unknown_api_costs": 0, "cases": cases,
            "limitations": ["Fixed $1000 one-hour positions close and reopen each hour; no position netting or compounding",
                "11/20bp costs are assumed round-trip scenarios; no spread, order-book fills, funding or FX reconstruction",
                "API charges include invalid and skipped predictions; research expense is separate from test-month totals",
                "UTC-day intervals are descriptive; market dependence may extend across days",
                "Historical provider pretraining exposure cannot be ruled out; September was already development data"]}


def results_csv(report):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(report["cases"][0]))
    writer.writeheader(); writer.writerows(report["cases"])
    return output.getvalue()
