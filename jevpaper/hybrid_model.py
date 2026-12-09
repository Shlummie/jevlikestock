"""Small deterministic regressions; fitting never accepts test-stage rows."""
from __future__ import annotations

import math
import numpy as np
from .config import digest
from .hybrid_data import ALPHAS, BUCKETS, FEATURES, THRESHOLDS, outcome


def feature_order(arm):
    return list(FEATURES) + (["p_UP", *["p_" + b for b in BUCKETS]] if arm == "B" else [])


def vector(case, arm, response=None):
    xs = [case["features"][k] for k in FEATURES]
    if arm == "B":
        if not response or response.get("status") != "valid":
            return None
        a = response["answers"]
        xs += [a["direction_3600s"]["scoring_probabilities"]["UP"]]
        xs += [a["return_bucket_3600s"]["scoring_probabilities"][k] for k in BUCKETS]
    return xs


def fit_ridge(x, y, alpha, names):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 2 or len(x) < 2 or len(y) != len(x) or x.shape[1] != len(names) or not np.isfinite(y).all():
        raise ValueError("Invalid training matrix")
    if np.isinf(x).any() or alpha not in ALPHAS:
        raise ValueError("Invalid feature or regularization")
    # Entirely missing columns use a deterministic zero, not later-stage observations.
    medians = np.array([np.median(col[np.isfinite(col)]) if np.isfinite(col).any() else 0 for col in x.T])
    imputed = np.where(np.isnan(x), medians, x)
    means, scales = imputed.mean(axis=0), imputed.std(axis=0)
    scales[scales < 1e-12] = 1.0
    z = (imputed - means) / scales
    intercept = float(y.mean())
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    coefficients = vt.T @ ((s / (s * s + alpha)) * (u.T @ (y - intercept)))
    result = {"alpha": alpha, "feature_order": names, "medians": medians.tolist(), "means": means.tolist(),
              "scales": scales.tolist(), "coefficients": coefficients.tolist(), "intercept": intercept,
              "training_rows": len(y), "training_matrix_hash": digest({"x": x_to_json(x), "y": y.tolist()})}
    result["hash"] = digest(result)
    return result


def x_to_json(x):
    return [[float(v) if np.isfinite(v) else None for v in row] for row in x]


def predict(model, xs):
    if model["hash"] != digest({k: v for k, v in model.items() if k != "hash"}):
        raise ValueError("Model parameters changed")
    x = np.asarray(xs, dtype=float)
    if x.shape != (len(model["feature_order"]),) or np.isinf(x).any():
        raise ValueError("Model feature shape or values invalid")
    x = np.where(np.isnan(x), model["medians"], x)
    y = float(((x - model["means"]) / model["scales"]) @ model["coefficients"] + model["intercept"])
    if not math.isfinite(y):
        raise ValueError("Nonfinite model forecast")
    return y


def decision(prediction, threshold):
    if threshold is None or prediction is None or abs(prediction) <= threshold:
        return 0
    return 1 if prediction > 0 else -1


def valid_fraction(plan, responses):
    return sum(responses.get(c["number"], {}).get("status") == "valid" for c in plan) / len(plan) if plan else 0


def fit_candidates(plan, bars, responses):
    training = [c for c in plan if c["stage"] == "training"]
    if valid_fraction(training, responses) < .95:
        raise ValueError("Fewer than 95% valid training responses")
    common = [c for c in training if responses.get(c["number"], {}).get("status") == "valid"]
    y = [outcome(bars, c["cutoff_unix_ms"])["return_bps"] for c in common]
    models = {}
    for arm in ("A", "B"):
        x = [vector(c, arm, responses[c["number"]]) for c in common]
        models[arm] = [fit_ridge(x, y, alpha, feature_order(arm)) for alpha in ALPHAS]
    result = {"models": models, "common_training_case_numbers": [c["number"] for c in common],
              "training_valid_fraction": len(common) / len(training)}
    result["hash"] = digest(result)
    return result


def select_models(plan, bars, responses, candidates):
    if candidates["hash"] != digest({k: v for k, v in candidates.items() if k != "hash"}):
        raise ValueError("Training candidates changed")
    development = [c for c in plan if c["stage"] == "development"]
    if valid_fraction(development, responses) < .95:
        raise ValueError("Fewer than 95% valid development responses")
    chosen, comparisons = {}, []
    for arm in ("A", "B"):
        best = None
        for model in candidates["models"][arm]:
            forecasts = []
            for case in development:
                xs = vector(case, arm, responses.get(case["number"]))
                forecasts.append(predict(model, xs) if xs is not None else None)
            for threshold in THRESHOLDS:
                gross, trades = 0.0, 0
                for case, forecast in zip(development, forecasts):
                    sign = decision(forecast, threshold)
                    gross += .1 * sign * outcome(bars, case["cutoff_unix_ms"])["return_bps"]
                    trades += sign != 0
                api = sum(responses[c["number"]]["api_cost_usd"] for c in development) if arm == "B" else 0.0
                row = {"arm": arm, "alpha": model["alpha"], "threshold_bps": threshold,
                       "trades": trades, "gross_price_pnl_usd": gross, "api_cost_usd": api,
                       "hypothetical_net_11bp_usd": gross - 1.1 * trades - api, "model_hash": model["hash"]}
                comparisons.append(row)
                tie = lambda r: (-r["trades"], r["alpha"], math.inf if r["threshold_bps"] is None else r["threshold_bps"])
                if best is None or row["hypothetical_net_11bp_usd"] > best[0]["hypothetical_net_11bp_usd"] + 1e-9 or (
                    abs(row["hypothetical_net_11bp_usd"] - best[0]["hypothetical_net_11bp_usd"]) <= 1e-9 and tie(row) > tie(best[0])):
                    best = (row, model)
        chosen[arm] = {"model": best[1], "threshold_bps": best[0]["threshold_bps"], "development_score": best[0]}
    result = {"selected": chosen, "comparisons": comparisons, "training_hash": candidates["hash"],
              "development_valid_fraction": valid_fraction(development, responses), "refit_on_development": False}
    result["hash"] = digest(result)
    return result
