"""Operational diagnostics; never modify recorded strategy rules or outcomes."""
from collections import deque
import math
import statistics


class FeedClock:
    """Observe even rejected L2 timestamps so a clock mismatch stays visible."""
    def __init__(self):
        self.samples = deque(maxlen=40)

    def observe(self, data, at, wall):
        try:
            stamp = float(data["time"]) / 1000
            if data.get("coin") != "BTC" or not math.isfinite(stamp) or stamp <= 0:
                return
            self.samples.append((at, stamp - wall))
        except (ValueError, TypeError, KeyError, OverflowError):
            return

    def snapshot(self, at, cfg):
        recent = [s for s in self.samples if 0 <= at - s[0] <= 5]
        if not recent:
            return {"status": "unknown", "blocks_start": False, "message": "Waiting for a fresh exchange timestamp."}
        ahead = statistics.median(s[1] for s in recent)
        blocked = ahead > cfg.clock_skew_allowance_s or ahead < -cfg.max_exchange_lag_s
        message = (f"Exchange timestamps are {ahead:.2f}s ahead of this computer; the allowed clock difference is {cfg.clock_skew_allowance_s:g}s. Synchronize Windows time before starting."
                   if ahead > cfg.clock_skew_allowance_s else
                   f"Exchange data is {-ahead:.2f}s behind this computer; the maximum allowed lag is {cfg.max_exchange_lag_s:g}s. Check the clock and data connection before starting."
                   if blocked else f"Exchange clock check passed ({ahead:+.2f}s versus this computer).")
        return {"status": "blocked" if blocked else "ready", "blocks_start": blocked,
                "exchange_ahead_s": ahead, "sample_count": len(recent), "message": message}


def assess_run(view):
    """Distinguish an elapsed timer from a strategy comparison with evidence."""
    active = view.get("status") in ("running", "stopping")
    requests = view.get("requests", 0)
    answers = bool(view.get("latest_answers"))
    if not view.get("session_id"):
        return {"status": "not_started", "label": "Ready", "message": "", "usable": False}
    if not active and requests == 0:
        return {"status": "no_model_requests", "label": "No usable results", "usable": False,
                "message": f"No Jev requests were sent. {view.get('skipped', 0)} scheduled batches were skipped. The strategies were not evaluated; zero trades is not a model decision."}
    if not active and requests and not answers:
        return {"status": "no_valid_model_response", "label": "Model unavailable", "usable": False,
                "message": "Requests were sent, but no valid Jev answers were recorded. Model-dependent results are unavailable; recorded costs and any deterministic control trades are retained."}
    if active and not requests:
        return {"status": "warming_up", "label": view.get("phase", "Warm-up"), "usable": False,
                "message": "No model requests yet. " + view.get("reason", "Waiting for usable market data.")}
    return {"status": "evaluated" if answers else "awaiting_response", "usable": answers,
            "label": view.get("phase", "Running") if active else view.get("completion", view.get("status", "Saved")).capitalize(),
            "message": ""}
