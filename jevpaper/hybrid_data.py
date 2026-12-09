"""Versioned one-hour study: causal inputs, fixed schedule, no inference on prepare."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import math
import json
import shutil

from .config import ROOT, canonical, digest
from .diagnostic import MODEL, endpoint_return
from .historical_data import (FEATURES, MINUTE, VENUE, current_state, ensure_archive,
                              features, parse_archive, utc_ms, validate_rows, window)

PROTOCOL = "jev-btc-hourly-ridge-ablation-v2"
HOUR = 60 * MINUTE
BUCKETS = ("DOWN_LARGE", "DOWN_MEDIUM", "DOWN_SMALL", "SIDEWAYS", "UP_SMALL", "UP_MEDIUM", "UP_LARGE")
ALPHAS = (1.0, 10.0, 100.0, 1000.0)
THRESHOLDS = (11.0, 16.0, 21.0, 31.0, 51.0, None)
STAGES = ("training", "development", "test")
LIVE_DATES = ("2025-07-01", "2025-09-01", "2025-10-01", "2025-12-01")


@dataclass(frozen=True)
class HybridConfig:
    training_start: str = LIVE_DATES[0]
    development_start: str = LIVE_DATES[1]
    test_start: str = LIVE_DATES[2]
    test_end_exclusive: str = LIVE_DATES[3]
    model: str = MODEL
    max_api_usd: float = 10.0
    input_usd_per_million: float = .042
    output_usd_per_million: float = 0.0
    requests_per_second: float = 10.0
    max_inflight: int = 20
    tokens_per_second: int = 250000
    timeout_s: float = 20.0

    def __post_init__(self):
        a, b, c, d = self.boundaries
        if any(t % HOUR for t in (a, b, c, d)) or not a + 6 * HOUR < b < c < d:
            raise ValueError("Ordered UTC hour boundaries and training warmup required")
        if min(c - b, d - c) < 2 * HOUR:
            raise ValueError("Each subsequent stage needs at least two hours")
        if self.model != MODEL or self.input_usd_per_million != .042 or self.output_usd_per_million != 0:
            raise ValueError("Model or pricing changes require a new protocol")
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in
               (self.max_api_usd, self.requests_per_second, self.timeout_s, self.tokens_per_second)):
            raise ValueError("Positive finite budget, rate and timeout required")
        if isinstance(self.max_inflight, bool) or not isinstance(self.max_inflight, int) or not 1 <= self.max_inflight <= 20:
            raise ValueError("Concurrency must be an integer from 1 to 20")
        if self.max_api_usd > 10 or self.requests_per_second > 10 or self.tokens_per_second > 250000 or self.timeout_s > 60:
            raise ValueError("Protocol caps are $10 estimated, ten requests/sec, 250000 tokens/sec and 60s timeout")

    @property
    def boundaries(self):
        return tuple(utc_ms(v) for v in (self.training_start, self.development_start,
                                       self.test_start, self.test_end_exclusive))

    def validate_mode(self, mode):
        if mode not in ("LIVE", "DEMO FIXTURE"):
            raise ValueError("Unknown decision source")
        if mode == "LIVE" and tuple(asdict(self)[k] for k in
                ("training_start", "development_start", "test_start", "test_end_exclusive")) != LIVE_DATES:
            raise ValueError("Real inference is restricted to the fixed July-November 2025 study")


def schedule(cfg):
    start, development, test, end = cfg.boundaries
    result = []
    for cutoff in range(start, end, HOUR):
        stage = "training" if cutoff < development else "development" if cutoff < test else "test"
        boundary = development if stage == "training" else test if stage == "development" else end
        if cutoff - start < 250 * MINUTE or cutoff + HOUR > boundary - (HOUR if stage != "test" else 0):
            continue
        result.append({"number": len(result) + 1, "stage": stage, "cutoff_unix_ms": cutoff,
                       "day": datetime.fromtimestamp(cutoff / 1000, timezone.utc).date().isoformat()})
    if any(not any(c["stage"] == s for c in result) for s in STAGES):
        raise ValueError("Every stage needs scheduled cases")
    return result


def bucket(value):
    if not math.isfinite(value):
        raise ValueError("Finite return required")
    if value < -50: return BUCKETS[0]
    if value < -25: return BUCKETS[1]
    if value < -10: return BUCKETS[2]
    if value <= 10: return BUCKETS[3]
    if value <= 25: return BUCKETS[4]
    if value <= 50: return BUCKETS[5]
    return BUCKETS[6]


def outcome(rows, cutoff):
    index = (cutoff - rows[0][0]) // MINUTE
    if cutoff % MINUTE or index < 1 or index + 60 > len(rows):
        raise ValueError("One-hour endpoint outside frozen candles")
    r = endpoint_return(rows[index - 1][5], rows[index + 59][5])
    return {"return_bps": r, "direction": "UP" if r > 0 else "DOWN" if r < 0 else "FLAT",
            "bucket": bucket(r), "endpoint_unix_ms": cutoff + HOUR}


def questions():
    common = ("Use only current_history and causal_features. Each candle is completed at or before "
              "cutoff_minute=0. Forecast the endpoint last-trade close at forecast_deadline_minute=60, "
              "not an intraperiod extreme. Prices are normalized to last_close_index=100; dates and "
              "absolute prices are withheld. Forecast price outcomes before costs, and express uncertainty "
              "through the probabilities. No future candles, previous predictions or known outcomes are supplied. ")
    return {
        "direction_3600s": {"type": "choice", "instructions": common +
            "Choose whether the close sixty minutes later is above or below the cutoff close. Choose UP on an exact probability tie.",
            "criteria": {"DOWN": "The close sixty minutes later is below the cutoff close.",
                         "UP": "The close sixty minutes later is above the cutoff close; declared exact-tie selection."}},
        "return_bucket_3600s": {"type": "choice", "instructions": common +
            "Forecast r=10000*(future_close_index/100-1) in basis points. SIDEWAYS is a small endpoint move, not uncertainty.",
            "criteria": dict(zip(BUCKETS, ("r < -50 bp", "-50 <= r < -25 bp", "-25 <= r < -10 bp",
                                          "-10 <= r <= 10 bp", "10 < r <= 25 bp", "25 < r <= 50 bp", "r > 50 bp")))}}


def request_for(case, rows, cfg):
    history = window(rows, case["cutoff_unix_ms"])
    f = features(history)
    state = current_state(history, f)
    state["forecast_deadline_minute"] = 60
    return {"model": cfg.model, "state": canonical(state), "questions": questions()}


def build_plan(rows, cfg):
    validate_rows(rows)
    if rows[0][0] != cfg.boundaries[0] or rows[-1][1] + 1 != cfg.boundaries[-1]:
        raise ValueError("Candles must exactly cover the frozen dates")
    plan = []
    for slot in schedule(cfg):
        request = request_for(slot, rows, cfg)
        state = json.loads(request["state"])
        reserve_tokens = len(canonical(request).encode()) + 10000
        plan.append({**slot, "features": state["causal_features"],
                     "history_first_unix_ms": slot["cutoff_unix_ms"] - 250 * MINUTE,
                     "history_last_close_unix_ms": slot["cutoff_unix_ms"] - 1,
                     "request_hash": digest(request),
                     "reserve_tokens": reserve_tokens,
                     "reserve_usd": reserve_tokens * cfg.input_usd_per_million / 1e6,
                     "request": request})
    return plan


def fetch_dataset(cfg, folder):
    """Reuse verified public archives, never change the old study cache."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    cursor = datetime.fromisoformat(cfg.training_start)
    end = datetime.fromisoformat(cfg.test_end_exclusive)
    if cursor.day != 1 or end.day != 1:
        raise ValueError("Archive preparation uses complete calendar months")
    bars, manifest = [], []
    while cursor < end:
        month = cursor.strftime("%Y-%m")
        name = f"BTCUSDT-1m-{month}.zip"
        for suffix in ("", ".CHECKSUM"):
            old = ROOT / "data" / "historical" / "archives" / (name + suffix)
            if old.exists() and not (folder / (name + suffix)).exists():
                shutil.copyfile(old, folder / (name + suffix))
        path, receipt = ensure_archive(folder, month)
        bars.extend(parse_archive(path)); manifest.append(receipt)
        cursor = cursor.replace(year=cursor.year + 1, month=1) if cursor.month == 12 else cursor.replace(month=cursor.month + 1)
    validate_rows(bars)
    if bars[0][0] != cfg.boundaries[0] or bars[-1][1] + 1 != cfg.boundaries[-1]:
        raise ValueError("Incomplete historical coverage")
    return bars, manifest


def validate_answer(raw):
    """Both distributions are essential learned-model inputs; preserve rounded raw values."""
    if not isinstance(raw, dict) or raw.get("model") != MODEL:
        raise ValueError("Returned model mismatch")
    source = raw.get("answers")
    if not isinstance(source, dict) or set(source) != set(questions()):
        raise ValueError("Both one-hour answers required")
    answers = {}
    for key, labels in (("direction_3600s", ("DOWN", "UP")), ("return_bucket_3600s", BUCKETS)):
        a = source[key]
        if not isinstance(a, dict) or a.get("type") != "choice" or a.get("choice") not in labels:
            raise ValueError("Malformed Choice answer")
        p = a.get("probabilities")
        number = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
        if not isinstance(p, dict) or set(p) != set(labels) or any(not number(v) or not 0 <= v <= 1 for v in p.values()):
            raise ValueError("Malformed probabilities")
        rounded = all(abs(v * 100 - round(v * 100)) < 1e-8 for v in p.values())
        tolerance = len(labels) * .005 + 1e-9 if rounded else 1e-4
        total = sum(p.values())
        if total <= 0 or abs(total - 1) > tolerance or p[a["choice"]] + 1e-8 < max(p.values()):
            raise ValueError("Invalid probability sum or selected maximum")
        if not number(a.get("confidence")) or not 0 <= a["confidence"] <= 1:
            raise ValueError("Malformed confidence")
        answers[key] = {**a, "probability_sum_as_returned": total,
                        "scoring_probabilities": {k: p[k] / total for k in labels}}
    return answers


def fixture_response(case):
    """A deterministic synthetic provider, using only causal input and no labels."""
    direction = "UP" if (case["features"]["return_60m_bps"] or 0) >= 0 else "DOWN"
    p = {"UP": .65 if direction == "UP" else .35, "DOWN": .65 if direction == "DOWN" else .35}
    ranges = {k: .05 for k in BUCKETS}; ranges["SIDEWAYS"] = .70
    return {"model": MODEL, "usage": {"input_tokens": 1000, "output_tokens": 100}, "answers": {
        "direction_3600s": {"type": "choice", "choice": direction, "confidence": .3, "probabilities": p},
        "return_bucket_3600s": {"type": "choice", "choice": "SIDEWAYS", "confidence": .65, "probabilities": ranges}}}


def specification():
    return {"protocol": PROTOCOL, "venue": VENUE, "model": MODEL, "questions": questions(),
        "schedule": "Hourly UTC, July-November 2025; past 250 minutes; one-hour endpoint, one-hour purge before each earlier split",
        "counts": {"training": 1482, "development": 719, "test": 1464},
        "features_A": list(FEATURES), "features_B_extra": ["p_UP", *["p_" + k for k in BUCKETS]],
        "learner": "Training-only median imputation, population standardization; unpenalized intercept; NumPy SVD ridge",
        "alphas": ALPHAS, "thresholds_bps": THRESHOLDS,
        "selection": "September 11bp net arithmetic including all applicable API; ties within $1e-9: fewer trades, larger alpha, larger threshold (cash first)",
        "costs": "$1000 fixed exposure, no compounding; hypothetical 11/20bp round trip; all inference charged once to B; research expense separated",
        "dispatch": "Up to 10 requests/sec and 20 in flight; rolling 250000 tokens/sec estimate, reconciled with returned usage; reserve every outstanding expense",
        "limits": ["Candle-close arithmetic, not executable profit; no spread/fill/funding reconstruction",
                   "September is development; October-November never used for fitting or selection",
                   "No Jev weight training; provider pretraining exposure cannot be ruled out",
                   "Estimated $10 cap is not a provider billing guarantee; no retries or automatic restart"],
        "sources": ["https://docs.typesafe.ai/models", "https://docs.typesafe.ai/api",
                    "https://docs.typesafe.ai/cookbooks/autoresearch_feature_discovery",
                    "https://github.com/binance/binance-public-data"]}
