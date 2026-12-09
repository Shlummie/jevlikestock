from __future__ import annotations
import json
import math
import time
import httpx
from .config import HORIZONS, LABELS, DIRECTION_LABELS, canonical
from .jev_v3 import questions as cost_aware_questions

ENDPOINT = "https://api.typesafe.ai/v1/systemone"


def questions():
    return {**cost_aware_questions(), **{f"direction_{h}s": {
        "type": "choice",
        "instructions": (
            f"Using only this received snapshot, make a forced UP or DOWN directional forecast for "
            f"the BTC perpetual midpoint over a {h}-second horizon: compare its expected level at "
            f"`forecast_deadlines_unix_ms.{h}` to `mid_usd` at `snapshot_unix_ms`. Use the book, "
            "flow, returns, volatility and `technical_indicators.rsi` and `technical_indicators.macd`; "
            "the indicator periods and 1-minute candle age are provided. Choose the more plausible "
            "direction even with weak evidence or a small expected move. This question forecasts "
            "raw price direction only. Do not require the move to cover fees, spread, slippage, "
            "funding or API costs, and do not answer whether a trade is profitable. There is no "
            "abstention option in this experiment. If the two directions are exactly tied, choose "
            "UP as the declared tie-break while retaining the uncertainty in the probabilities. "
            "The application separately charges all trading and API costs to the paper result."
        ),
        "criteria": {
            "UP": f"An upward midpoint move over the next {h} seconds is the better directional forecast, even if too small to cover costs; also the declared exact-tie selection.",
            "DOWN": f"A downward midpoint move over the next {h} seconds is the better directional forecast, even if too small to cover costs."
        }
    } for h in HORIZONS}}


def payload(config, snapshot):
    return {"model": config.model, "state": canonical(snapshot), "questions": questions()}


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def usage_from(raw):
    usage = raw.get("usage") if isinstance(raw, dict) else None
    if not isinstance(usage, dict):
        return None
    # Preserve missing usage as unknown, even if output pricing is zero.
    if not all(isinstance(usage.get(k), int) and not isinstance(usage[k], bool) and usage[k] >= 0
               for k in ("input_tokens", "output_tokens")):
        return None
    return {k: usage[k] for k in ("input_tokens", "output_tokens")}


def validate(raw):
    if not isinstance(raw, dict) or not isinstance(raw.get("model"), str) or not raw["model"]:
        raise ValueError("Missing returned model identifier")
    answers = raw.get("answers")
    expected = {f"{group}_{h}s" for group in ("action", "direction") for h in HORIZONS}
    if not isinstance(answers, dict) or set(answers) != expected:
        raise ValueError("Expected five cost-aware and five direction-only answers")
    for key, a in answers.items():
        labels = DIRECTION_LABELS if key.startswith("direction_") else LABELS
        if not isinstance(a, dict) or a.get("type") != "choice" or a.get("choice") not in labels:
            raise ValueError(f"Invalid Choice answer: {key}")
        p = a.get("probabilities")
        if not isinstance(p, dict) or set(p) != set(labels):
            raise ValueError(f"Invalid labels: {key}")
        # Live two-decimal probabilities sometimes sum to 0.99. Preserve raw
        # values; accept only the possible quantization error of the label count.
        rounded = all(number(v) and abs(v * 100 - round(v * 100)) < 1e-8 for v in p.values())
        tolerance = len(labels) * .005 + 1e-9 if rounded else 1e-4
        if not all(number(v) and 0 <= v <= 1 for v in p.values()) or abs(sum(p.values()) - 1) > tolerance:
            raise ValueError(f"Invalid distribution: {key}")
        if p[a["choice"]] + 1e-8 < max(p.values()):
            raise ValueError(f"Selected label is not a probability maximum: {key}")
        if not number(a.get("confidence")) or not 0 <= a["confidence"] <= 1:
            raise ValueError(f"Invalid returned confidence: {key}")
    if "usage" in raw and usage_from(raw) is None:
        raise ValueError("Malformed numeric usage")
    return answers


async def call_once(client, key, request, timeout, redactor):
    """Exactly one HTTP attempt. Retry scheduling belongs to the single engine."""
    try:
        r = await client.post(ENDPOINT, json=request,
                              headers={"Authorization": f"Bearer {key}"}, timeout=timeout)
        received_mono, received_wall = time.monotonic(), time.time()
        body = redactor.text(r.text)
        try:
            raw = json.loads(body)
        except (ValueError, TypeError):
            raw = None
        try:
            backoff = max(0.0, min(8.0, float(r.headers.get("Retry-After", "1"))))
        except ValueError:
            backoff = 1.0
        return {"http_status": r.status_code, "raw_text": body, "raw": raw,
                "error": None if r.status_code == 200 else f"HTTP {r.status_code}",
                "retry_after_s": backoff, "received_mono": received_mono, "received_wall": received_wall}
    except httpx.TimeoutException:
        return {"http_status": None, "raw_text": None, "raw": None, "error": "Request timeout"}
    except httpx.HTTPError:
        # Exception strings can contain sensitive request headers or proxy URLs.
        return {"http_status": None, "raw_text": None, "raw": None, "error": "HTTP connection failure"}
