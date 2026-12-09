from __future__ import annotations
import json
import math
import time
import httpx
from .config_v3 import HORIZONS, LABELS, canonical

ENDPOINT = "https://api.typesafe.ai/v1/systemone"


def questions():
    return {f"action_{h}s": {
        "type": "choice",
        "instructions": (
            f"Using only this received market snapshot, choose LONG, SHORT, or NO_TRADE for BTC "
            f"over a {h}-second horizon. A paper position would submit its exit at "
            f"forecast_deadlines_unix_ms.{h}, exactly snapshot time plus {h} seconds, then incur "
            "the stated order delay and wait for a fresh book. Entry must wait for this API response "
            "and the order delay. Account for entry and exit fees, crossing the book, adverse "
            "slippage, funding where relevant, and time consumed by execution. Choose NO_TRADE "
            "when neither direction has a sufficiently supported positive expected return after costs. "
            "Use `technical_indicators.rsi` and `technical_indicators.macd` as momentum/trend context "
            "alongside the order book, flow and returns. They use completed 1-minute candles, with "
            "the periods, bar age, RSI previous value, MACD signal, histogram and cross stated in "
            "`technical_indicators`. These minute-scale indicators are context for this second-scale "
            "horizon, not automatic trade triggers or proof that transaction costs will be covered."
        ),
        "criteria": {
            "LONG": f"Buy BTC perpetual exposure then sell at the {h}-second deadline; the snapshot supports positive expected net return after all stated trading costs.",
            "SHORT": f"Sell BTC perpetual exposure then buy back at the {h}-second deadline; the snapshot supports positive expected net return after all stated trading costs.",
            "NO_TRADE": "Remain flat. Costs, insufficient remaining time, weak evidence, or uncertainty mean neither direction has sufficiently supported positive expected net return."
        }
    } for h in HORIZONS}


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
    if not isinstance(answers, dict) or set(answers) != {f"action_{h}s" for h in HORIZONS}:
        raise ValueError("Expected exactly five horizon answers")
    for key, a in answers.items():
        if not isinstance(a, dict) or a.get("type") != "choice" or a.get("choice") not in LABELS:
            raise ValueError(f"Invalid Choice answer: {key}")
        p = a.get("probabilities")
        if not isinstance(p, dict) or set(p) != set(LABELS):
            raise ValueError(f"Invalid labels: {key}")
        # Live two-decimal probabilities sometimes sum to 0.99. Preserve raw
        # values; accept only the possible quantization error of three labels.
        rounded = all(number(v) and abs(v * 100 - round(v * 100)) < 1e-8 for v in p.values())
        tolerance = .015000001 if rounded else 1e-4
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
