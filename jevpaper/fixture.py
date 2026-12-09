"""Explicit synthetic market and mock answers. Never used as a live fallback."""
import math
from .config import HORIZONS, LABELS


def candle_fixture(wall, bars=250):
    """Clearly synthetic minute closes, consistent across consecutive windows."""
    boundary = int(wall // 60) * 60000
    return [{"t": t, "T": t + 59999, "s": "BTC", "i": "1m",
             "c": 65000 + 45 * math.sin((t // 60000) / 9) + 18 * math.sin((t // 60000) / 2.3)}
            for t in range(boundary - bars * 60000, boundary, 60000)]


def market_message(step, wall):
    mid = 65000 + 45 * math.sin(step / 9) + 18 * math.sin(step / 2.3)
    return {"channel": "l2Book", "data": {"coin": "BTC", "time": int(wall * 1000),
        "levels": [[{"px": str(round(mid - 1 - i * 2, 2)), "sz": "0.07", "n": 3} for i in range(20)],
                   [{"px": str(round(mid + 1 + i * 2, 2)), "sz": "0.06", "n": 3} for i in range(20)]]}}


def legacy_answer(index, choice=None):
    chosen = choice or ("LONG", "NO_TRADE", "SHORT", "NO_TRADE")[(index // 10) % 4]
    return {"model": "DEMO FIXTURE - mocked Jev schema", "answers": {
        f"action_{h}s": {"type": "choice", "choice": chosen, "confidence": .7,
                          "probabilities": {v: .8 if v == chosen else .1 for v in LABELS}}
        for h in HORIZONS}, "usage": {"input_tokens": 1400, "output_tokens": 240}}


def answer(index, choice=None, direction=None):
    raw = legacy_answer(index, choice)
    chosen = direction or ("UP" if index % 2 == 0 else "DOWN")
    raw["answers"].update({f"direction_{h}s": {"type": "choice", "choice": chosen,
        "confidence": .6, "probabilities": {label: .8 if label == chosen else .2 for label in ("UP", "DOWN")}}
        for h in HORIZONS})
    return raw


def funding_fixture(book, wall):
    data = book["data"]
    oracle = (float(data["levels"][0][0]["px"]) + float(data["levels"][1][0]["px"])) / 2
    context = {"channel": "activeAssetCtx", "data": {"coin": "BTC", "ctx": {"oraclePx": str(oracle), "funding": "0"}}}
    # Zero funding here is an explicit synthetic fixture value, never a live fallback.
    settled_hour = int((wall - .05) // 3600) * 3600000 + 50
    return context, {"rates": [{"time": settled_hour, "fundingRate": 0.0}]}
