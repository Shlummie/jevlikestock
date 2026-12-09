"""Frozen pre-horizon validation, for exact replay of version 1 sessions."""
import math
from .config_v1 import HORIZONS, LABELS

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
        if not all(number(v) and 0 <= v <= 1 for v in p.values()) or abs(sum(p.values()) - 1) > 1e-4:
            raise ValueError(f"Invalid distribution: {key}")
        if p[a["choice"]] + 1e-8 < max(p.values()):
            raise ValueError(f"Selected label is not a probability maximum: {key}")
        if not number(a.get("confidence")) or not 0 <= a["confidence"] <= 1:
            raise ValueError(f"Invalid returned confidence: {key}")
    if "usage" in raw and usage_from(raw) is None:
        raise ValueError("Malformed numeric usage")
    return answers


