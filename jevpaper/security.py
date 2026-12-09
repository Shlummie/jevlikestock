"""Credentials stay in HTTP headers, never in the event model."""
from __future__ import annotations
import os
import re
from dotenv import dotenv_values
from .config import ROOT


def read_key():
    return (os.environ.get("TYPESAFE_API_KEY") or
            dotenv_values(ROOT / ".env").get("TYPESAFE_API_KEY") or "").strip()


class Redactor:
    def __init__(self, secret=""):
        self._secret = secret

    def text(self, value):
        value = str(value)
        if self._secret:
            value = value.replace(self._secret, "[REDACTED]")
        value = re.sub(r"(?i)Bearer\s+[^\s\"']+", "Bearer [REDACTED]", value)
        return value

    def clean(self, value):
        if isinstance(value, dict):
            return {k: ("[REDACTED]" if re.search(r"(?i)api.?key|authorization|private.?key|secret", k)
                        else self.clean(v)) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [self.clean(v) for v in value]
        if isinstance(value, str):
            return self.text(value)
        return value
