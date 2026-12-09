"""Request spacing and a rolling one-second token reservation window."""
from collections import deque


class DispatchLimits:
    def __init__(self, requests_per_second, tokens_per_second):
        self.interval = 1. / requests_per_second
        self.token_limit = tokens_per_second
        self.last = None
        self.recent = deque()

    def delay(self, now, tokens):
        if tokens > self.token_limit:
            raise ValueError("One frozen request exceeds the estimated token-per-second limit")
        while self.recent and self.recent[0]["at"] + 1 <= now:
            self.recent.popleft()
        target = max(now, self.last + self.interval) if self.last is not None else now
        active = [r for r in self.recent if r["at"] + 1 > target]
        total = sum(r["tokens"] for r in active) + tokens
        for record in active:
            if total <= self.token_limit:
                break
            total -= record["tokens"]
            target = max(target, record["at"] + 1)
        return max(0., target - now)

    def dispatched(self, number, now, tokens):
        self.last = now
        self.recent.append({"number": number, "at": now, "tokens": tokens})

    def reconcile(self, number, usage):
        if usage is None:
            return
        for record in self.recent:
            if record["number"] == number:
                # Count both token types for throughput, even though output is free.
                record["tokens"] = usage["input_tokens"] + usage["output_tokens"]
                return
