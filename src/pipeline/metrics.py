"""Small thread-safe telemetry primitives for the live pipeline."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class PipelineMetrics:
    def __init__(self, window_seconds: float = 10.0):
        self.window_seconds = window_seconds
        self._events = defaultdict(deque)
        self._latencies = defaultdict(lambda: deque(maxlen=200))
        self._counters = defaultdict(int)
        self._lock = threading.Lock()

    def event(self, name: str, latency_ms: float | None = None) -> None:
        now = time.monotonic()
        with self._lock:
            events = self._events[name]
            events.append(now)
            self._trim(events, now)
            if latency_ms is not None:
                self._latencies[name].append(float(latency_ms))

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            rates = {}
            average_latency_ms = {}
            for name, events in self._events.items():
                self._trim(events, now)
                rates[name] = round(len(events) / self.window_seconds, 2)
            for name, values in self._latencies.items():
                average_latency_ms[name] = round(sum(values) / len(values), 2) if values else 0.0
            return {"rates_hz": rates, "average_latency_ms": average_latency_ms,
                    "counters": dict(self._counters)}

    def _trim(self, events: deque, now: float) -> None:
        cutoff = now - self.window_seconds
        while events and events[0] < cutoff:
            events.popleft()
