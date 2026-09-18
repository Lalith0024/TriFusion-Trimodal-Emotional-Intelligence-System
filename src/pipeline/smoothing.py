"""Temporal probability smoothing with label-change hysteresis."""

from __future__ import annotations

from config.emotions import UNIFIED_EMOTIONS


class ProbabilitySmoother:
    def __init__(self, alpha: float = 0.35, switch_margin: float = 0.08):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = alpha
        self.switch_margin = switch_margin
        self._probabilities = None
        self._dominant = None

    def reset(self) -> None:
        self._probabilities = None
        self._dominant = None

    def apply(self, result: dict) -> dict:
        if not result.get("available", False):
            self.reset()
            return result

        incoming = {emotion: float(result["probabilities"].get(emotion, 0.0))
                    for emotion in UNIFIED_EMOTIONS}
        if self._probabilities is None:
            smoothed = incoming
        else:
            smoothed = {
                emotion: self.alpha * incoming[emotion]
                + (1.0 - self.alpha) * self._probabilities[emotion]
                for emotion in UNIFIED_EMOTIONS
            }
        total = sum(smoothed.values())
        if total > 0:
            smoothed = {emotion: value / total for emotion, value in smoothed.items()}

        candidate = max(smoothed, key=smoothed.get)
        if self._dominant and candidate != self._dominant:
            if smoothed[candidate] - smoothed[self._dominant] < self.switch_margin:
                candidate = self._dominant

        self._probabilities = smoothed
        self._dominant = candidate
        output = dict(result)
        output["probabilities"] = smoothed
        output["dominant"] = candidate
        output["confidence"] = smoothed[candidate]
        output["smoothed"] = True
        return output
