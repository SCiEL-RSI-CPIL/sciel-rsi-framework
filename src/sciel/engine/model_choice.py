"""The model decision learned like the operator: a bandit over the provider's model arms (a model, or a model with a
reasoning effort such as 'gpt-6.2-sol@high'), starting from the configured weights. An attempt scores its path gain per
thousand output tokens, zero when it raised nothing, so deeper reasoning is drawn where it raises the score faster than
it spends; a limited subscription's arms (weight zero now) are left out."""

from __future__ import annotations

from collections import deque

from ..causal.ledger import rate
from ..components.policy.base import boltzmann, floor_clip


class ModelBandit:
    def __init__(self, models: list, weights: list | None, temperature: float = 0.5, floor: float = 0.05,
                 window: int = 20):
        self.arms = list(models)
        weights = list(weights) if weights else [1.0] * len(self.arms)
        self.prior = {m: w for m, w in zip(self.arms, weights)}
        self.temperature, self.floor, self.window = temperature, floor, window
        self.events = {a: deque(maxlen=window) for a in self.arms}

    def distribution(self, weights: list | None = None) -> dict:
        """Boltzmann over each arm's best recent rate relative to the best arm's (an untried arm valued as the best
        tried one), times the weights the provider gives now, with a probability floor."""
        now = dict(zip(self.arms, weights)) if weights else self.prior
        arms = [a for a in self.arms if now.get(a, 0) > 0] or list(self.arms)
        tried = [max(self.events[a]) for a in arms if self.events[a]]
        stat = {a: max(self.events[a]) if self.events[a] else max(tried, default=0.0) for a in arms}
        top = max(stat.values())
        stat = {a: v / top for a, v in stat.items()} if top > 0 else stat  # rates are tiny; compare them relatively
        tilted = {a: p * now.get(a, 1.0) for a, p in boltzmann(stat, self.temperature).items()}
        total = sum(tilted.values())
        return floor_clip({a: p / total for a, p in tilted.items()}, self.floor) if len(arms) > 1 else {arms[0]: 1.0}

    def observe(self, model: str, gain: float, tokens) -> None:
        if model in self.events:
            self.events[model].append(rate(gain, tokens))

    def state(self) -> dict:
        return {"events": {a: list(self.events[a]) for a in self.arms}}

    def load_state(self, d: dict) -> None:
        self.events = {a: deque(d["events"].get(a, []), maxlen=self.window) for a in self.arms}
