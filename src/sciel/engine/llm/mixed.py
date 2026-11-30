"""Several subscription providers behind one generate() contract: each call goes to the provider of its model.

The engine draws a model for every call from the combined weights and journals the draw with its propensity, so a
run learns which backbone helps where. A usage limit on one subscription takes its models out of the draw until the
limit resets: the limited call still fails and its wave is recovered as usual, but without a retry-after, so the run
goes on with the other subscriptions instead of waiting. Only when every subscription is limited does the run wait.

With llm.efforts ({effort: prior weight}, e.g. {low: 0.8, high: 0.2}) every model becomes one arm per reasoning effort
('gpt-6.2-sol@high'), weighted by its model weight times the prior; the run then learns which arm to draw when.
"""

from __future__ import annotations

import time

from .errors import LLMError, MAX_RETRY_AFTER_SECONDS, llm_error_metadata

PROVIDERS = ('claude_code', 'codex_responses')
LIMIT_WAIT = 900.0
WEEK = 7 * 24 * 3600.0
# Subscription key -> (unix time its usage window resets, limits in a row whose reset time was clamped). Kept by the
# process: after a failure the supervisor builds a new engine in the same process, and it must still leave the
# limited subscription out.
_LIMITED: dict[str, tuple[float, int]] = {}


def _validate_provider(llm: dict) -> dict:
    if llm['provider'] == 'claude_code':
        from .claude_code import validate_config
    else:
        from .codex import validate_config
    return validate_config(dict(llm))


def _with_efforts(provider: dict, efforts: dict) -> dict:
    """One arm per model and effort; a provider already given arms keeps them."""
    models = provider['models']
    if any('@' in m for m in models):
        return provider
    weights = provider.get('weights') or [1.0] * len(models)
    total = sum(efforts.values())
    return {**provider, 'models': [f'{m}@{e}' for m in models for e in efforts],
            'weights': [w * p / total for w in weights for p in efforts.values()]}


def validate_config(llm: dict) -> dict:
    providers = llm.get('providers')
    if (type(providers) is not list or len(providers) < 2
            or any(type(p) is not dict or p.get('provider') not in PROVIDERS for p in providers)):
        raise ValueError('llm.providers must list two or more claude_code or codex_responses configs')
    efforts = llm.get('efforts')
    if efforts is not None:
        if (type(efforts) is not dict or not efforts
                or any(type(k) is not str or type(v) not in (int, float) or not v > 0 for k, v in efforts.items())):
            raise ValueError('llm.efforts must map reasoning efforts to positive prior weights')
        providers = [_with_efforts(p, efforts) for p in providers]
    providers = [_validate_provider(p) for p in providers]
    models = [m for p in providers for m in p['models']]
    if len(models) != len(set(models)):
        raise ValueError('a model may belong to one provider only')
    # Neither provider sends a sampling temperature (the Claude Code CLI has no such option).
    capabilities = {m: {'temperature': False} for m in models}
    return {**llm, 'providers': providers, 'models': models, 'model_capabilities': capabilities}


def _key(provider: dict) -> str:
    return provider['provider'] + ':' + ','.join(provider['models'])


def transport_identity(llm: dict) -> dict:
    """What a resume must agree with: every subscription's transport, as each provider alone would bind it."""
    from .codex import transport_identity as codex_identity
    entries = []
    for p in validate_config(llm)['providers']:
        if p['provider'] == 'codex_responses':
            entries.append(codex_identity(p))
        else:
            entries.append({'provider': 'claude_code', 'models': list(p['models']),
                            'weights': list(p.get('weights') or [1.0] * len(p['models'])),
                            'reasoning_effort': p.get('reasoning_effort'), 'max_tokens': p.get('max_tokens', 32000)})
    return {'provider': 'mixed', 'providers': entries}


class MixedLLM:
    def __init__(self, cfg: dict, build):
        cfg = validate_config(cfg)
        self._providers = [(_key(p), build(p)) for p in cfg['providers']]
        self._owner = {m: (key, llm) for key, llm in self._providers for m in llm.models}
        self._weight = {m: w for _, llm in self._providers for m, w in zip(llm.models, llm.weights)}
        self.models = list(self._owner)
        self.model_capabilities = cfg['model_capabilities']
        self.max_tokens = cfg.get('max_tokens', 32000)
        self.temperature = None
        self.transport_identity = transport_identity(cfg)
        self._held = None

    def limited(self) -> list:
        return sorted(key for key, _ in self._providers if _LIMITED.get(key, (0.0, 0))[0] > time.time())

    def hold(self, limited: list | None) -> None:
        self._held = None if limited is None else set(limited)

    def _open(self, model: str, live: bool = False) -> bool:
        key = self._owner[model][0]
        if self._held is not None and not live:
            return key not in self._held
        return _LIMITED.get(key, (0.0, 0))[0] <= time.time()

    @property
    def weights(self) -> list:
        """The draw weights now: a limited subscription's models weigh nothing until its window resets."""
        open_models = [m for m in self.models if self._open(m)] or self.models
        return [self._weight[m] if m in open_models else 0.0 for m in self.models]

    def choose_model(self, rng) -> str:
        return rng.choices(self.models, weights=self.weights, k=1)[0]

    def request_metadata(self, prompt, model, temperature=None, **options):
        prepare = getattr(self._owner[model][1], 'request_metadata', None)
        return prepare(prompt, model, temperature, **options) if callable(prepare) else None

    def generate(self, prompt, model, temperature=None, **options):
        key, llm = self._owner[model]
        try:
            return llm.generate(prompt, model, temperature, **options)
        except LLMError as error:
            details = llm_error_metadata(error)
            if details.get('http_status') != 429:
                raise
            # A reset further away than the clamp (a weekly window) is not known: wait an hour, then twice as long
            # each time the subscription is still limited, up to a week.
            reset = error.metadata.get('usage_reset_seconds')
            clamped = _LIMITED.get(key, (0.0, 0))[1] + 1 if details.get('retry_after_clamped') and not reset else 0
            wait = (min(reset, WEEK) if reset else min(MAX_RETRY_AFTER_SECONDS * 2 ** (clamped - 1), WEEK) if clamped
                    else details.get('retry_after_seconds', LIMIT_WAIT))
            _LIMITED[key] = (time.time() + wait, clamped)
            if not any(self._open(m, live=True) for m in self.models):
                raise
            # Without its retry-after the failure does not pause the run; the next draws skip this subscription.
            failure = LLMError()
            failure._metadata = {k: v for k, v in error.metadata.items()
                                 if k not in ('retry_after_seconds', 'retry_after_clamped', 'usage_reset_seconds')}
            raise failure from None
